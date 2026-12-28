#!/usr/bin/env python3
"""Summarise LoRA adapters into tiny per-module statistics (no raw weights leave disk).

Reads every ``*.safetensors`` under a directory and, for each LoRA module, computes
the statistics of the low-rank update ΔW = B·A **without ever forming the full ΔW**
(which for e.g. down_proj would be 5120×25600 ≈ 524 MB). The output JSON is a few
hundred KB — small enough to upload into a restricted sandbox, unlike the ~2 GB of
weights.

Per module it reports:
  - frobenius       : ‖ΔW‖_F  = sqrt(Σ σ_i²)
  - nuclear         : Σ σ_i   (sum of singular values)
  - spectral        : σ_max
  - effective_rank  : entropy-based (Roy–Vetterli): exp(-Σ p_i ln p_i), p_i = σ_i/Σσ
  - stable_rank     : ‖ΔW‖_F² / σ_max²
  - singular_values : the r singular values (r = LoRA rank of the module)

Math: with economy QR  B = Q_B R_B  and  Aᵀ = Q_A R_A, the singular values of ΔW = B·A
equal the singular values of the r×r matrix  M = R_B · R_Aᵀ.  (Q_B, Q_A have orthonormal
columns, so ΔWᵀΔW is orthogonally similar to MᵀM.)  Cost per module: O(out·r² + in·r² + r³).

Usage:
    pip install safetensors numpy
    python analyze_adapters.py <adapters_dir> -o adapter_stats.json

Note on scaling: LoRA applies ΔW = (α/r)·B·A, but α is not stored in these checkpoints
(safetensors metadata is absent), so stats are computed on the RAW B·A. effective_rank
and stable_rank are scale-invariant; frobenius/nuclear/spectral/singular_values would all
scale by the same unknown constant α/r. This is recorded in the output under "meta".
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from safetensors import safe_open

A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"


def build_name_map() -> Dict[str, str]:
    """Optional: map Tinker run-id -> friendly adapter label using this repo's
    metadata files, if present in the CWD. Falls back to folder names otherwise."""
    m: Dict[str, str] = {}
    def rid_of(uri: str) -> str:
        return uri.split("tinker://", 1)[-1].split(":train:", 1)[0]
    for f in glob.glob("data/stage5/adapters/adapter_r*.json"):
        try:
            d = json.load(open(f))
            m[rid_of(d["adapter_uri"])] = "adapter_" + os.path.basename(f)[len("adapter_"):-len(".json")]
        except Exception:
            pass
    for f in glob.glob("data/stage5/adapters/per_dp/*.json"):
        try:
            d = json.load(open(f))
            m[rid_of(d["adapter_uri"])] = "adapter_perdp_" + os.path.basename(f)[:-len(".json")]
        except Exception:
            pass
    return m


def label_for(safetensors_path: str, name_map: Dict[str, str]) -> str:
    folder = os.path.basename(os.path.dirname(safetensors_path)) or os.path.basename(safetensors_path)
    rid = folder.split(":train:", 1)[0]
    return name_map.get(rid, folder)


def module_type(module_key: str) -> str:
    """e.g. '...layers.0.mlp.down_proj' -> 'mlp.down_proj'; else a trimmed key."""
    m = re.search(r"\.layers\.\d+\.(.+)$", module_key)
    if m:
        return m.group(1)
    return module_key.split("base_model.model.", 1)[-1]


def module_stats(A: np.ndarray, B: np.ndarray) -> Dict[str, Any]:
    """Stats of ΔW = B·A from the small factors. A: [r, in], B: [out, r]."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    # economy QR -> upper-triangular R factors (r×r)
    R_B = np.linalg.qr(B, mode="reduced")[1]        # from B = Q_B R_B
    R_A = np.linalg.qr(A.T, mode="reduced")[1]       # from Aᵀ = Q_A R_A
    sv = np.linalg.svd(R_B @ R_A.T, compute_uv=False)  # singular values of ΔW
    sv = np.clip(sv, 0.0, None)
    total = float(sv.sum())
    frob = float(np.sqrt(np.sum(sv ** 2)))
    spectral = float(sv[0]) if sv.size else 0.0
    if total > 0:
        p = sv / total
        p = p[p > 0]
        eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        eff_rank = 0.0
    stable_rank = float(frob ** 2 / spectral ** 2) if spectral > 0 else 0.0
    return {
        "frobenius": round(frob, 6),
        "nuclear": round(total, 6),
        "spectral": round(spectral, 6),
        "effective_rank": round(eff_rank, 4),
        "stable_rank": round(stable_rank, 4),
        "r": int(sv.size),
        "singular_values": [round(float(x), 6) for x in sv],
    }


def analyze_adapter(path: str) -> Dict[str, Any]:
    modules: Dict[str, Dict[str, str]] = defaultdict(dict)
    with safe_open(path, framework="numpy") as f:
        for k in f.keys():
            if k.endswith(A_SUFFIX):
                modules[k[:-len(A_SUFFIX)]]["A"] = k
            elif k.endswith(B_SUFFIX):
                modules[k[:-len(B_SUFFIX)]]["B"] = k

        per_module: Dict[str, Any] = {}
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for mod, pair in modules.items():
            if "A" not in pair or "B" not in pair:
                continue
            stats = module_stats(f.get_tensor(pair["A"]), f.get_tensor(pair["B"]))
            per_module[mod] = stats
            by_type[module_type(mod)].append(stats)

    # aggregates
    all_frob = [s["frobenius"] for s in per_module.values()]
    agg_by_type = {
        t: {
            "n": len(lst),
            "mean_frobenius": round(float(np.mean([s["frobenius"] for s in lst])), 6),
            "mean_effective_rank": round(float(np.mean([s["effective_rank"] for s in lst])), 4),
            "total_frobenius": round(float(np.sqrt(np.sum([s["frobenius"] ** 2 for s in lst]))), 6),
        }
        for t, lst in sorted(by_type.items())
    }
    return {
        "n_modules": len(per_module),
        "total_frobenius": round(float(np.sqrt(np.sum(np.square(all_frob)))), 6) if all_frob else 0.0,
        "mean_effective_rank": round(float(np.mean([s["effective_rank"] for s in per_module.values()])), 4) if per_module else 0.0,
        "by_module_type": agg_by_type,
        "modules": per_module,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarise LoRA adapters into per-module statistics.")
    ap.add_argument("adapters_dir", help="Directory containing adapter *.safetensors (searched recursively).")
    ap.add_argument("-o", "--output", default="adapter_stats.json", help="Output JSON path.")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.adapters_dir, "**", "*.safetensors"), recursive=True))
    if not files:
        raise SystemExit(f"No *.safetensors found under {args.adapters_dir!r}")

    name_map = build_name_map()
    adapters: Dict[str, Any] = {}
    for path in files:
        label = label_for(path, name_map)
        # avoid clobbering if two map to the same label
        if label in adapters:
            label = f"{label}__{os.path.basename(os.path.dirname(path))[:8]}"
        print(f"analyzing {label}  ({os.path.getsize(path) // (1024*1024)} MB) ...", flush=True)
        adapters[label] = analyze_adapter(path)

    out = {
        "meta": {
            "n_adapters": len(adapters),
            "source_dir": os.path.abspath(args.adapters_dir),
            "scaling": "raw B@A (LoRA alpha not stored; effective_rank/stable_rank are scale-invariant)",
            "stats_per_module": ["frobenius", "nuclear", "spectral",
                                 "effective_rank", "stable_rank", "singular_values"],
        },
        "adapters": adapters,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    size_kb = os.path.getsize(args.output) / 1024
    print(f"\nWrote {args.output}  ({size_kb:.0f} KB, {len(adapters)} adapters)")


if __name__ == "__main__":
    main()
