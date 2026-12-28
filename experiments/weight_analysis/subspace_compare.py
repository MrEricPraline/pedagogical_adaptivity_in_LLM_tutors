#!/usr/bin/env python3
"""Compare the subspaces of the greedy vs per-DP LoRA updates (RQ3.2, descriptive).

Question: do the *greedy* update (the unified rank-8 adapter, trained jointly on all
decision points) and the *per-DP* updates (one adapter per decision point) occupy the
SAME or DIFFERENT subspaces? If the greedy update lives inside the span of the per-DP
updates, the "metric-gain" and "repetition" directions are entangled; if not, they are
(at least partly) separable — which is what RQ3.2 asks.

Per LoRA module the update is ΔW = B·A with B [out, r], A [r, in]. The r-dimensional
subspaces are:
  - output subspace = col(ΔW) = col(B)      → orthonormal basis Q_B  (QR of B)
  - input  subspace = row(ΔW) = row(A)      → orthonormal basis Q_A  (QR of Aᵀ)
(These equalities hold when A/B are full rank r, the LoRA norm.)

Metrics (per module, then aggregated):
  - overlap(greedy, perDP) = mean of cos²θ over the principal angles between the two
    r-dim subspaces  = (1/r)·Σ σ_i(Q_gᵀ Q_dp)²  ∈ [0,1]   (1 = identical, 0 = orthogonal)
  - captured(greedy | union-of-perDP) = fraction of the greedy subspace that lies inside
    the combined span of all four per-DP subspaces  = (1/r)·‖U_unionᵀ Q_g‖_F²  ∈ [0,1]
    (1 = greedy is a combination of the per-DP directions; low = greedy has its own directions)

Everything is computed from the small r-column factors — no full ΔW is ever formed.

Usage:
    pip install safetensors numpy
    python subspace_compare.py <adapters_dir> -o subspace_stats.json

Note: this writes ONLY the descriptive subspace_stats.json. The "derived adapters"
(greedy_parallel, …) for the causal GPU test are intentionally NOT built here — that
construction should come from the collaborator's exact recipe before spending GPU.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from contextlib import ExitStack
from typing import Any, Dict, List

import numpy as np
from safetensors import safe_open

A_SUFFIX = ".lora_A.weight"
B_SUFFIX = ".lora_B.weight"


def build_name_map() -> Dict[str, str]:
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


def label_for(path: str, name_map: Dict[str, str]) -> str:
    folder = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
    return name_map.get(folder.split(":train:", 1)[0], folder)


def module_type(module_key: str) -> str:
    mt = re.search(r"\.layers\.\d+\.(.+)$", module_key)
    return mt.group(1) if mt else module_key.split("base_model.model.", 1)[-1]


def ortho_basis(mat: np.ndarray) -> np.ndarray:
    """Orthonormal basis for the column space of `mat` (economy QR)."""
    q, _ = np.linalg.qr(np.asarray(mat, dtype=np.float64))
    return q


def subspace_overlap(Q1: np.ndarray, Q2: np.ndarray) -> float:
    """Mean cos² of principal angles between two orthonormal bases (∈ [0,1])."""
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.mean(np.clip(s, 0.0, 1.0) ** 2))


def fraction_captured(Q_target: np.ndarray, U_span: np.ndarray) -> float:
    """Fraction of the target subspace that lies within span(U_span) (∈ [0,1])."""
    P = U_span.T @ Q_target
    return float(np.sum(P ** 2) / Q_target.shape[1])


def load_module_factors(f) -> Dict[str, Dict[str, str]]:
    mods: Dict[str, Dict[str, str]] = defaultdict(dict)
    for k in f.keys():
        if k.endswith(A_SUFFIX):
            mods[k[:-len(A_SUFFIX)]]["A"] = k
        elif k.endswith(B_SUFFIX):
            mods[k[:-len(B_SUFFIX)]]["B"] = k
    return {m: p for m, p in mods.items() if "A" in p and "B" in p}


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare greedy vs per-DP LoRA subspaces (RQ3.2, descriptive).")
    ap.add_argument("adapters_dir")
    ap.add_argument("-o", "--output", default="subspace_stats.json")
    ap.add_argument("--greedy", default="adapter_r8", help="Label of the greedy adapter (default: adapter_r8).")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.adapters_dir, "**", "*.safetensors"), recursive=True))
    if not files:
        raise SystemExit(f"No *.safetensors under {args.adapters_dir!r}")

    name_map = build_name_map()
    by_label = {label_for(p, name_map): p for p in files}
    greedy_label = args.greedy
    perdp_labels = sorted(l for l in by_label if l.startswith("adapter_perdp_"))
    if greedy_label not in by_label or not perdp_labels:
        raise SystemExit(
            f"Could not identify greedy ({greedy_label!r}) and per-DP adapters.\n"
            f"Found labels: {sorted(by_label)}\n"
            "This needs the repo's data/stage5/adapters/*.json to map run-ids -> names."
        )
    print(f"greedy = {greedy_label}; per-DP = {perdp_labels}", flush=True)

    per_dp_vs_greedy = {l: {"output": defaultdict(list), "input": defaultdict(list)} for l in perdp_labels}
    union_capture = {"output": {}, "input": {}}
    union_by_type = {"output": defaultdict(list), "input": defaultdict(list)}

    with ExitStack() as stack:
        fh = {l: stack.enter_context(safe_open(by_label[l], framework="numpy"))
              for l in [greedy_label] + perdp_labels}
        gmods = load_module_factors(fh[greedy_label])
        dmods = {l: load_module_factors(fh[l]) for l in perdp_labels}

        for i, (mod, gp) in enumerate(sorted(gmods.items())):
            if not all(mod in dmods[l] for l in perdp_labels):
                continue
            mtype = module_type(mod)
            # greedy bases
            Qg_out = ortho_basis(fh[greedy_label].get_tensor(gp["B"]))          # col(B) [out,r]
            Qg_in = ortho_basis(fh[greedy_label].get_tensor(gp["A"]).T)          # row(A) [in,r]
            # per-DP bases
            dp_out, dp_in = {}, {}
            for l in perdp_labels:
                dp_out[l] = ortho_basis(fh[l].get_tensor(dmods[l][mod]["B"]))
                dp_in[l] = ortho_basis(fh[l].get_tensor(dmods[l][mod]["A"]).T)
                per_dp_vs_greedy[l]["output"][mtype].append(subspace_overlap(Qg_out, dp_out[l]))
                per_dp_vs_greedy[l]["input"][mtype].append(subspace_overlap(Qg_in, dp_in[l]))
            # greedy vs union of per-DP
            U_out = ortho_basis(np.hstack([dp_out[l] for l in perdp_labels]))
            U_in = ortho_basis(np.hstack([dp_in[l] for l in perdp_labels]))
            c_out = fraction_captured(Qg_out, U_out)
            c_in = fraction_captured(Qg_in, U_in)
            union_capture["output"][mod] = round(c_out, 4)
            union_capture["input"][mod] = round(c_in, 4)
            union_by_type["output"][mtype].append(c_out)
            union_by_type["input"][mtype].append(c_in)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(gmods)} modules ...", flush=True)

    def agg(d: Dict[str, List[float]]) -> Dict[str, Any]:
        return {t: round(float(np.mean(v)), 4) for t, v in sorted(d.items())}

    def mean_all(d: Dict[str, List[float]]) -> float:
        allv = [x for v in d.values() for x in v]
        return round(float(np.mean(allv)), 4) if allv else None

    out = {
        "meta": {
            "greedy": greedy_label,
            "per_dp": perdp_labels,
            "metrics": {
                "overlap": "mean cos^2 of principal angles between r-dim subspaces (1=identical, 0=orthogonal)",
                "captured": "fraction of greedy subspace inside span(all per-DP subspaces) (1=greedy is a combo of per-DP)",
            },
            "note": "descriptive only; derived adapters for the causal GPU test are NOT built here.",
        },
        "per_dp_vs_greedy": {
            l: {
                "mean_output_overlap": mean_all(per_dp_vs_greedy[l]["output"]),
                "mean_input_overlap": mean_all(per_dp_vs_greedy[l]["input"]),
                "output_overlap_by_type": agg(per_dp_vs_greedy[l]["output"]),
                "input_overlap_by_type": agg(per_dp_vs_greedy[l]["input"]),
            }
            for l in perdp_labels
        },
        "greedy_vs_union": {
            "mean_output_captured": mean_all(union_by_type["output"]),
            "mean_input_captured": mean_all(union_by_type["input"]),
            "output_captured_by_type": agg(union_by_type["output"]),
            "input_captured_by_type": agg(union_by_type["input"]),
            "per_module_output_captured": union_capture["output"],
            "per_module_input_captured": union_capture["input"],
        },
    }
    with open(args.output, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"\nWrote {args.output}  ({os.path.getsize(args.output)/1024:.0f} KB)")
    print(f"  greedy captured by per-DP union: output={out['greedy_vs_union']['mean_output_captured']}, "
          f"input={out['greedy_vs_union']['mean_input_captured']}")


if __name__ == "__main__":
    main()
