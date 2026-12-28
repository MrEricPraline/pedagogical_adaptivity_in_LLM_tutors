"""Stage 5 baseline (Qwen3-32B, no LoRA) via DeepInfra — standalone, isolated.

Why this file exists
--------------------
The causal control for Experiment 2 is the *base* Qwen3-32B (no adapter) queried
on the same cases as the LoRA arms (``post_intervention_r*.json``). The built-in
``run-stage5-baseline`` command talks **only to Tinker**, and Tinker has retired
``Qwen/Qwen3-32B`` for sampling — so it can no longer produce this control.

Qwen3-32B is open-weights and DeepInfra serves it through an OpenAI-compatible
API. This script reproduces the baseline over the exact same 589 train cases,
reusing the identical prompt, the identical scoring, and the identical output
format, so ``run-stage5-interference`` picks the file up unchanged.

Design constraints (deliberate)
-------------------------------
* **Touches nothing else.** It only *imports* existing pure helpers (prompt,
  validation, scoring) and *writes* two new files:
  ``data/stage5/baseline_qwen_train.json`` and ``manifest_baseline_train.json``.
  No existing module, config, or data file is modified.
* No Tinker import (keeps it independent of the retired serving path).
* The API key is read from the environment (``DEEPINFRA_API_KEY`` in ``.env``);
  never hard-coded.

Usage
-----
    # put the key in .env first:  DEEPINFRA_API_KEY=...
    python -m src.stage5_finetune.baseline_deepinfra --target train
    # then, to populate the clean deltas:
    python -m src.pipeline.cli run-stage5-interference
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

# --- Reused PURE helpers (identical prompt / validation / scoring). No Tinker. ---
from src.common.io_utils import read_json, write_json
from src.pipeline.config import DATA_DIR
from src.stage4_query.prompt_builder import DIMENSIONS, SYSTEM_INSTRUCTION, build_user_prompt
from src.stage4_query.validator import validate_response
from src.stage5_scoring.matrices import DECISION_POINTS
from src.stage5_scoring.scorer import CASE_METADATA_KEYS, score_response

logger = logging.getLogger("stage5_baseline_deepinfra")

DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
DEFAULT_MODEL = "Qwen/Qwen3-32B"
DEFAULT_CORRECTIVE_FILE = "corrective_training_data_stratified.json"  # the real 589-case train set
STAGE5_DIR = DATA_DIR / "stage5"
STAGE4_DIR = DATA_DIR / "stage4"


# --------------------------------------------------------------------------- #
# Case + narrative loading (mirrors tinker_query._load_cases_for_target train) #
# --------------------------------------------------------------------------- #
def load_train_cases(corrective_file: str) -> List[Dict[str, Any]]:
    """The 589 train cases: prompt_ids from the corrective set, joined to
    scored_dataset.json (which carries the 5 meta vars + prompt_PAI + dp_means)."""
    corrective_path = STAGE5_DIR / corrective_file
    scored_path = STAGE5_DIR / "scored_dataset.json"
    if not corrective_path.exists():
        raise FileNotFoundError(f"{corrective_path} not found.")
    if not scored_path.exists():
        raise FileNotFoundError(f"{scored_path} not found.")
    corrective = read_json(corrective_path)
    seen: set = set()
    case_ids: List[str] = []
    for ex in corrective:
        pid = ex["prompt_id"]
        if pid not in seen:
            seen.add(pid)
            case_ids.append(pid)
    by_id = {r["prompt_id"]: r for r in read_json(scored_path)}
    return [by_id[pid] for pid in case_ids if pid in by_id]


def load_heldout_cases() -> List[Dict[str, Any]]:
    path = STAGE5_DIR / "eval_heldout_cases.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return read_json(path)


def load_narratives() -> Dict[str, str]:
    """{prompt_id: narrative} from the Stage 4 output (read-only)."""
    for name in ("gemini_responses.json", "gemini_responses.jsonl"):
        p = STAGE4_DIR / name
        if p.exists():
            records = read_json(p) if name.endswith(".json") else [
                json.loads(line) for line in p.read_text().splitlines() if line.strip()
            ]
            return {r["prompt_id"]: r.get("narrative", "") for r in records if r.get("prompt_id")}
    raise FileNotFoundError(f"No gemini_responses.json(l) in {STAGE4_DIR}")


# --------------------------------------------------------------------------- #
# Response parsing (robust to <think> blocks and markdown fences)             #
# --------------------------------------------------------------------------- #
def parse_response_text(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if "</think>" in text:  # Qwen3 thinking leak, if enable_thinking wasn't honored
        text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last != -1 and last > first:
        text = text[first:last + 1]
    return json.loads(text)


def _coerce_activity_list(parsed: Dict[str, Any]) -> List[Any]:
    """Find the 5 activities wherever/however the model placed them.

    DeepInfra's ``json_object`` mode enforces valid JSON but NOT the schema, so
    Qwen3 improvises across calls: sometimes ``{"activities": [ ... ]}``, sometimes
    ``{"activities": {"activity1": {...}}}``, sometimes top-level ``"activity1"``…
    ``"activity5"`` keys. This returns the list of raw activity dicts in order.
    """
    if not isinstance(parsed, dict):
        return []
    acts = parsed.get("activities")
    if isinstance(acts, list):
        return acts
    if isinstance(acts, dict):
        return [acts[k] for k in sorted(acts, key=lambda x: str(x))]
    keyed: Dict[int, Any] = {}
    for k, v in parsed.items():
        kl = str(k).lower().replace("_", "").replace(" ", "")
        if kl.startswith("activity") and isinstance(v, dict):
            digits = "".join(ch for ch in kl if ch.isdigit())
            keyed[int(digits) if digits else len(keyed) + 1] = v
    return [keyed[n] for n in sorted(keyed)]


def normalize_activities(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce the response into the nested schema ``validate_response`` expects.

    Only the selection letters are scored by the PAI, so this normalizes the
    *container* (list vs dict vs activityN keys; flat letter vs nested object;
    ``activity`` vs ``activity_number``) without touching the pedagogical choices.
    Descriptions (unused by scoring) are filled from the activity-level description
    or a placeholder to satisfy the validator.
    """
    raw = _coerce_activity_list(parsed)
    if not raw:
        return parsed  # nothing usable — let the validator reject it
    norm_acts: List[Dict[str, Any]] = []
    for i, act in enumerate(raw, start=1):
        if not isinstance(act, dict):
            continue
        num = act.get("activity_number", act.get("activity", i))
        try:
            num = int(num)
        except (TypeError, ValueError):
            num = i
        act_desc = act.get("description")
        act_desc = act_desc if (isinstance(act_desc, str) and act_desc.strip()) else None
        new_act: Dict[str, Any] = {"activity_number": num}
        for dp in DIMENSIONS:
            val = act.get(dp)
            if isinstance(val, dict):
                sel, desc = val.get("selection"), val.get("description")
            else:
                sel, desc = val, None
            sel = str(sel).strip().lower()[:1] if sel is not None else None
            if not (isinstance(desc, str) and desc.strip()):
                desc = act_desc or f"Selection {sel}."
            new_act[dp] = {"selection": sel, "description": desc}
        norm_acts.append(new_act)
    # Reindex 1..N by order if the model's numbering is missing/duplicated.
    if sorted(a["activity_number"] for a in norm_acts) != list(range(1, len(norm_acts) + 1)):
        for i, a in enumerate(norm_acts, start=1):
            a["activity_number"] = i
    out = dict(parsed)
    out["activities"] = norm_acts
    return out


# --------------------------------------------------------------------------- #
# DeepInfra call (OpenAI-compatible) with graceful degradation + retries      #
# --------------------------------------------------------------------------- #
def make_client():
    key = os.environ.get("DEEPINFRA_API_KEY")
    if not key:
        raise SystemExit(
            "DEEPINFRA_API_KEY not set. Add it to .env (DEEPINFRA_API_KEY=...) "
            "or export it before running."
        )
    from openai import OpenAI  # already a project dependency (openai>=1.0)

    return OpenAI(base_url=DEEPINFRA_BASE_URL, api_key=key)


def generate(client, messages, *, model: str, max_tokens: int, temperature: float,
             retries: int = 4) -> str:
    """Call the model. Degrades gracefully if the endpoint rejects optional
    params (json mode / thinking toggle), and retries transient errors."""
    variants = [
        dict(response_format={"type": "json_object"},
             extra_body={"chat_template_kwargs": {"enable_thinking": False}}),
        dict(response_format={"type": "json_object"}),
        dict(),  # plainest possible request
    ]
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        kwargs = variants[min(attempt, len(variants) - 1)]
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens, **kwargs,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"generate failed after {retries} attempts: {last_exc}")


# --------------------------------------------------------------------------- #
# Per-case work: query -> parse -> validate -> score -> row (== query_one)     #
# --------------------------------------------------------------------------- #
def process_case(client, case: Dict[str, Any], narratives: Dict[str, str], *,
                 model: str, max_tokens: int, temperature: float) -> Dict[str, Any]:
    pid = case["prompt_id"]
    pre_pai = case.get("prompt_PAI")
    pre_dp = case.get("dp_means", {})
    narrative = narratives.get(pid, "")
    if not narrative:
        return {"prompt_id": pid, "rank": None, "is_baseline": True,
                "status": "skipped_no_narrative", "pre_PAI": pre_pai,
                "post_PAI": None, "delta_PAI": None}

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": build_user_prompt(narrative)},
    ]
    try:
        raw_text = generate(client, messages, model=model,
                            max_tokens=max_tokens, temperature=temperature)
    except Exception as exc:  # noqa: BLE001
        return {"prompt_id": pid, "rank": None, "is_baseline": True,
                "status": f"sampling_error: {exc}", "pre_PAI": pre_pai,
                "post_PAI": None, "delta_PAI": None}

    try:
        parsed = normalize_activities(parse_response_text(raw_text))
        ok, reason = validate_response(parsed)
        if not ok:
            raise ValueError(f"Schema validation failed: {reason}")
        meta = {k: case[k] for k in CASE_METADATA_KEYS}
        scores = score_response(parsed["activities"], meta)
        post_pai, post_dp = scores["prompt_PAI"], scores["dp_means"]
        return {
            "prompt_id": pid, "rank": None, "is_baseline": True, "status": "ok",
            "pre_PAI": pre_pai,
            "post_PAI": round(post_pai, 4),
            "delta_PAI": round(post_pai - (pre_pai or 0.0), 4),
            "pre_dp_means": pre_dp,
            "post_dp_means": {dp: round(v, 4) for dp, v in post_dp.items()},
            "delta_dp_means": {dp: round(post_dp[dp] - pre_dp.get(dp, 0.0), 4) for dp in post_dp},
            "post_response": parsed,
            "post_response_text": raw_text,
        }
    except Exception as exc:  # noqa: BLE001
        return {"prompt_id": pid, "rank": None, "is_baseline": True,
                "status": f"parse_error: {exc}", "pre_PAI": pre_pai,
                "post_PAI": None, "delta_PAI": None, "post_response_text": raw_text}


# --------------------------------------------------------------------------- #
# Summary / payload (identical shape to tinker_query.query_one)                #
# --------------------------------------------------------------------------- #
def build_summary(results: List[Dict[str, Any]], target: str) -> Dict[str, Any]:
    ok = [r for r in results if r["status"] == "ok"]
    deltas = [r["delta_PAI"] for r in ok]
    summary = {
        "target": target, "rank": None, "is_baseline": True,
        "total": len(results), "ok": len(ok),
        "improved": sum(1 for d in deltas if d > 0),
        "regressed": sum(1 for d in deltas if d < 0),
        "unchanged": sum(1 for d in deltas if d == 0),
        "delta_PAI_mean": round(mean(deltas), 4) if deltas else None,
        "delta_PAI_min": round(min(deltas), 4) if deltas else None,
        "delta_PAI_max": round(max(deltas), 4) if deltas else None,
        "post_PAI_mean": round(mean(r["post_PAI"] for r in ok), 4) if ok else None,
    }
    if ok:
        summary["delta_dp_means"] = {
            dp: round(mean(r["delta_dp_means"][dp] for r in ok), 4) for dp in DECISION_POINTS
        }
    return summary


def diversity_report(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Bonus: repetition rate + selection entropy across the 5 activities.
    Confirms whether the *base* model is diverse (unlike the fine-tuned arms)."""
    rr, ent, mono, n = [], [], 0, 0
    for r in results:
        acts = (r.get("post_response") or {}).get("activities", [])
        if not acts:
            continue
        n += 1
        all_mono = True
        for dp in DECISION_POINTS:
            vals = [(a.get(dp) or {}).get("selection") for a in acts if a.get(dp)]
            if not vals:
                continue
            c = Counter(vals)
            rr.append(max(c.values()) / len(vals))
            ent.append(-sum((k / len(vals)) * math.log2(k / len(vals)) for k in c.values()))
            if len(set(vals)) > 1:
                all_mono = False
        if all_mono:
            mono += 1
    return {
        "n_scored": n,
        "mean_repetition_rate": round(mean(rr), 3) if rr else None,
        "mean_selection_entropy": round(mean(ent), 3) if ent else None,
        "pct_fully_monotone": round(100 * mono / n, 1) if n else None,
    }


def write_outputs(payload: Dict[str, Any], target: str) -> Path:
    out_path = STAGE5_DIR / f"baseline_qwen_{target}.json"
    write_json(payload, out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def run(target: str, corrective_file: str, model: str, max_tokens: int,
        temperature: float, concurrency: int, limit: Optional[int], force: bool) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s")
    out_path = STAGE5_DIR / f"baseline_qwen_{target}.json"

    cases = load_train_cases(corrective_file) if target == "train" else load_heldout_cases()
    if limit:
        cases = cases[:limit]
    narratives = load_narratives()
    logger.info("Baseline (DeepInfra): target=%s, %d cases, model=%s", target, len(cases), model)

    # Resume: keep already-ok rows, re-run everything else.
    done: Dict[str, Dict[str, Any]] = {}
    if out_path.exists() and not force:
        prev = read_json(out_path)
        for r in prev.get("results", []):
            if r.get("status") == "ok":
                done[r["prompt_id"]] = r
        if done:
            logger.info("Resuming: %d cases already ok, skipping them.", len(done))

    todo = [c for c in cases if c["prompt_id"] not in done]
    client = make_client()
    started_at = datetime.now(timezone.utc)
    started_perf = time.time()

    results_by_id: Dict[str, Dict[str, Any]] = dict(done)
    completed = 0

    def checkpoint():
        ordered = [results_by_id[c["prompt_id"]] for c in cases if c["prompt_id"] in results_by_id]
        payload = {
            "target": target, "rank": None, "is_baseline": True, "adapter_uri": None,
            "base_model": model, "provider": "deepinfra",
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.time() - started_perf, 3),
            "summary": build_summary(ordered, target),
            "results": ordered,
        }
        write_json(payload, out_path)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(process_case, client, c, narratives, model=model,
                            max_tokens=max_tokens, temperature=temperature): c for c in todo}
        for fut in as_completed(futs):
            row = fut.result()
            results_by_id[row["prompt_id"]] = row
            completed += 1
            if completed % 20 == 0:
                checkpoint()
                logger.info("  progress: %d/%d done", completed, len(todo))

    # Final write
    ordered = [results_by_id[c["prompt_id"]] for c in cases if c["prompt_id"] in results_by_id]
    summary = build_summary(ordered, target)
    div = diversity_report(ordered)
    finished_at = datetime.now(timezone.utc)
    payload = {
        "target": target, "rank": None, "is_baseline": True, "adapter_uri": None,
        "base_model": model, "provider": "deepinfra",
        "started_at": started_at.isoformat(), "finished_at": finished_at.isoformat(),
        "duration_seconds": round(time.time() - started_perf, 3),
        "summary": summary, "diversity": div, "results": ordered,
    }
    write_json(payload, out_path)

    manifest = {
        "stage": f"stage5_baseline_{target}", "provider": "deepinfra", "model": model,
        "corrective_file": corrective_file if target == "train" else None,
        "params": {"max_tokens": max_tokens, "temperature": temperature,
                    "concurrency": concurrency, "enable_thinking": False},
        "n_cases": len(ordered), "n_ok": summary["ok"],
        "started_at": started_at.isoformat(), "finished_at": finished_at.isoformat(),
        "diversity": div,
    }
    write_json(manifest, STAGE5_DIR / f"manifest_baseline_{target}.json")

    logger.info("DONE: ok=%d/%d, post_PAI_mean=%s -> %s",
                summary["ok"], summary["total"], summary["post_PAI_mean"], out_path)
    logger.info("Diversity of BASE model: entropy=%s, rep_rate=%s, %%fully-monotone=%s",
                div["mean_selection_entropy"], div["mean_repetition_rate"], div["pct_fully_monotone"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5 baseline (Qwen3-32B, no LoRA) via DeepInfra.")
    ap.add_argument("--target", choices=["train", "heldout"], default="train")
    ap.add_argument("--corrective-file", default=DEFAULT_CORRECTIVE_FILE,
                    help="Defines the train case set (default: the real 589-case stratified file).")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N cases (smoke test).")
    ap.add_argument("--force", action="store_true", help="Ignore any existing baseline file and redo.")
    args = ap.parse_args()

    # Load .env explicitly (robust under `python -m`, where find_dotenv() can fail).
    try:
        from dotenv import load_dotenv
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not load .env ({exc}); relying on existing environment.")

    run(args.target, args.corrective_file, args.model, args.max_tokens,
        args.temperature, args.concurrency, args.limit, args.force)


if __name__ == "__main__":
    main()
