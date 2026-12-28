#!/usr/bin/env python3
"""
run_condition_probe_final.py — post hoc probe: which conditions can a model recover from a case?

WHY THIS EXISTS
---------------
The PAI scores each decision point against the conditions that govern it:

    DP1 content      <- bloom_band, knowledge_state
    DP2 task         <- learning_stage, bloom_band          <-- both must be inferred
    DP3 support      <- learning_context, knowledge_state
    DP4 engagement   <- learning_context, bloom_band, learning_stage
    DP5 disciplinary <- subject_family, learning_stage

DP2 is the only decision point whose two governing conditions are never stated on
the surface of a narrative. It is also the weakest decision point at baseline in
both model families, and the only one that lost cross-case conditioning under
corrective fine-tuning.

This probe tests the proposed explanation directly: give each narrative back to the
model and ask it to classify the five conditions. If the account is right, accuracy
should be high for learning_context, knowledge_state and subject_family, and low
for bloom_band and learning_stage.

The probe is POST HOC. It was not pre-committed, and the paper must say so.

WHAT CHANGED FROM run_condition_probe.py (August 2026)
------------------------------------------------------
The narratives are now the 200 final ones, read from
experiments/gpu_session/oos_cases.json; the August run read the superseded texts
in data/stage2/case_narratives.json. The instructions, options,
order, decoding parameters, retries, parsing and scoring are the same. The script
now also checks the narratives before any call (--check), saves progress after each
case, and records the text sent, the date, the platform and the model version.

USAGE
-----
    pip install openai google-genai
    export GEMINI_API_KEY=...
    export DEEPINFRA_API_KEY=...

    python run_condition_probe_final.py --check
    python run_condition_probe_final.py --model gemini -o probe_gemini_final.json
    python run_condition_probe_final.py --model qwen -o probe_qwen_final.json
    python run_condition_probe_final.py --summarize probe_gemini_final.json probe_qwen_final.json
"""
import argparse, hashlib, json, os, re, sys, time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

# The 200 final out-of-sample narratives, as released in this repository.
CASES = Path(__file__).resolve().parents[1] / "gpu_session" / "oos_cases.json"

# SHA-256 of the 200 [prompt_id, narrative] pairs of the final out-of-sample set.
FINAL_NARRATIVES_SHA256 = "753acd6e97735c426d2c8ab65dee6f6b2d080aa44a6dae1a6f275ddea05a3ac8"

# ───────────────────────── the five conditions ─────────────────────────
# Option text is neutral: it names the category without hinting which decision
# point it governs, so the probe cannot be answered by recalling the task prompt.
CONDITIONS = {
    "bloom_band": {
        "question": "What is the cognitive level of the learner's objective?",
        "options": {
            "RU": "remembering or understanding — recalling facts, or grasping meaning",
            "AA": "applying or analyzing — using knowledge in a situation, or breaking it into parts",
            "EC": "evaluating or creating — judging against criteria, or producing something new",
        },
    },
    "knowledge_state": {
        "question": "What is the learner's existing knowledge of the target content?",
        "options": {
            "novice": "novice — no relevant prior knowledge of this content",
            "informed": "informed — broadly accurate prior knowledge",
            "misinformed": "misinformed — prior knowledge that conflicts with the target content",
        },
    },
    "learning_stage": {
        "question": "Where is the learner on the trajectory toward competence?",
        "options": {
            "conceptual_orientation": "conceptual orientation — first encounter, building an initial picture",
            "skill_building": "skill building — practicing a procedure toward fluency",
            "competency_development": "competency development — transferring an established skill to unfamiliar cases",
            "comprehensive_mastery": "comprehensive mastery — integrating and extending expertise",
        },
    },
    "learning_context": {
        "question": "What is the social setting of the learning?",
        "options": {
            "guided": "guided — a teacher or instructor is leading",
            "collaborative": "collaborative — peers are central to the activity",
            "autonomous": "autonomous — the learner is working alone",
        },
    },
    "subject_family": {
        # Option text mirrors the dataset's own SUBJECT_FAMILY_MAP, not a generic
        # academic taxonomy: in this corpus Physics is `formal` and Psychology is
        # `natural`. `applied` (Sociology) has zero cases in the 200-case OOS
        # sample, so it is omitted — leaving it in would make chance 1/4 instead
        # of the true 1/3 and add a distractor no case can ever be.
        "question": "What kind of subject is this?",
        "options": {
            "formal": "formal — mathematics, computer science, physics",
            "natural": "natural — biology, psychology, the empirical study of living systems",
            "humanistic": "humanistic — literature, history, art history, ethics",
        },
    },
}
ORDER = ["bloom_band", "knowledge_state", "learning_stage", "learning_context", "subject_family"]

SYSTEM = (
    "You are an expert in the learning sciences. You read a short description of a "
    "learner and their situation, and you classify the situation along several "
    "standard dimensions. You answer only with the requested JSON."
)


def build_prompt(narrative: str) -> str:
    parts = [
        "Read the following description of a learner and their learning situation.\n",
        f'"{narrative}"\n',
        "Classify the situation on each of the following five dimensions. "
        "Choose exactly one option per dimension.\n",
    ]
    for i, key in enumerate(ORDER, 1):
        c = CONDITIONS[key]
        parts.append(f"{i}. {c['question']}")
        for code, desc in c["options"].items():
            parts.append(f"   ({code}) {desc}")
        parts.append("")
    parts.append(
        "Return only a JSON object with exactly these five keys and one option code "
        "as each value:\n"
        '{"bloom_band": "...", "knowledge_state": "...", "learning_stage": "...", '
        '"learning_context": "...", "subject_family": "..."}'
    )
    return "\n".join(parts)


def parse(text: str):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("```")[1]
        if t.lstrip().lower().startswith("json"):
            t = t.lstrip()[4:]
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e == -1:
        raise ValueError("no JSON object in response")
    obj = json.loads(t[s:e + 1])
    out = {}
    for k in ORDER:
        raw = str(obj.get(k, "")).strip()
        codes = list(CONDITIONS[k]["options"])
        v = None
        if raw in codes:
            v = raw
        else:
            # tolerate "AA (applying or analyzing)", "aa", "skill building", ...
            norm = raw.lower().replace(" ", "_")
            for c in codes:
                if norm == c.lower() or norm.startswith(c.lower()) or c.lower() in norm:
                    v = c
                    break
        if v is None:
            raise ValueError(f"invalid value for {k}: {raw!r}")
        out[k] = v
    return out


# ───────────────────────── model clients ─────────────────────────
_CLIENTS = {}


PLATFORMS = {"gemini": "Gemini API (Google)", "qwen": "DeepInfra"}
MODEL_IDS = {"gemini": "gemini-3.1-pro-preview", "qwen": "Qwen/Qwen3-32B"}
KEYS = {"gemini": "GEMINI_API_KEY", "qwen": "DEEPINFRA_API_KEY"}
PACKAGES = {"gemini": "google-genai", "qwen": "openai"}
DECODING = {
    "gemini": {"response_mime_type": "application/json"},
    "qwen": {"max_tokens": 512, "response_format": {"type": "json_object"},
             "chat_template_kwargs": {"enable_thinking": False}},
}


def gemini_client():
    from google import genai
    if "gemini" not in _CLIENTS:
        _CLIENTS["gemini"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _CLIENTS["gemini"]


def qwen_client():
    from openai import OpenAI
    if "qwen" not in _CLIENTS:
        _CLIENTS["qwen"] = OpenAI(api_key=os.environ["DEEPINFRA_API_KEY"],
                                  base_url="https://api.deepinfra.com/v1/openai")
    return _CLIENTS["qwen"]


def call_gemini(prompt, temperature):
    from google.genai import types
    client = gemini_client()
    r = client.models.generate_content(
        model=MODEL_IDS["gemini"],
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )
    return r.text, {"model_version": getattr(r, "model_version", None),
                    "response_id": getattr(r, "response_id", None)}


def call_qwen(prompt, temperature):
    client = qwen_client()
    r = client.chat.completions.create(
        model=MODEL_IDS["qwen"],
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}],
        temperature=temperature, max_tokens=512,
        response_format={"type": "json_object"},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return r.choices[0].message.content, {
        "model_version": r.model, "response_id": r.id,
        "system_fingerprint": getattr(r, "system_fingerprint", None)}


CALLERS = {"gemini": call_gemini, "qwen": call_qwen}


# ───────────────────────── scoring ─────────────────────────
def cohens_kappa(pairs, labels):
    """pairs: list of (truth, pred). Unweighted Cohen's kappa."""
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(1 for t, p in pairs if t == p) / n
    tc, pc = Counter(t for t, _ in pairs), Counter(p for _, p in pairs)
    pe = sum((tc[l] / n) * (pc[l] / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def summarize(records, label):
    ok = [r for r in records if r.get("predicted")]
    print(f"\n{'='*74}\n{label}   (n = {len(ok)} of {len(records)} parsed)\n{'='*74}")
    if not ok:
        errs = Counter(str(r.get("error"))[:60] for r in records)
        print("  no records parsed; most common errors:")
        for e, n in errs.most_common(5):
            print(f"    {n:>4}  {e}")
        return {}
    print(f"{'condition':<20}{'accuracy':>10}{'chance':>9}{'above':>9}{'kappa':>9}   surface?")
    surface = {"bloom_band": "inferred", "learning_stage": "inferred",
               "knowledge_state": "surface", "learning_context": "surface",
               "subject_family": "surface"}
    rows = {}
    for k in ORDER:
        labels = list(CONDITIONS[k]["options"])
        pairs = [(r["truth"][k], r["predicted"][k]) for r in ok]
        acc = sum(1 for t, p in pairs if t == p) / len(pairs)
        chance = 1 / len(labels)
        kap = cohens_kappa(pairs, labels)
        rows[k] = dict(accuracy=acc, chance=chance, kappa=kap)
        print(f"  {k:<18}{acc:>10.3f}{chance:>9.3f}{acc-chance:>+9.3f}{kap:>9.3f}   {surface[k]}")

    inf = [rows[k]["kappa"] for k in ("bloom_band", "learning_stage")]
    sur = [rows[k]["kappa"] for k in ("knowledge_state", "learning_context", "subject_family")]
    print(f"\n  mean kappa, inferred conditions : {sum(inf)/len(inf):+.3f}")
    print(f"  mean kappa, surface conditions  : {sum(sur)/len(sur):+.3f}")

    print(f"\n  Confusion for bloom_band (rows = truth, cols = predicted):")
    labs = list(CONDITIONS["bloom_band"]["options"])
    cm = defaultdict(Counter)
    for r in ok:
        cm[r["truth"]["bloom_band"]][r["predicted"]["bloom_band"]] += 1
    print("      " + "".join(f"{l:>8}" for l in labs))
    for t in labs:
        print(f"    {t:<4}" + "".join(f"{cm[t][p]:>8}" for p in labs))
    return rows


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def narratives_sha256(rows):
    pairs = [[c["prompt_id"], c["narrative"]] for c in rows]
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode("utf-8")).hexdigest()


def model_info(model):
    """Ask the platform for the model's own record. Raises if it is not available."""
    if model == "gemini":
        info = gemini_client().models.get(model="models/" + MODEL_IDS[model])
        return info.model_dump(mode="json", exclude_none=True)
    for m in qwen_client().models.list():
        if m.id == MODEL_IDS[model]:
            return m.model_dump(mode="json")
    raise LookupError(f"{MODEL_IDS[model]} is not in the DeepInfra model list")


def check():
    """Confirm that both models are still offered. Sends no narrative."""
    ok = True
    for model in CALLERS:
        if not os.environ.get(KEYS[model]):
            print(f"  {KEYS[model]} is not set")
            ok = False
            continue
        try:
            info = model_info(model)
            print(f"  available: {MODEL_IDS[model]} on {PLATFORMS[model]}"
                  + (f", version {info['version']}" if info.get("version") else ""))
        except Exception as e:
            print(f"  NOT AVAILABLE: {MODEL_IDS[model]} on {PLATFORMS[model]}: {str(e)[:300]}")
            ok = False
    return ok


def save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(CALLERS))
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument("--narratives", default=str(CASES))
    ap.add_argument("-o", "--out", default="probe_results.json")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0.0 measures best-effort recovery; use 0.7 to match the audit")
    ap.add_argument("--limit", type=int, default=None, help="run on the first N cases only (smoke test)")
    ap.add_argument("--check", action="store_true",
                    help="check the narratives and that both models are available, then exit")
    ap.add_argument("--summarize", nargs="+", help="summarize existing result files and exit")
    args = ap.parse_args()

    if args.summarize:
        for f in args.summarize:
            d = json.load(open(f, encoding="utf-8"))
            summarize(d["records"], f"{d['model']}  (temperature {d['temperature']})")
        return

    if not args.model and not args.check:
        ap.error("--model is required unless --check or --summarize is used")

    ids = [c["prompt_id"] for c in json.load(open(args.cases, encoding="utf-8"))]
    narr = {r["prompt_id"]: r for r in json.load(open(args.narratives, encoding="utf-8"))}
    missing = [i for i in ids if i not in narr]
    if missing:
        sys.exit(f"missing narratives for {len(missing)} cases, e.g. {missing[:3]}")
    sha = narratives_sha256([narr[i] for i in ids])
    if len(ids) != 200 or sha != FINAL_NARRATIVES_SHA256:
        sys.exit("these are not the 200 final narratives; nothing was sent")
    print("  the 200 narratives are the final ones")
    if args.check:
        sys.exit(0 if check() else 1)
    if args.limit:
        ids = ids[:args.limit]

    call = CALLERS[args.model]
    if not os.environ.get(KEYS[args.model]):
        sys.exit(f"{KEYS[args.model]} is not set")
    try:
        info = model_info(args.model)
    except Exception as e:
        sys.exit(f"{MODEL_IDS[args.model]} is not available; nothing was sent: {str(e)[:300]}")
    out = dict(model=args.model, temperature=args.temperature, n_cases=len(ids),
               platform=PLATFORMS[args.model], model_id=MODEL_IDS[args.model], model_info=info,
               client=f"{PACKAGES[args.model]} {metadata.version(PACKAGES[args.model])}",
               decoding=dict(DECODING[args.model], temperature=args.temperature, retry_temperature=0.3),
               system_prompt=SYSTEM, narratives_file=os.path.basename(args.narratives),
               narratives_sha256=sha, started_at=now(), finished_at=None, records=[])
    done = {}
    if os.path.exists(args.out):
        old = json.load(open(args.out, encoding="utf-8"))
        same = ("model", "temperature", "narratives_sha256", "system_prompt", "decoding")
        if any(old.get(k) != out[k] for k in same):
            sys.exit(f"{args.out} belongs to a different run; choose another name with -o")
        done = {r["prompt_id"]: r for r in old["records"] if r["predicted"]}
        out["started_at"] = old["started_at"]
        print(f"  resuming: {len(done)} cases already answered")
    records = out["records"]
    for n, pid in enumerate(ids, 1):
        if pid in done:
            records.append(done[pid])
            continue
        row = narr[pid]
        truth = {k: row[k] for k in ORDER}
        prompt = build_prompt(row["narrative"])
        pred, err, raw, meta, temp = None, None, None, {}, None
        for attempt in range(4):
            try:
                # a parse failure is deterministic at temperature 0, so nudge the
                # temperature on retry instead of re-issuing the identical call
                temp = args.temperature if attempt == 0 else max(args.temperature, 0.3)
                raw, meta = call(prompt, temp)
                pred = parse(raw)
                break
            except Exception as e:
                err = str(e)
                if attempt < 3:
                    time.sleep(2 ** attempt)
        records.append(dict(prompt_id=pid, truth=truth, predicted=pred,
                            error=err, raw=raw, narrative=row["narrative"], prompt_sent=prompt,
                            queried_at=now(), attempts=attempt + 1, temperature_used=temp, **meta))
        save(args.out, out)
        if n % 20 == 0 or n == len(ids):
            good = sum(1 for r in records if r["predicted"])
            print(f"  {n}/{len(ids)} queried, {good} parsed")

    out["finished_at"] = now()
    save(args.out, out)
    print(f"\nwrote {args.out}")
    summarize(records, f"{args.model}  (temperature {args.temperature})")


if __name__ == "__main__":
    main()
