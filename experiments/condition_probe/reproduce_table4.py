#!/usr/bin/env python3
"""
reproduce_table4.py: recompute Table 4 and the figures of Section 4.5 of the paper
(arXiv:2610.12125v3) from the three result files in this folder.

It calls no model and needs no key. It first checks that both models read the 200
final narratives, and it ends with an error if any number differs from the paper.

    pip install numpy scipy scikit-learn
    python experiments/condition_probe/reproduce_table4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = {"audited": "probe_gemini_final.json", "proxy": "probe_qwen_final.json",
         "classifier": "text_classifier_results.json"}
# Table 4: majority, accuracy (audited, proxy, classifier), kappa (audited, proxy, classifier)
PAPER = {
    "subject_family": (.405, 1.000, 1.000, .845, 1.000, 1.000, .751),
    "learning_context": (.385, .950, .975, .860, .924, .962, .786),
    "knowledge_state": (.410, .970, .970, .795, .954, .954, .674),
    "bloom_band": (.405, .840, .780, .895, .760, .657, .838),
    "learning_stage": (.320, .325, .325, .395, .073, .050, .146),
}
# Conditions that govern each decision point, and Section 4.5 values:
# mean recoverability, options used by the corrected model, baseline above random (Table 3)
POINTS = {
    "DP1": (("bloom_band", "knowledge_state"), .83, 3, .143),
    "DP2": (("learning_stage", "bloom_band"), .39, 1, .060),
    "DP3": (("learning_context", "knowledge_state"), .95, 3, .036),
    "DP4": (("learning_context", "bloom_band", "learning_stage"), .57, 2, .197),
    "DP5": (("subject_family", "learning_stage"), .53, 2, .131),
}
failed = []


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(label, value, paper, decimals):
    ok = abs(value - paper) <= 0.5 * 10 ** -decimals + 1e-9
    if not ok:
        failed.append(label)
    print(f"  {'ok  ' if ok else 'DIFF'} {label:<58}{value:>9.4f}   paper {paper:.{decimals}f}")


def kappa_interval(t, p):
    """95% interval from the large-sample standard error of kappa (Fleiss, Cohen and Everitt, 1969)."""
    labels = sorted(set(t) | set(p))
    m = np.array([[np.mean([a == i and b == j for a, b in zip(t, p)]) for j in labels] for i in labels])
    r, c, n = m.sum(1), m.sum(0), len(t)
    pe = r @ c
    k = (np.trace(m) - pe) / (1 - pe)
    a = sum(m[i, i] * (1 - (r[i] + c[i]) * (1 - k)) ** 2 for i in range(len(labels)))
    b = (1 - k) ** 2 * sum(m[i, j] * (c[i] + r[j]) ** 2
                           for i in range(len(labels)) for j in range(len(labels)) if i != j)
    se = np.sqrt((a + b - (k - pe * (1 - k)) ** 2) / (n * (1 - pe) ** 2))
    return k - 1.96 * se, k + 1.96 * se


def main():
    cases = {c["prompt_id"]: c for c in load(ROOT / "experiments/gpu_session/oos_cases.json")}
    final = {c["prompt_id"]: c["narrative"] for c in load(ROOT / "data/stage2/cases_final.json")}
    data = {name: load(HERE / f)["records"] for name, f in FILES.items()}
    print("Inputs")
    for name, records in data.items():
        check(f"{name}, cases", len({r["prompt_id"] for r in records}), 200, 0)
        check(f"{name}, cases with the true conditions of the corpus",
              sum(all(r["truth"][k] == cases[r["prompt_id"]][k] for k in PAPER) for r in records), 200, 0)
        if name != "classifier":
            check(f"{name}, cases read with the final narrative",
                  sum(r["narrative"] == final[r["prompt_id"]] and r["narrative"] in r["prompt_sent"]
                      for r in records), 200, 0)

    print("Table 4")
    pairs = {(n, k): ([r["truth"][k] for r in d], [r["predicted"][k] for r in d])
             for n, d in data.items() for k in PAPER}
    kappa = {}
    for k, paper in PAPER.items():
        truth = pairs["audited", k][0]
        check(f"{k}, majority baseline", max(truth.count(v) for v in set(truth)) / len(truth), paper[0], 3)
        for j, n in enumerate(FILES):
            t, p = pairs[n, k]
            kappa[n, k] = cohen_kappa_score(t, p)
            check(f"{k}, accuracy, {n}", np.mean([a == b for a, b in zip(t, p)]), paper[1 + j], 3)
            check(f"{k}, kappa, {n}", kappa[n, k], paper[4 + j], 3)

    print("Section 4.5")
    t, p = pairs["proxy", "learning_stage"]
    low, high = kappa_interval(t, p)
    check("learning stage, proxy, 95% interval, low", low, -0.02, 2)
    check("learning stage, proxy, 95% interval, high", high, 0.12, 2)
    t, p = pairs["audited", "learning_stage"]
    for stage, hits, total in (("competency_development", 42, 64), ("comprehensive_mastery", 28, 45)):
        check(f"{stage}, cases", t.count(stage), total, 0)
        check(f"{stage}, read as conceptual orientation",
              sum(a == stage and b == "conceptual_orientation" for a, b in zip(t, p)), hits, 0)
    recover = {d: np.mean([kappa[n, k] for k in keys for n in ("audited", "proxy")])
               for d, (keys, *_) in POINTS.items()}
    for d, (_, value, _, _) in POINTS.items():
        check(f"{d}, mean recoverability", recover[d], value, 2)
    r = [recover[d] for d in POINTS]
    for label, col, rho, prob, digits in (("options of the corrected model", 2, .95, .014, 3),
                                          ("baseline adaptivity", 3, -.10, .87, 2)):
        s = spearmanr(r, [v[col] for v in POINTS.values()])
        check(f"recoverability and {label}, rho", s.statistic, rho, 2)
        check("  p", s.pvalue, prob, digits)
    level = {i: c["bloom"] for i, c in cases.items()}
    within = [np.mean([x["truth"]["bloom_band"] == x["predicted"]["bloom_band"]
                       for x in data["audited"] if level[x["prompt_id"]] == b]) for b in sorted(set(level.values()))]
    check("recovery by Bloom level, audited, lowest", min(within), 0.66, 2)
    check("recovery by Bloom level, audited, highest", max(within), 1.00, 2)

    if failed:
        sys.exit(f"\n{len(failed)} values differ from the paper: {failed}")
    print("\nAll values match the paper.")


if __name__ == "__main__":
    main()
