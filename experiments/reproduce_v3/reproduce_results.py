#!/usr/bin/env python3
"""
reproduce_results.py: recompute the numbers of Sections 4.1 to 4.4 of the paper
(arXiv:2610.12125v3) from the files released in this repository.

Every line prints the value computed here next to the value printed in the paper.
The script ends with an error if any of them differs. It calls no model and needs
no key. Table 4 and Section 4.5 have their own script, in ../condition_probe.

This script was written for the release of v3. It is not the code that produced
the first versions of these analyses.

    pip install numpy scipy scikit-learn
    python experiments/reproduce_v3/reproduce_results.py
"""
import csv
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "gpu_session"))
from pai_lib import DP_SPEC, DPS  # noqa: E402

CONDITIONS = ["bloom_band", "knowledge_state", "learning_stage", "learning_context", "subject_family"]
STAGES = ["conceptual_orientation", "skill_building", "competency_development", "comprehensive_mastery"]
ITEMS = ["Q1_overall", "Q2_difficulty", "Q3_tasks", "Q4_guidance", "Q5_engagement", "Q6_subject"]
FAILED = []


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def rows(path):
    with open(ROOT / path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(label, value, paper, decimals=2):
    """Compare a value with the paper at the precision the paper prints."""
    ok = abs(value - paper) <= 0.5 * 10 ** -decimals + 1e-9
    if not ok:
        FAILED.append(label)
    print(f"  {'ok  ' if ok else 'DIFF'} {label:<66}{value:>11.4f}   paper {paper:.{decimals}f}")


def below(label, value, limit):
    ok = value < limit
    if not ok:
        FAILED.append(label)
    print(f"  {'ok  ' if ok else 'DIFF'} {label:<66}{value:>11.2g}   paper < {limit}")


# ───────────────────────── scoring ─────────────────────────
def option_score(dp, option, case):
    return float(np.mean([matrix[option][case[key]] for matrix, key in DP_SPEC[dp]]))


def best_options(dp, case):
    s = {o: option_score(dp, o, case) for o in "abcd"}
    return [o for o in "abcd" if s[o] > max(s.values()) - 1e-9]


def selections(response):
    """Five activities, each a list with the option chosen at DP1 to DP5."""
    acts = response if isinstance(response, list) else (
        response.get("activities") or response.get("sequence") or list(response.values()))
    return [[a[d]["selection"] if isinstance(a[d], dict) else a[d] for d in DPS] for a in acts]


def dp_scores(seq, case):
    return np.array([np.mean([option_score(d, a[j], case) for a in seq]) for j, d in enumerate(DPS)])


def pai(seq, case):
    return float(dp_scores(seq, case).mean())


def repetition(seq):
    return float(np.mean([max(Counter(a[j] for a in seq).values()) / len(seq) for j in range(5)]))


def entropy(seq):
    out = []
    for j in range(5):
        p = np.array(list(Counter(a[j] for a in seq).values())) / len(seq)
        out.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(out))


def mean_over(fn, ids):
    return float(np.mean([fn(i) for i in ids]))


def rho(x, y):
    return spearmanr(np.round(x, 6), np.round(y, 6))


def alpha_ordinal(units):
    """Krippendorff's alpha with the ordinal distance. units: one list of ratings per case."""
    values = sorted({v for u in units for v in u})
    pos = {v: k for k, v in enumerate(values)}
    o = np.zeros((len(values),) * 2)
    for u in units:
        if len(u) > 1:
            for a, b in itertools.permutations(u, 2):
                o[pos[a], pos[b]] += 1 / (len(u) - 1)
    n = o.sum(1)
    d = np.zeros_like(o)
    for i in range(len(values)):
        for j in range(len(values)):
            lo, hi = min(i, j), max(i, j)
            d[i, j] = (n[lo:hi + 1].sum() - (n[lo] + n[hi]) / 2) ** 2 if lo != hi else 0
    return 1 - (o * d).sum() * (n.sum() - 1) / (np.outer(n, n) * d).sum()


# ───────────────────────── data ─────────────────────────
scored = load("data/stage5/scored_dataset.json")
case = {r["prompt_id"]: {k: r[k] for k in CONDITIONS} for r in scored}
narrative = {r["prompt_id"]: r["narrative"] for r in load("data/stage2/cases_final.json")}
audited = {r["prompt_id"]: selections(r["selections"]) for r in scored}
corpus = list(case)
targets = load("data/stage5/corrective_training_data_stratified.json")
train = [r["prompt_id"] for r in targets]
raw = {name: {r["prompt_id"]: r["post_response"] for r in load(f"data/stage5/{f}.json")["results"]}
       for name, f in {"base": "baseline_qwen_train", "r1": "post_intervention_r1", "r4": "post_intervention_r4",
                       "r8": "post_intervention_r8", "r16": "post_intervention_r16",
                       "content": "per_dp_query_train_content_level", "task": "per_dp_query_train_student_task",
                       "support": "per_dp_query_train_tutor_role",
                       "engagement": "per_dp_query_train_student_engagement"}.items()}
arm = {name: {i: selections(r) for i, r in d.items()} for name, d in raw.items()}
ratings = rows("data/stage6/ratings_anonymised.csv")
case_type = {r["case_id"]: r["case_type"] for r in ratings}
treated = sorted(i for i, t in case_type.items() if t == "intervention")
control = sorted(i for i, t in case_type.items() if t == "control")
rated = treated + control
random_score = {d: [np.mean([option_score(d, o, case[i]) for o in "abcd"]) for i in corpus] for d in DPS}


def section_4_1():
    print("\n4.1 Baseline audit and Table 3")
    p = np.array([pai(audited[i], case[i]) for i in corpus])
    check("audited model, mean PAI", p.mean(), 0.29)
    check("audited model, SD", p.std(ddof=1), 0.11)
    check("cases between 0 and 0.5 (%)", 100 * np.mean((p >= 0) & (p <= 0.5)), 96, 0)
    order = np.argsort(p, kind="stable")
    check("the 30 lowest cases are the intervention set", len({corpus[k] for k in order[:30]} & set(treated)), 30, 0)
    check("the 8 highest cases are the control set", len({corpus[k] for k in order[-8:]} & set(control)), 8, 0)
    g = np.mean([dp_scores(audited[i], case[i]) for i in corpus], 0)
    q = np.mean([dp_scores(arm["base"][i], case[i]) for i in train], 0)
    r = np.array([np.mean(random_score[d]) for d in DPS])
    table = [(.289, .143, .116, -.030, .146), (.196, .060, .090, -.045, .135), (.245, .036, .149, -.060, .209),
             (.365, .197, .246, .079, .167), (.377, .131, .325, .079, .246)]
    for j, t in enumerate(table):
        for name, v, w in zip(("Gemini raw", "Gemini above random", "Qwen raw", "Qwen above random", "random"),
                              (g[j], g[j] - r[j], q[j], q[j] - r[j], r[j]), t):
            check(f"DP{j + 1} {name}", v, w, 3)
    check("rank correlation of the two orderings", rho(g - r, q - r)[0], 0.900, 3)


def section_4_2():
    print("\n4.2 Expert judgment")
    by = defaultdict(list)
    for r in ratings:
        for q in ITEMS:
            by[r["case_id"], r["version"], q].append(int(r[q]))
    m = {k: np.mean(v) for k, v in by.items()}
    n = [len(by[i, "pre", ITEMS[0]]) for i in rated]
    check("educators", len({r["student"] for r in ratings}), 31, 0)
    check("fewest ratings per case", min(n), 4, 0)
    check("most ratings per case", max(n), 11, 0)
    check("mean ratings per case", np.mean(n), 6.5, 1)
    overall = {(i, v): m[i, v, "Q1_overall"] for i in rated for v in ("pre", "post")}
    s = {i: dp_scores(audited[i], case[i]) for i in rated}
    c = rho([s[i].mean() for i in rated], [overall[i, "pre"] for i in rated])
    check("PAI and rating, original outputs, rho", c[0], -0.14)
    check("  p", c[1], 0.39)
    per = [rho([s[i][j] for i in rated], [m[i, "pre", ITEMS[j + 1]] for i in rated]) for j in range(5)]
    check("largest |rho| of the five decision points", max(abs(x[0]) for x in per), 0.23)
    check("smallest p of the five decision points", min(x[1] for x in per), 0.17)
    check("intervention cases, mean PAI before", mean_over(lambda i: s[i].mean(), treated), 0.05)
    check("control cases, mean PAI", mean_over(lambda i: s[i].mean(), control), 0.58)
    before, after = (np.array([overall[i, v] for i in treated]) for v in ("pre", "post"))
    cb, ca = (np.array([overall[i, v] for i in control]) for v in ("pre", "post"))
    check("intervention cases, rating before", before.mean(), 4.46)
    check("intervention cases, rating after", after.mean(), 3.03)
    check("control cases, rating before", cb.mean(), 4.39)
    check("control cases, rating after", ca.mean(), 4.51)
    check("intervention against control, before, p", mannwhitneyu(before, cb).pvalue, 0.53)
    check("control, before against after, p", wilcoxon(np.round(ca - cb, 6)).pvalue, 0.38)
    for q in ITEMS:
        d = [m[i, "post", q] - m[i, "pre", q] for i in treated]
        below(f"intervention, {q}, before against after, p", wilcoxon(np.round(d, 6)).pvalue, 1e-5)
    new = {i: dp_scores(arm["r8"][i], case[i]) for i in treated}
    gain = np.array([new[i].mean() - s[i].mean() for i in treated])
    check("intervention cases, mean PAI after", mean_over(lambda i: new[i].mean(), treated), 0.43)
    check("gain in PAI", gain.mean(), 0.38)
    check("decision points that improve", (np.mean([new[i] - s[i] for i in treated], 0) > 0).sum(), 5, 0)
    c = rho(gain, after - before)
    check("gain in PAI and change in rating, rho", c[0], -0.25)
    check("  p", c[1], 0.19)
    for v, a, share in (("pre", 0.0, 90), ("post", 0.27, 52)):
        u = [by[i, v, "Q1_overall"] for i in rated]
        flat = [x for y in u for x in y]
        check(f"Krippendorff's alpha, {v}", alpha_ordinal(u), a, 1 if v == "pre" else 2)
        check(f"ratings of 4 or 5 (%), {v}", 100 * np.mean([x >= 4 for x in flat]), share, 0)

    print("  Qualitative coding")
    sheets = [{r["unit_id"]: r for r in rows(f"data/stage6/coding_sheet_coder{k}.csv")} for k in (1, 2)]
    units = rows("data/stage6/coding_units.csv")
    codes = [k for k in units[0] if re.match(r"[AB]\d_", k)]
    vec = {c: [[int(sh[u["unit_id"]][c] or 0) for u in units] for sh in sheets] + [[int(u[c]) for u in units]]
           for c in codes}
    k12 = {c: cohen_kappa_score(*vec[c][:2]) for c in codes}
    check("coded texts", len(units), 99, 0)
    check("kappa between coders, tutor role", k12["A3_tutor"], 0.65)
    check("kappa between coders, monotony", k12["B1_monotony"], 0.63)
    check("largest kappa of the other codes", max(v for c, v in k12.items() if c not in ("A3_tutor", "B1_monotony")), 0.47)
    auto = sorted(cohen_kappa_score(vec["B1_monotony"][k], vec["B1_monotony"][2]) for k in (0, 1))
    check("kappa with the procedure, monotony, lower", auto[0], 0.48)
    check("kappa with the procedure, monotony, higher", auto[1], 0.59)
    figure_5a = {("intervention", "pre"): (5, 5), ("intervention", "post"): (24, 19),
                 ("control", "pre"): (8, 0), ("control", "post"): (0, 0)}
    for group, paper in figure_5a.items():
        for k in (0, 1):
            v = [x for x, u in zip(vec["B1_monotony"][k], units) if (u["case_type"], u["version"]) == group]
            check(f"coder {k + 1}, monotony, {' '.join(group)} (%)", 100 * np.mean(v), paper[k], 0)
    corrected = [(int(u["Q1_overall"]), max(vec["B1_monotony"][0][n], vec["B1_monotony"][1][n]))
                 for n, u in enumerate(units) if (u["case_type"], u["version"]) == ("intervention", "post")]
    check("rating with a monotony critique, either coder", np.mean([q for q, x in corrected if x]), 2.2, 1)
    check("rating without it, either coder", np.mean([q for q, x in corrected if not x]), 3.2, 1)
    named = [r for r in ratings if r["version"] == "post" and r["case_type"] == "intervention"]
    mono = [r for r in named if "B1_monotony" in r["weak_codes"]]
    check("procedure, monotony in corrected outputs (%)", 100 * len(mono) / len(named), 16, 0)
    check("procedure, monotony elsewhere", sum("B1_monotony" in r["weak_codes"] for r in ratings) - len(mono), 0, 0)
    check("rating with a monotony critique, procedure", np.mean([int(r["Q1_overall"]) for r in mono]), 2.6, 1)
    check("rating without it, procedure", np.mean([int(r["Q1_overall"]) for r in named if r not in mono]), 3.1, 1)


def section_4_3():
    print("\n4.3 The degenerate optimum")
    tied = {i: [len(best_options(d, case[i])) for d in DPS] for i in corpus}
    check("tied decisions", sum(t > 1 for v in tied.values() for t in v), 3476, 0)
    check("cases with a tie", sum(max(v) > 1 for v in tied.values()), 1769, 0)
    expected = {k: np.mean([max(Counter(p).values()) / 5 for p in itertools.product(range(k), repeat=5)])
                for k in range(1, 5)}
    check("repetition if ties are drawn at random", np.mean([expected[t] for v in tied.values() for t in v]), 0.88)
    check("audited model, repetition, 2,000 cases", mean_over(lambda i: repetition(audited[i]), corpus), 0.49)
    check("audited model, entropy, 2,000 cases", mean_over(lambda i: entropy(audited[i]), corpus), 1.51)
    goal = {r["prompt_id"]: selections(json.loads(r["messages"][-1]["content"])) for r in targets}
    check("greedy targets, repetition", mean_over(lambda i: repetition(goal[i]), train), 1.0, 3)
    check("greedy targets that keep the first tied option",
          sum(goal[i][0] == [best_options(d, case[i])[0] for d in DPS] for i in train), 589, 0)
    for r in ("r1", "r4", "r8", "r16"):
        check(f"{r}, fully monotone cases (%)", 100 * mean_over(lambda i: repetition(arm[r][i]) == 1, train), 100, 0)
    for name, d, ids, want in (("audited, 589", audited, train, (.196, .486, 1.536)),
                               ("base proxy, 589", arm["base"], train, (.185, .490, 1.540))):
        for m, f, w in zip(("PAI", "repetition", "entropy"),
                           (lambda i: pai(d[i], case[i]), lambda i: repetition(d[i]), lambda i: entropy(d[i])), want):
            check(f"{name}, {m}", mean_over(f, ids), w, 3)
    for name, d, want in (("audited, 30", audited, (.049, .483)), ("base proxy, 30", arm["base"], (.060, .481))):
        check(f"{name}, PAI", mean_over(lambda i: pai(d[i], case[i]), treated), want[0], 3)
        check(f"{name}, repetition", mean_over(lambda i: repetition(d[i]), treated), want[1], 3)
    for name, w in (("r8", .41), ("content", .20), ("task", .24), ("support", .25), ("engagement", .09)):
        check(f"{name}, PAI, 589", mean_over(lambda i: pai(arm[name][i], case[i]), train), w)
    d727 = load("data/stage5/corrective_training_data_per_dp.json")
    seqs = [selections(json.loads(r["messages"][-1]["content"])) for r in d727]
    check("diversity-preserving targets, repetition (B.3)", np.mean([repetition(s) for s in seqs]), 0.60)
    check("diversity-preserving targets, entropy (B.3)", np.mean([entropy(s) for s in seqs]), 1.20)

    print("  Out of sample")
    oos = [r["prompt_id"] for r in load("experiments/gpu_session/oos_cases.json")]
    greedy = {r["prompt_id"]: selections(r["response"])
              for r in load("data/stage5/oos_results/oos_greedy_r8.json")["results"]}
    base = {}
    for r in load("data/stage5/oos_results/oos_base.json")["results"]:
        seq = selections(json.loads(re.search(r"[\[{].*[\]}]", r["raw_text"], re.S).group(0)))
        if all(o in list("abcd") for a in seq for o in a):
            base[r["prompt_id"]] = seq
    check("overlap with the training set", len(set(oos) & set(train)), 0, 0)
    check("base proxy, scored cases", len(base), 199, 0)
    check("greedy, monotone cases (%)", 100 * mean_over(lambda i: repetition(greedy[i]) == 1, oos), 100, 0)
    check("greedy, PAI", mean_over(lambda i: pai(greedy[i], case[i]), oos), 0.43)
    check("base proxy, PAI", mean_over(lambda i: pai(base[i], case[i]), base), 0.30)
    check("greedy, best-scoring options", sum(greedy[i][0][j] in best_options(d, case[i])
                                              for i in oos for j, d in enumerate(DPS)), 501, 0)
    check("attainable PAI", mean_over(lambda i: np.mean([max(option_score(d, o, case[i]) for o in "abcd")
                                                         for d in DPS]), oos), 0.70)
    check("DP2, base proxy", mean_over(lambda i: dp_scores(base[i], case[i])[1], base), 0.24)
    check("DP2, greedy", mean_over(lambda i: dp_scores(greedy[i], case[i])[1], oos), 0.04)
    check("DP2, random option", mean_over(lambda i: np.mean([option_score(DPS[1], o, case[i]) for o in "abcd"]), oos), 0.17)
    check("cases where greedy chose DP2-b", sum(all(a[1] == "b" for a in greedy[i]) for i in oos), 200, 0)
    for j, w in enumerate((3, 1, 3, 2, 2)):
        check(f"distinct options, greedy, DP{j + 1}", len({greedy[i][0][j] for i in oos}), w, 0)

    print("  Varied sequences and evolving conditions")

    def varied(i):
        out = []
        for d in DPS:
            v = sorted((option_score(d, o, case[i]) for o in "abcd"), reverse=True)
            out.append((2 * v[0] + 2 * v[1] + v[2]) / 5)
        return float(np.mean(out))
    check("two-two-one sequence, PAI, 2,000 cases", mean_over(varied, corpus), 0.43)
    check("two-two-one sequence, PAI, 200 cases", mean_over(varied, oos), 0.46)
    check("maximum PAI, 2,000 cases", mean_over(lambda i: np.mean([max(option_score(d, o, case[i]) for o in "abcd")
                                                                   for d in DPS]), corpus), 0.66)

    def evolved(c, t, step=2, informed=2):
        return dict(c, learning_stage=STAGES[min(STAGES.index(c["learning_stage"]) + t // step, 3)],
                    knowledge_state="informed" if t >= informed else c["knowledge_state"])

    def evolved_pai(seq, c, step=2, informed=2):
        return float(np.mean([[option_score(d, a[j], evolved(c, t, step, informed)) for j, d in enumerate(DPS)]
                              for t, a in enumerate(seq)]))
    change = [np.mean([int(r["Q1_overall"]) for r in ratings if r["case_id"] == i and r["version"] == "post"])
              - np.mean([int(r["Q1_overall"]) for r in ratings if r["case_id"] == i and r["version"] == "pre"])
              for i in treated]
    for name, step, informed, gain, p in (("main", 2, 2, .08, .013), ("faster", 1, 1, .00, .83), ("slower", 3, 2, .16, None)):
        a = np.array([evolved_pai(audited[i], case[i], step, informed) for i in treated])
        b = np.array([evolved_pai(arm["r8"][i], case[i], step, informed) for i in treated])
        check(f"{name} schedule, advantage of the corrected outputs", (b - a).mean(), gain)
        if p:
            check("  p", wilcoxon(np.round(b - a, 6)).pvalue, p, 3 if p < .1 else 2)
        if name == "main":
            check("  original outputs", a.mean(), 0.27)
            check("  corrected outputs", b.mean(), 0.35)
            check("  rho with the change in rating", rho(b - a, change)[0], -0.08)
    levels = [["RU", "AA", "EC"], ["novice", "informed", "misinformed"], STAGES,
              ["guided", "collaborative", "autonomous"], ["formal", "natural", "humanistic", "applied"]]
    first = either = 0
    for v in itertools.product(*levels):
        c = dict(zip(CONDITIONS, v))
        best = [[best_options(d, evolved(c, t)) for t in range(5)] for d in DPS]
        first += all(len({b[0] for b in d}) == 1 for d in best)
        either += all(set.intersection(*map(set, d)) for d in best)
    check("monotone cells of 432, first tied option", first, 45, 0)
    check("monotone cells of 432, any tied option", either, 118, 0)


def section_4_4():
    print("\n4.4 The correction in the weights (from adapter_stats.json and subspace_stats.json)")
    stats = load("adapter_stats.json")["adapters"]

    def energy(name, part):
        m = stats[name]["modules"]
        return sum(v["frobenius"] ** 2 for k, v in m.items() if part(k)) / sum(v["frobenius"] ** 2 for v in m.values())
    for r, w in (("r1", 75), ("r4", 92), ("r8", 89), ("r16", 93)):
        check(f"{r}, share of the output projection (%)", 100 * energy(f"adapter_{r}", lambda k: "unembed" in k), w, 0)
    blocks = np.zeros(4)
    for k, v in stats["adapter_r8"]["modules"].items():
        if "unembed" not in k:
            blocks[int(re.search(r"layers\.(\d+)\.", k).group(1)) // 16] += v["frobenius"] ** 2
    check("r8, block energy, lowest quartile (%)", 100 * min(blocks / blocks.sum()), 22, 0)
    check("r8, block energy, highest quartile (%)", 100 * max(blocks / blocks.sum()), 31, 0)
    share = {n: 100 * energy(n, lambda k: "unembed" in k) for n in stats if "perdp" in n}
    eng = share.pop("adapter_perdp_student_engagement")
    check("engagement adapter (%)", eng, 41, 0)
    check("other decision-point adapters, lowest (%)", min(share.values()), 66, 0)
    check("other decision-point adapters, highest (%)", max(share.values()), 80, 0)
    sub = load("subspace_stats.json")["greedy_vs_union"]
    check("greedy update inside the other subspace (%)", 100 * sub["mean_output_captured"], 4.5, 1)
    check("output side of the output projection (%)", 100 * sub["output_captured_by_type"]["model.unembed_tokens"], 48.8, 1)
    check("input side of the output projection (%)", 100 * sub["input_captured_by_type"]["model.unembed_tokens"], 3.3, 1)
    bank = {a[d]["description"] for r in targets for a in json.loads(r["messages"][-1]["content"])["activities"] for d in DPS}
    said = [a[d]["description"] for i in treated for a in raw["r8"][i]["activities"] for d in DPS]
    check("phrases in the training bank", len(bank), 100, 0)
    check("descriptions of the corrected outputs", len(said), 750, 0)
    check("descriptions copied from the bank", sum(s in bank for s in said), 748, 0)


if __name__ == "__main__":
    for section in (section_4_1, section_4_2, section_4_3, section_4_4):
        section()
    if FAILED:
        sys.exit(f"\n{len(FAILED)} values differ from the paper: {FAILED}")
    print("\nAll values match the paper.")
