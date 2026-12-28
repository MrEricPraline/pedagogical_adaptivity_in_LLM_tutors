#!/usr/bin/env python3
"""
text_classifier.py: how much of each condition can be read from the narrative text?

This is the "text classifier" of Table 4 (arXiv:2610.12125v3): TF-IDF features and
logistic regression, with five-fold cross-validation on the 200 final out-of-sample
narratives in experiments/gpu_session/oos_cases.json. It calls no model and needs
no key.

    pip install numpy scipy scikit-learn
    python experiments/condition_probe/text_classifier.py

The features are fitted once on the 200 narratives. The labels are only used inside
each training fold.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

# scikit-learn 1.10 announces that C will be renamed; the result is the same.
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).resolve().parent
CASES = HERE.parent / "gpu_session" / "oos_cases.json"
OUT = HERE / "text_classifier_results.json"
CONDITIONS = ["subject_family", "learning_context", "knowledge_state", "bloom_band", "learning_stage"]


def main():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    texts = [c["narrative"] for c in cases]
    x = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    metrics = {}
    records = [{"prompt_id": c["prompt_id"], "truth": {}, "predicted": {}} for c in cases]
    for key in CONDITIONS:
        y = np.array([c[key] for c in cases])
        predicted = np.empty_like(y)
        for train, test in folds.split(texts, y):
            model = LogisticRegression(C=10, max_iter=1000).fit(x[train], y[train])
            predicted[test] = model.predict(x[test])
        metrics[key] = {
            "majority_baseline": float(max(np.mean(y == v) for v in set(y))),
            "accuracy": float(np.mean(predicted == y)),
            "kappa": float(cohen_kappa_score(y, predicted)),
        }
        for record, t, p in zip(records, y, predicted):
            record["truth"][key], record["predicted"][key] = str(t), str(p)
        m = metrics[key]
        print(f"{key:<18} majority {m['majority_baseline']:.3f}  accuracy {m['accuracy']:.3f}  kappa {m['kappa']:.3f}")
    result = {
        "narratives_file": "experiments/gpu_session/oos_cases.json",
        "n_cases": len(cases),
        "features": "TF-IDF, 1-2 grams, min_df=2, sublinear_tf, fitted on the 200 narratives",
        "classifier": "LogisticRegression(C=10, max_iter=1000)",
        "validation": "StratifiedKFold(n_splits=5, shuffle=True, random_state=0)",
        "scikit_learn": sklearn.__version__,
        "metrics": metrics,
        "records": records,
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
