"""Compare text classifiers for the question router (test set is NOT used).

Every model is scored two ways:
  - validation: train on data/train.csv, score on data/val.csv (18 rows, noisy)
  - cross-validation: group-aware 5-fold on train+val (110 rows), repeated with 5 seeds,
    reported as mean +/- standard deviation (steadier than a single run)

Run from the project folder:  .venv/bin/python scripts/compare_models.py
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
WEAK_LABEL = "reboot_code"  # the label the baseline struggled with


def load(name):
    rows = list(csv.DictReader(open(DATA / f"{name}.csv", newline="")))
    return [r["question"] for r in rows], [r["label"] for r in rows], [r["group"] for r in rows]


def words():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True)


def chars():
    # char_wb pads each word with spaces, so n-grams stay inside words; helps with typos like "freq", "o2".
    return TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)


def both():
    return FeatureUnion([("words", words()), ("chars", chars())])


def lr():
    return LogisticRegression(max_iter=3000, class_weight="balanced", random_state=0)


def svm():
    return LinearSVC(class_weight="balanced", random_state=0)


MODELS = {
    "A. word 1-2 grams + logistic regression (baseline)": lambda: make_pipeline(words(), lr()),
    "B. char 2-5 grams + logistic regression": lambda: make_pipeline(chars(), lr()),
    "C. words + chars + logistic regression": lambda: make_pipeline(both(), lr()),
    "D. char 2-5 grams + linear SVM": lambda: make_pipeline(chars(), svm()),
    "E. words + chars + linear SVM": lambda: make_pipeline(both(), svm()),
}


def main():
    Xtr, ytr, gtr = load("train")
    Xva, yva, gva = load("val")
    Xall, yall, gall = Xtr + Xva, ytr + yva, gtr + gva
    labels = sorted(set(yall))
    weak_idx = labels.index(WEAK_LABEL)

    lines = [f"{'model':<52} {'val acc':>7} {'val F1':>6} | {'CV acc':>13} {'CV macro F1':>15} {WEAK_LABEL + ' F1':>16}"]
    lines.append("-" * len(lines[0]))
    for name, make in MODELS.items():
        v = make().fit(Xtr, ytr).predict(Xva)
        accs, f1s, weak = [], [], []
        for s in SEEDS:
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
            p = cross_val_predict(make(), Xall, yall, cv=cv, groups=gall)
            accs.append(accuracy_score(yall, p))
            f1s.append(f1_score(yall, p, average="macro"))
            weak.append(f1_score(yall, p, average=None, labels=labels)[weak_idx])
        lines.append(
            f"{name:<52} {accuracy_score(yva, v):>7.3f} {f1_score(yva, v, average='macro'):>6.3f} | "
            f"{np.mean(accs):>6.3f}+/-{np.std(accs):.3f} {np.mean(f1s):>8.3f}+/-{np.std(f1s):.3f} "
            f"{np.mean(weak):>9.3f}+/-{np.std(weak):.2f}"
        )

    lines += ["",
              f"CV = group-aware 5-fold on train+val ({len(yall)} rows), repeated over seeds {SEEDS}.",
              f"Validation has only {len(yva)} rows, so treat its numbers as rough. The test set was not used."]
    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "model_comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
