"""Baseline question router: TF-IDF features + logistic regression.

Labels: power_order, oxygen_table, comms_formula, cooling_formula, reboot_code, general.

By default this trains on data/train.csv and evaluates on data/val.csv.
The test set is NOT touched unless you pass --test (do that once, at the very end).

Run from the project folder:
    .venv/bin/python scripts/baseline.py
    .venv/bin/python scripts/baseline.py --test
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 42


def load(name):
    rows = list(csv.DictReader(open(DATA / f"{name}.csv", newline="")))
    return (
        [r["question"] for r in rows],
        [r["label"] for r in rows],
        [r["group"] for r in rows],
    )


def make_model():
    # Word 1- and 2-grams, lowercase. class_weight="balanced" because 'general' is the biggest class.
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
    )


def report(title, y_true, y_pred, labels, texts):
    lines = [f"=== {title} ===",
             f"accuracy : {accuracy_score(y_true, y_pred):.3f}",
             f"macro F1 : {f1_score(y_true, y_pred, average='macro'):.3f}",
             "",
             classification_report(y_true, y_pred, labels=labels, zero_division=0),
             "confusion matrix (rows = true, columns = predicted):",
             "labels: " + ", ".join(labels)]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    for lab, row in zip(labels, cm):
        lines.append(f"{lab:<16}" + " ".join(f"{v:>3}" for v in row))
    wrong = [(t, a, p) for t, a, p in zip(texts, y_true, y_pred) if a != p]
    lines += ["", f"wrong predictions: {len(wrong)} of {len(y_true)}"]
    for t, a, p in wrong:
        lines.append(f'  "{t}"  true={a}  predicted={p}')
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="evaluate on the test set (use once, at the end)")
    args = ap.parse_args()

    Xtr, ytr, gtr = load("train")
    Xva, yva, gva = load("val")
    labels = sorted(set(ytr))
    out = []

    # 1) Dumb baseline: always predict the most common label. Anything useful must beat this.
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    out.append(report("Majority-class baseline (validation)", yva, dummy.predict(Xva), labels, Xva))

    # 2) TF-IDF + logistic regression, trained on train, evaluated on validation.
    model = make_model().fit(Xtr, ytr)
    out.append(report("TF-IDF + logistic regression (validation)", yva, model.predict(Xva), labels, Xva))

    # 3) Group-aware 5-fold cross-validation on train+val: a steadier estimate than 18 validation rows.
    Xall, yall, gall = Xtr + Xva, ytr + yva, gtr + gva
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred = cross_val_predict(make_model(), Xall, yall, cv=cv, groups=gall)
    out.append(report("5-fold group-aware cross-validation (train + val)", yall, pred, labels, Xall))

    # 4) Test set: only on request.
    if args.test:
        Xte, yte, _ = load("test")
        final = make_model().fit(Xall, yall)
        out.append(report("FINAL: trained on train+val, evaluated on TEST", yte, final.predict(Xte), labels, Xte))
    else:
        out.append("(test set not evaluated: run with --test once, at the very end)")

    text = "\n\n".join(out)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / ("baseline_with_test.txt" if args.test else "baseline.txt")).write_text(text + "\n")


if __name__ == "__main__":
    main()
