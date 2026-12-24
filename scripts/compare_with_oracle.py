"""Compare ORACLE's hand-written router with the trained embedding model (test set NOT used).

ORACLE's predictions come from scripts/oracle_router_eval.gd (the game's real routing code), saved in
results/oracle_router_predictions.csv. ORACLE has no training, so it is scored on the same 110 rows
(train + validation) that the trained models were cross-validated on.

The trained model is model F from embeddings.py: sentence embeddings + logistic regression,
scored with group-aware 5-fold cross-validation, averaged over 5 seeds.

Run from the project folder:  .venv/bin/python scripts/compare_with_oracle.py
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embeddings import MODEL_NAME, SEEDS, fit_predict_embeddings, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def binary(labels):
    return ["rule" if lab != "general" else "general" for lab in labels]


def main():
    Xtr, ytr, gtr = load("train")
    Xva, yva, gva = load("val")
    texts, y, groups = Xtr + Xva, ytr + yva, gtr + gva
    ids = [r["id"] for name in ("train", "val") for r in csv.DictReader(open(ROOT / "data" / f"{name}.csv", newline=""))]
    labels = sorted(set(y))

    oracle = {r["id"]: r["oracle_label"] for r in csv.DictReader(open(RESULTS / "oracle_router_predictions.csv", newline=""))}
    p_oracle = [oracle[i] for i in ids]

    # Trained model: out-of-fold predictions for each seed.
    E = SentenceTransformer(MODEL_NAME).encode(texts, normalize_embeddings=True, show_progress_bar=False)
    ya, ga, ta = np.array(y), np.array(groups), np.array(texts)
    preds = []
    for s in SEEDS:
        p = np.empty(len(ya), dtype=object)
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s).split(ta, ya, ga):
            p[te] = fit_predict_embeddings(E[tr], ya[tr], E[te], None, None)
        preds.append(list(p))

    def mean_over_seeds(fn):
        return float(np.mean([fn(p) for p in preds]))

    out = [f"Rows scored: {len(y)} (train + validation). Test set not used.", ""]
    out.append(f"{'':<46} {'ORACLE router':>14} {'Trained model F':>16}")
    rows = [
        ("6-label accuracy", accuracy_score(y, p_oracle), mean_over_seeds(lambda p: accuracy_score(y, p))),
        ("6-label macro F1", f1_score(y, p_oracle, average="macro"), mean_over_seeds(lambda p: f1_score(y, p, average="macro"))),
        ("rule-vs-general accuracy (ORACLE's real decision)", accuracy_score(binary(y), binary(p_oracle)),
         mean_over_seeds(lambda p: accuracy_score(binary(y), binary(p)))),
        ("rule-vs-general macro F1", f1_score(binary(y), binary(p_oracle), average="macro"),
         mean_over_seeds(lambda p: f1_score(binary(y), binary(p), average="macro"))),
    ]
    for name, a, b in rows:
        out.append(f"{name:<46} {a:>14.3f} {b:>16.3f}")

    out += ["", "Per-label F1:", f"{'label':<18} {'ORACLE':>8} {'Model F':>8}"]
    f_oracle = f1_score(y, p_oracle, average=None, labels=labels)
    f_model = np.mean([f1_score(y, p, average=None, labels=labels) for p in preds], axis=0)
    for lab, a, b in zip(labels, f_oracle, f_model):
        out.append(f"{lab:<18} {a:>8.2f} {b:>8.2f}")

    wrong = [(t, a, p) for t, a, p in zip(texts, y, p_oracle) if a != p]
    out += ["", f"ORACLE router: {len(wrong)} wrong of {len(y)}. Mistakes by (true -> predicted):"]
    for (a, p), n in Counter((a, p) for _, a, p in wrong).most_common():
        out.append(f"  {a} -> {p}: {n}")
    out += ["", "ORACLE's wrong answers:"]
    out += [f'  "{t}"  true={a}  oracle={p}' for t, a, p in wrong]

    text = "\n".join(out)
    print(text)
    (RESULTS / "oracle_comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
