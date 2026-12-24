"""Sentence-embedding classifiers for the question router (test set is NOT used).

A pretrained sentence-embedding model turns each question into a 384-number vector that captures meaning.
A logistic regression is then trained on those vectors. The embedding model itself is not trained here.

Compared with the best character n-gram model from compare_models.py, using the same
group-aware 5-fold cross-validation repeated over 5 seeds.

Run from the project folder:  .venv/bin/python scripts/embeddings.py
The first run downloads the model (about 90 MB) from the Hugging Face Hub.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
WEAK_LABEL = "reboot_code"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import MODELS  # noqa: E402  (reuse the character n-gram models)


def load(name):
    rows = list(csv.DictReader(open(DATA / f"{name}.csv", newline="")))
    return [r["question"] for r in rows], [r["label"] for r in rows], [r["group"] for r in rows]


def lr(C=10.0):
    return LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=0)


def fit_predict_embeddings(Etr, ytr, Ete, _Ttr, _Tte):
    return lr().fit(Etr, ytr).predict(Ete)


def fit_predict_combined(Etr, ytr, Ete, Ttr, Tte):
    # Embeddings + character n-gram TF-IDF side by side. TF-IDF is fitted on the training fold only.
    vec = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    Atr = hstack([csr_matrix(Etr), vec.fit_transform(Ttr)]).tocsr()
    Ate = hstack([csr_matrix(Ete), vec.transform(Tte)]).tocsr()
    return lr().fit(Atr, ytr).predict(Ate)


def cv_score(fit_predict, E, texts, y, groups, labels):
    y, groups, texts = np.array(y), np.array(groups), np.array(texts)
    accs, f1s, weak = [], [], []
    for s in SEEDS:
        pred = np.empty(len(y), dtype=object)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        for tr, te in cv.split(texts, y, groups):
            pred[te] = fit_predict(E[tr], y[tr], E[te], texts[tr].tolist(), texts[te].tolist())
        accs.append(accuracy_score(y, pred))
        f1s.append(f1_score(y, pred, average="macro"))
        weak.append(f1_score(y, pred, average=None, labels=labels)[labels.index(WEAK_LABEL)])
    return accs, f1s, weak


def main():
    Xtr, ytr, gtr = load("train")
    Xva, yva, gva = load("val")
    Xall, yall, gall = Xtr + Xva, ytr + yva, gtr + gva
    labels = sorted(set(yall))

    print(f"loading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    E = model.encode(Xall, normalize_embeddings=True, show_progress_bar=False)
    print("embeddings:", E.shape)

    head = f"{'model':<58} {'CV acc':>13} {'CV macro F1':>15} {WEAK_LABEL + ' F1':>16}"
    lines = [head, "-" * len(head)]

    def add(name, accs, f1s, weak):
        lines.append(f"{name:<58} {np.mean(accs):>6.3f}+/-{np.std(accs):.3f} "
                     f"{np.mean(f1s):>8.3f}+/-{np.std(f1s):.3f} {np.mean(weak):>9.3f}+/-{np.std(weak):.2f}")

    # Reference: best character n-gram model (E) from compare_models.py, same folds and seeds.
    ref_name = next(k for k in MODELS if k.startswith("E."))
    ref_make = MODELS[ref_name]
    xs, ys, gs = np.array(Xall), np.array(yall), np.array(gall)

    def ref_fit_predict(_Etr, ytr_, _Ete, Ttr, Tte):
        return ref_make().fit(Ttr, ytr_).predict(Tte)

    add("E. words + chars + linear SVM (from compare_models.py)",
        *cv_score(ref_fit_predict, E, Xall, yall, gall, labels))
    add("F. sentence embeddings (MiniLM) + logistic regression",
        *cv_score(fit_predict_embeddings, E, Xall, yall, gall, labels))
    add("G. embeddings + char 2-5 grams + logistic regression",
        *cv_score(fit_predict_combined, E, Xall, yall, gall, labels))

    lines += ["", f"Embedding model: {MODEL_NAME} (pretrained, not fine-tuned).",
              f"CV = group-aware 5-fold on train+val ({len(yall)} rows), repeated over seeds {SEEDS}. Test set not used."]
    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "embeddings_comparison.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
