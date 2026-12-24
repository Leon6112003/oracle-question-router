"""Final evaluation: run ONCE, after the training data is frozen.

1. Choose how to combine ORACLE's router with the trained model using cross-validation on
   train+validation only (no test data involved).
2. Train the final models on train+validation.
3. Score every system once on two held-out sets:
     - data/test.csv         (internal test split of questions.csv)
     - data/friend_test.csv  (35 questions written by a classmate)

Systems: ORACLE router, word-ngram baseline (A), best character model (E),
sentence-embedding model (F), and the chosen router+model combination.

Run from the project folder:  .venv/bin/python scripts/final_evaluation.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import MODELS  # noqa: E402
from embeddings import MODEL_NAME, SEEDS, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"


def read_rows(name):
    return list(csv.DictReader(open(DATA / f"{name}.csv", newline="")))


def router_labels(pred_file, rows):
    pred = {r["id"]: r["oracle_label"] for r in csv.DictReader(open(RESULTS / pred_file, newline=""))}
    return [pred[r["id"]] for r in rows]


def lr():
    return LogisticRegression(C=10.0, max_iter=5000, class_weight="balanced", random_state=0)


def combine_router_first(router, model):
    """Router's rule label if it found one, otherwise the model's label."""
    return [r if r != "general" else m for r, m in zip(router, model)]


def combine_model_first(router, model):
    """Model's rule label if it found one; if the model says general but the router found a rule, use the router."""
    return [m if m != "general" else r for r, m in zip(router, model)]


COMBOS = {"router first, model fills in": combine_router_first, "model first, router backs up": combine_model_first}


def binary(labels):
    return ["rule" if x != "general" else "general" for x in labels]


def main():
    tv_rows = read_rows("train") + read_rows("val")
    te_rows, fr_rows = read_rows("test"), read_rows("friend_test")
    X_tv, y_tv, g_tv = [r["question"] for r in tv_rows], [r["label"] for r in tv_rows], [r["group"] for r in tv_rows]
    router_tv = router_labels("oracle_router_predictions.csv", tv_rows)
    router_te = router_labels("oracle_router_predictions.csv", te_rows)
    router_fr = router_labels("oracle_router_friend_predictions.csv", fr_rows)

    embedder = SentenceTransformer(MODEL_NAME)
    enc = lambda texts: embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    E_tv, E_te, E_fr = enc(X_tv), enc([r["question"] for r in te_rows]), enc([r["question"] for r in fr_rows])

    # ---- Step 1: choose the combination using cross-validation on train+val only ----
    ya, ga = np.array(y_tv), np.array(g_tv)
    scores = {name: [] for name in COMBOS}
    scores["model F alone"] = []
    scores["router alone"] = [f1_score(y_tv, router_tv, average="macro")]
    for s in SEEDS:
        oof = np.empty(len(ya), dtype=object)
        for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s).split(E_tv, ya, ga):
            oof[te] = lr().fit(E_tv[tr], ya[tr]).predict(E_tv[te])
        scores["model F alone"].append(f1_score(y_tv, list(oof), average="macro"))
        for name, fn in COMBOS.items():
            scores[name].append(f1_score(y_tv, fn(router_tv, list(oof)), average="macro"))
    out = ["STEP 1: choosing the combination (cross-validation on train+val, macro F1, mean over 5 seeds)"]
    for name, v in scores.items():
        out.append(f"  {name:<34} {np.mean(v):.3f}")
    best = max(COMBOS, key=lambda n: np.mean(scores[n]))
    out.append(f"  chosen combination: {best}")

    # ---- Step 2: final models trained on train+val ----
    model_f = lr().fit(E_tv, y_tv)
    model_e = MODELS[next(k for k in MODELS if k.startswith("E."))]().fit(X_tv, y_tv)
    model_a = MODELS[next(k for k in MODELS if k.startswith("A."))]().fit(X_tv, y_tv)

    # ---- Step 3: score once on the two held-out sets ----
    out += ["", f"STEP 2: final scores (models trained on {len(y_tv)} train+val rows; test sets used once)"]
    for set_name, rows, E, router in (("internal test split", te_rows, E_te, router_te),
                                      ("classmate set (friend_test.csv)", fr_rows, E_fr, router_fr)):
        texts, y = [r["question"] for r in rows], [r["label"] for r in rows]
        pred_f = list(model_f.predict(E))
        systems = {
            "ORACLE router": router,
            "A. word n-grams + LR (baseline)": list(model_a.predict(texts)),
            "E. words+chars + SVM": list(model_e.predict(texts)),
            "F. embeddings + LR": pred_f,
            f"Combination: {best}": COMBOS[best](router, pred_f),
        }
        out += ["", f"{set_name}: {len(y)} questions",
                f"  {'system':<52} {'acc':>6} {'macro F1':>9} {'rule-vs-general acc':>20}"]
        for name, p in systems.items():
            out.append(f"  {name:<52} {accuracy_score(y, p):>6.3f} {f1_score(y, p, average='macro'):>9.3f} "
                       f"{accuracy_score(binary(y), binary(p)):>20.3f}")
        if set_name.startswith("classmate"):
            out += ["", "  wrong answers on the classmate set, per system:"]
            for name in ("ORACLE router", "F. embeddings + LR", f"Combination: {best}"):
                p = systems[name]
                wrong = [(t, a, b) for t, a, b in zip(texts, y, p) if a != b]
                out.append(f"  {name}: {len(wrong)} wrong")
                out += [f'     "{t[:62]}"  true={a}  predicted={b}' for t, a, b in wrong]

    text = "\n".join(out)
    print(text)
    (RESULTS / "final_evaluation.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
