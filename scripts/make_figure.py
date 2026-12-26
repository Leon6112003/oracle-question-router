"""Draw results/cv_accuracy.png from the saved result files (no numbers are typed in by hand).

Reads the cross-validation accuracy of models A-G from results/model_comparison.txt and
results/embeddings_comparison.txt, and the ORACLE router's accuracy on the same 132 rows
from results/oracle_comparison.txt. Needs matplotlib (only for this script).

    .venv/bin/python scripts/make_figure.py
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

MODEL_ROW = re.compile(r"^([A-G])\. (.+?)\s+(?:[\d.]+\s+[\d.]+\s+\|\s+)?([\d.]+)\+/-([\d.]+)\s")


def read_cv_rows() -> dict[str, tuple[str, float, float]]:
    rows = {}
    for name in ("model_comparison.txt", "embeddings_comparison.txt"):
        for line in (RES / name).read_text().splitlines():
            m = MODEL_ROW.match(line)
            if m:
                rows[m.group(1)] = (m.group(2).strip(), float(m.group(3)), float(m.group(4)))
    return rows


def read_router_accuracy() -> float:
    for line in (RES / "oracle_comparison.txt").read_text().splitlines():
        if line.startswith("6-label accuracy"):
            return float(line.split()[2])
    raise ValueError("router accuracy line not found")


SHORT = {
    "A": "A. word n-grams + LR (baseline)",
    "B": "B. character n-grams + LR",
    "C": "C. words + characters + LR",
    "D": "D. character n-grams + SVM",
    "E": "E. words + characters + SVM",
    "F": "F. sentence embeddings + LR",
    "G": "G. embeddings + characters + LR",
}

rows = read_cv_rows()
assert sorted(rows) == list("ABCDEFG"), f"missing models: {sorted(rows)}"
router = read_router_accuracy()

labels = [SHORT[k] for k in "ABCDEFG"] + ["ORACLE hand-written router"]
acc = [rows[k][1] for k in "ABCDEFG"] + [router]
std = [rows[k][2] for k in "ABCDEFG"] + [0.0]
ys = list(range(len(labels)))[::-1]

fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=150)
for y, a, s, lab in zip(ys, acc, std, labels):
    is_router = lab.startswith("ORACLE")
    best = lab.startswith(("F.", "G."))
    color = "#7a7a7a" if is_router else ("#1a6fb4" if best else "#8fb6d9")
    ax.errorbar(a, y, xerr=s if s else None, fmt="D" if is_router else "o", color=color,
                ecolor=color, elinewidth=2, capsize=3, markersize=8)
    ax.text(a + (s or 0) + 0.004, y, f"{a:.3f}", va="center", fontsize=9, color="#333333")

ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlim(0.82, 0.93)
ax.set_xlabel("Accuracy on 6 labels (mean over 5 seeds of 5-fold group-aware CV; bars = 1 SD)", fontsize=8.5)
fig.suptitle("Embedding models edge out the hand-written router, within noise", fontsize=11,
             x=0.02, ha="left")
ax.grid(axis="x", color="#e5e5e5")
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.text(0.02, 0.01, "132 questions (train + validation). The router has no training, so no error bar. "
         "Held-out test sets not used.", fontsize=7.5, color="#555555")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
out = RES / "cv_accuracy.png"
fig.savefig(out)
print("saved", out)
