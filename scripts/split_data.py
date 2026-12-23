"""Split data/questions.csv into train / validation / test.

Rules:
- Group-aware: all rows with the same `group` go to the same split
  (a formal question and its casual twin must never be separated).
- Stratified by label: each label is split on its own, so every split sees every label.
- Reproducible: fixed random seed.

Run from the project folder:  python3 scripts/split_data.py
Uses only the Python standard library.
"""
import csv
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

DATA = Path(__file__).resolve().parent.parent / "data"
FIELDS = ["id", "group", "question", "label", "source"]


def main() -> None:
    rows = list(csv.DictReader(open(DATA / "questions.csv", newline="")))

    # Collect groups and check that each group has exactly one label.
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    group_label = {}
    for g, members in groups.items():
        labels = {m["label"] for m in members}
        assert len(labels) == 1, f"group {g} has mixed labels: {labels}"
        group_label[g] = labels.pop()

    # Split the groups of each label separately (stratified).
    by_label = defaultdict(list)
    for g, lab in group_label.items():
        by_label[lab].append(g)

    rng = random.Random(SEED)
    split_of = {}
    for lab in sorted(by_label):
        gs = sorted(by_label[lab], key=int)
        rng.shuffle(gs)
        n = len(gs)
        n_val = max(1, round(VAL_FRACTION * n))
        n_test = max(1, round(TEST_FRACTION * n))
        for g in gs[:n_test]:
            split_of[g] = "test"
        for g in gs[n_test:n_test + n_val]:
            split_of[g] = "val"
        for g in gs[n_test + n_val:]:
            split_of[g] = "train"

    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out[split_of[r["group"]]].append(r)

    for name, part in out.items():
        with open(DATA / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, quoting=csv.QUOTE_NONNUMERIC)
            w.writeheader()
            w.writerows(part)

    # Safety checks: no group in two splits, every row used once.
    seen = defaultdict(set)
    for name, part in out.items():
        for r in part:
            seen[r["group"]].add(name)
    assert all(len(s) == 1 for s in seen.values()), "a group leaked across splits"
    assert sum(len(p) for p in out.values()) == len(rows)

    print(f"seed={SEED}  rows={len(rows)}  groups={len(groups)}")
    print(f"{'split':<6} {'rows':>5} {'groups':>7}   rows per label")
    for name in ("train", "val", "test"):
        part = out[name]
        counts = defaultdict(int)
        for r in part:
            counts[r["label"]] += 1
        per_label = ", ".join(f"{k}={counts[k]}" for k in sorted(counts))
        print(f"{name:<6} {len(part):>5} {len({r['group'] for r in part}):>7}   {per_label}")
    print("OK: no group appears in more than one split.")


if __name__ == "__main__":
    main()
