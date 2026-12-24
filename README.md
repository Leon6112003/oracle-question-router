# oracle-question-router

A small machine learning project: train a model that reads a player's question and decides how ORACLE, the offline help assistant in my game [Last Station](https://github.com/Leon6112003/last-station), should answer it.

ORACLE currently routes questions with hand-written logic: rule questions (breaker order, oxygen valves, comms frequency, coolant flow, reboot code) are answered by deterministic code, and everything else goes to a local LLM. This project asks whether a trained text classifier can make the same decision, and where it fails.

**Status:** baseline, character n-gram models and a sentence-embedding model are compared (best trained model: embeddings + logistic regression), and compared with ORACLE's hand-written router, which currently scores higher. A larger, independent test set is planned.

## Task

Predict one of six labels from a short question:

| Label | Manual page |
|---|---|
| `power_order` | Power: breaker order |
| `oxygen_table` | Oxygen: valve settings |
| `comms_formula` | Comms: frequency formula |
| `cooling_formula` | Cooling formula |
| `reboot_code` | Reboot code |
| `general` | Any of the other 26 manual pages |

## Data

The 130 questions were drafted with an AI assistant, then reviewed and accepted by me. A friend-written test set is planned, because AI-written questions may be easier than real player typing.

- 70 groups: each formal question has a casual rewrite ("breaker order A restore"), and 10 hard cases are included (rule-sounding questions that are `general`, and vague rule questions).
- Columns: `id`, `group`, `question`, `label`, `source`. See [data/LABELS.md](data/LABELS.md).
- **Split:** group-aware and stratified by label, seed 42 ([scripts/split_data.py](scripts/split_data.py)). All rows in a group stay in the same split, so a question and its casual twin never end up in training and testing separately (that would be data leakage).

| Split | Rows | Groups |
|---|---|---|
| train | 92 | 50 |
| validation | 18 | 10 |
| test | 20 | 10 |

## Baseline

TF-IDF word 1- and 2-grams with a logistic regression classifier (class weights balanced). Code: [scripts/baseline.py](scripts/baseline.py).

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always predict `general` (validation) | 0.50 | 0.11 |
| TF-IDF + logistic regression (validation, 18 rows) | 0.83 | 0.77 |
| TF-IDF + logistic regression, 5-fold group-aware cross-validation (110 rows) | 0.77 | 0.72 |

The validation set is tiny, so the cross-validation row is the more reliable estimate. The test set has not been evaluated yet.

Per-label F1 in cross-validation: `oxygen_table` 0.95, `general` 0.83, `power_order` 0.76, `cooling_formula` 0.73, `comms_formula` 0.67, `reboot_code` 0.40.

## Model comparison

Five variants, scored with group-aware 5-fold cross-validation on train + validation (110 rows), repeated over 5 random seeds (mean ± standard deviation). Code: [scripts/compare_models.py](scripts/compare_models.py); output: [results/model_comparison.txt](results/model_comparison.txt). The test set was not used.

| Model | CV accuracy | CV macro F1 | `reboot_code` F1 |
|---|---|---|---|
| A. word 1-2 grams + logistic regression (baseline) | 0.805 ± 0.016 | 0.761 ± 0.021 | 0.47 |
| B. character 2-5 grams + logistic regression | 0.856 ± 0.011 | 0.828 ± 0.011 | 0.59 |
| C. words + characters + logistic regression | 0.856 ± 0.007 | 0.823 ± 0.011 | 0.57 |
| D. character 2-5 grams + linear SVM | 0.858 ± 0.007 | 0.826 ± 0.010 | 0.62 |
| E. words + characters + linear SVM | 0.864 ± 0.008 | 0.831 ± 0.014 | 0.63 |
| F. sentence embeddings (MiniLM) + logistic regression | 0.889 ± 0.004 | 0.879 ± 0.005 | 0.72 |
| G. embeddings + character 2-5 grams + logistic regression | 0.871 ± 0.011 | 0.854 ± 0.011 | 0.64 |

Character n-grams improve macro F1 by about 6 to 7 points over the word-only baseline, and `reboot_code` improves most. Models B to E are within about one standard deviation of each other, so I cannot say which of them is best on this much data. The single-run numbers in the Baseline section above differ slightly from model A here because this table averages 5 seeds.

Models F and G use a pretrained sentence-embedding model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), about 90 MB, not fine-tuned) that turns each question into a 384-number vector; a logistic regression is trained on top of it (code: [scripts/embeddings.py](scripts/embeddings.py), output: [results/embeddings_comparison.txt](results/embeddings_comparison.txt)). Model F is the best so far: macro F1 0.879 against 0.831 for the best character n-gram model, and `reboot_code` F1 rises to 0.72. The gap is several standard deviations, larger than the differences among models B to E. Adding character n-grams to the embeddings (G) did not help. The classifier setting `C=10` was my first guess and was not tuned. All results come from 110 AI-drafted questions, so treat them as a first estimate, not a final accuracy.

### Error analysis

- `reboot_code` is often predicted as `general`. The manual's separate "Reboot terminal" page is `general`, so the two topics share vocabulary.
- "comms formula" and "cooling formula" are sometimes swapped: in very short questions the word "formula" outweighs "comms" or "cooling".
- Short casual questions fail more often than formal ones.

## Comparison with ORACLE's hand-written router

I ran ORACLE's real routing code from [Last Station](https://github.com/Leon6112003/last-station) on the same questions ([scripts/oracle_router_eval.gd](scripts/oracle_router_eval.gd), run headless with Godot 4.7). It ranks the manual pages by keyword score and takes the rule route if a rule page is in the top 2. ORACLE needs no training, so it is scored on the same 110 train + validation rows the models were cross-validated on; the 20 test rows are untouched. Code: [scripts/compare_with_oracle.py](scripts/compare_with_oracle.py); output: [results/oracle_comparison.txt](results/oracle_comparison.txt).

| | ORACLE router | Best trained model (F) |
|---|---|---|
| 6-label accuracy | 0.945 | 0.889 |
| 6-label macro F1 | 0.943 | 0.879 |
| Rule-vs-general accuracy (ORACLE's actual decision) | 0.955 | 0.893 |
| `reboot_code` F1 | 0.88 | 0.71 |

**The hand-written router is better than the trained model on this data.** It made 6 mistakes in 110 questions. Five are `general` questions that share a word with a rule page: "graphics settings change" and "how do I change the graphics settings" retrieved the oxygen page (its title is "Valve Settings"), "what is the reboot terminal" (and its casual twin) retrieved the reboot code page (also a label-boundary case), and "what does protocol B change" retrieved the comms page. The sixth is a rule question, "what freq do i enter": the router's keyword matching does not know that "freq" means "frequency", an abbreviation case where a trained model can help. The trained model is better than the router only on `oxygen_table` (0.97 against 0.92).

Why I would not read this as "trained models are worse":
- The router's keywords and rules were written for this exact manual by the Last Station team, so it knows the vocabulary exactly. The questions were drafted from the same manual text, so they share that vocabulary. Real players may type things neither the router nor the model has seen.
- The trained model saw only about 90 training questions per fold.
- The two systems make different mistakes, so combining them (for example, trained model as a fallback when the keyword router finds nothing) is worth testing once I have more and independent data.

## Second question set from a classmate

A classmate wrote 35 more questions from a fill-in sheet: [data/friend_test.csv](data/friend_test.csv), 5 per puzzle topic and 10 general. They told me they wrote them themselves without an AI tool; I have no way to check that independently. The questions are much longer than my casual drafts (12.5 words on average against 3.6), always lowercase and with no abbreviations or typos, so they are a different style from my drafts, which is useful for testing.

ORACLE's router scores **0.886 accuracy and 0.889 macro F1** on these 35 questions (4 mistakes; [results/oracle_friend_set.txt](results/oracle_friend_set.txt)), lower than the 0.945 it scored on my AI-drafted questions. That supports the concern above that AI-drafted questions flatter a keyword router. Its mistakes are all phrasing it has no keywords for ("target numbers for the oxygen controls", "where do i start with the cooling calculation"), the kind of case a trained model could help with.

The trained models have **not** been evaluated on this set yet. I will evaluate them once, when the training data is final, so the set is not used to tune anything.

## Limitations

- Small dataset (130 questions); validation and test sets have only 1 to 2 questions per rule label, so one mistake moves the scores a lot.
- The data is AI-drafted, so results may be optimistic compared with real players.
- The comparison with ORACLE's router uses the same AI-drafted questions, which were written from the same manual the router's keywords come from, so it probably favours the router. An independent test set is needed.

## Next steps

1. ~~Character n-grams (typos and abbreviations such as "o2", "freq").~~ Done, see Model comparison.
2. ~~Sentence embeddings~~ Done (model F). Next: fine-tune a small transformer, if more data makes that worthwhile.
3. About 100 more questions, plus about 30 written by a classmate as an independent test set.
4. ~~Compare against ORACLE's hand-written router.~~ Done: the router wins on this data. Next: test a combination of the router and the trained model.
5. Evaluate on the test set once, at the end.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/split_data.py
.venv/bin/python scripts/baseline.py
.venv/bin/python scripts/compare_models.py
.venv/bin/python scripts/embeddings.py   # downloads the embedding model (about 90 MB) on first run

# ORACLE comparison (needs Godot 4 and a checkout of the Last Station project, imported once):
godot --headless --path <last-station> -s scripts/oracle_router_eval.gd -- data/questions.csv results/oracle_router_predictions.csv
.venv/bin/python scripts/compare_with_oracle.py
```

Requires Python 3, scikit-learn 1.10.0, and (for `embeddings.py`) sentence-transformers 6.3.0 with PyTorch 2.16.0.
