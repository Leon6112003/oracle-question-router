# oracle-question-router

A small machine learning project: train a model that reads a player's question and decides how ORACLE, the offline help assistant in my game [Last Station](https://github.com/Leon6112003/last-station), should answer it.

ORACLE currently routes questions with hand-written logic: rule questions (breaker order, oxygen valves, comms frequency, coolant flow, reboot code) are answered by deterministic code, and everything else goes to a local LLM. This project asks whether a trained text classifier can make the same decision, and where it fails.

**Status:** done as a first version. I compared word and character n-gram models and a sentence-embedding model, compared them with ORACLE's hand-written router, and ran a final evaluation once on two held-out question sets. See [Final results](#final-results).

## Result in brief

- A sentence-embedding model (MiniLM + logistic regression) scored **0.903 accuracy** in cross-validation on 132 questions; ORACLE's hand-written keyword router scored **0.894** on the same rows. That gap is inside the run-to-run variation.
- Scored once on two held-out sets, the embedding model got **28 of 28** (my split) and **34 of 35** (a classmate's questions); the router got **27 of 28** and **31 of 35**.
- Those sets are tiny, so I do not claim the model is reliably better, only that it is at least as good on this task and copes better with phrasings the router has no keywords for. 130 of the 160 questions were AI-drafted and reviewed by me; see [Limitations](#limitations).

![Cross-validation accuracy of each model and the ORACLE router](results/cv_accuracy.png)

*Dot = mean over 5 seeds of 5-fold group-aware cross-validation, bar = 1 standard deviation. Drawn by [scripts/make_figure.py](scripts/make_figure.py) from the files in `results/`.*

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

130 of the 160 questions were drafted with an AI assistant, then reviewed and accepted by me. The other 30 I wrote myself. A classmate wrote a further 35 questions that I kept as a separate held-out set.

| Part | Questions | Source column |
|---|---|---|
| Formal drafts | 60 | `ai_draft` |
| Casual rewrites of those drafts ("breaker order A restore") | 60 | `ai_draft_casual` |
| Hard cases (rule-sounding questions that are `general`, and vague rule questions) | 10 | `ai_draft_hard` |
| Written by me | 30 | `self` |
| Classmate set ([data/friend_test.csv](data/friend_test.csv)), held out | 35 | `friend` |

- Columns: `id`, `group`, `question`, `label`, `source`. See [data/LABELS.md](data/LABELS.md).
- **Split:** group-aware and stratified by label, seed 42 ([scripts/split_data.py](scripts/split_data.py)). All rows in a group stay in the same split, so a question and its casual twin never end up in training and testing separately (that would be data leakage).

| Split | Rows | Groups |
|---|---|---|
| train | 107 | 66 |
| validation | 25 | 17 |
| test | 28 | 17 |
| classmate set (held out, separate file) | 35 | 35 |

The classmate told me they wrote their questions without an AI tool; I cannot check that independently. Their questions are longer than my casual drafts (12.5 words on average against 3.6), always lowercase and with no abbreviations or typos.

## Models and cross-validation

All numbers in this section use group-aware 5-fold cross-validation on train + validation (132 rows), repeated over 5 random seeds (mean ± standard deviation). The test sets were not used. Code: [scripts/baseline.py](scripts/baseline.py), [scripts/compare_models.py](scripts/compare_models.py), [scripts/embeddings.py](scripts/embeddings.py).

| Model | CV accuracy | CV macro F1 | `reboot_code` F1 |
|---|---|---|---|
| A. word 1-2 grams + logistic regression (baseline) | 0.853 ± 0.008 | 0.828 ± 0.010 | 0.62 |
| B. character 2-5 grams + logistic regression | 0.873 ± 0.006 | 0.862 ± 0.007 | 0.61 |
| C. words + characters + logistic regression | 0.876 ± 0.015 | 0.863 ± 0.015 | 0.62 |
| D. character 2-5 grams + linear SVM | 0.886 ± 0.012 | 0.879 ± 0.013 | 0.65 |
| E. words + characters + linear SVM | 0.885 ± 0.011 | 0.874 ± 0.011 | 0.68 |
| F. sentence embeddings (MiniLM) + logistic regression | 0.903 ± 0.007 | 0.896 ± 0.009 | 0.72 |
| G. embeddings + character 2-5 grams + logistic regression | 0.903 ± 0.003 | 0.898 ± 0.004 | 0.71 |

For reference, always predicting `general` scores 0.48 accuracy and 0.11 macro F1 on validation (output: [results/baseline.txt](results/baseline.txt), [results/model_comparison.txt](results/model_comparison.txt), [results/embeddings_comparison.txt](results/embeddings_comparison.txt)).

Models F and G use a pretrained sentence-embedding model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), about 90 MB, not fine-tuned) that turns each question into a 384-number vector; a logistic regression is trained on top. Character n-grams help with typos and abbreviations. Embeddings helped most, and adding character n-grams on top of them (G) made no real difference. The classifier setting `C=10` was my first guess and was not tuned.

### Error analysis

- `reboot_code` is the weakest label. It is often predicted as `general`, because the manual's separate "Reboot terminal" page is `general` and shares vocabulary with it.
- "comms formula" and "cooling formula" are sometimes swapped: in very short questions the word "formula" outweighs "comms" or "cooling".
- Short casual questions fail more often than formal ones.

## Comparison with ORACLE's hand-written router

I ran ORACLE's real routing code from Last Station on the same questions ([scripts/oracle_router_eval.gd](scripts/oracle_router_eval.gd), run headless with Godot 4.7). It ranks the manual pages by keyword score and takes the rule route if a rule page is in the top 2. ORACLE needs no training, so on the cross-validation rows it is scored on the same 132 train + validation questions. Code: [scripts/compare_with_oracle.py](scripts/compare_with_oracle.py); output: [results/oracle_comparison.txt](results/oracle_comparison.txt).

| | ORACLE router | Best trained model (F) |
|---|---|---|
| 6-label accuracy | 0.894 | 0.903 |
| 6-label macro F1 | 0.890 | 0.896 |
| Rule-vs-general accuracy (ORACLE's actual decision) | 0.909 | 0.911 |
| `reboot_code` F1 | 0.85 | 0.72 |
| `oxygen_table` F1 | 0.85 | 0.96 |

On these 132 questions the two are about equal; the differences are within the run-to-run variation. The router is better on `reboot_code` and `cooling_formula`; the trained model is better on `oxygen_table`, `power_order` and `comms_formula`. They make different mistakes. The router's 14 mistakes include `general` questions that share a word with a rule page ("graphics settings change" retrieved the oxygen page, whose title is "Valve Settings"; "reboot terminal" retrieved the reboot code page), and rule questions it has no keyword for ("what freq do i enter": it does not know that "freq" means "frequency"; "what numbers go on each valve").

The router's keywords were written for this exact manual by the Last Station team, and my AI-drafted questions were written from the same manual text, so the AI-drafted rows probably favour the router.

## Final results

The training data was frozen first. I then chose how to combine the router with the trained model using cross-validation on train + validation only, trained the final models on train + validation (132 rows), and scored each system **once** on the two held-out sets. Code: [scripts/final_evaluation.py](scripts/final_evaluation.py); output: [results/final_evaluation.txt](results/final_evaluation.txt).

Combination chosen by cross-validation: use the model's label, and fall back to the router's rule label when the model says `general` but the router found a rule page ("model first, router backs up"). In cross-validation it scored macro F1 0.921, against 0.896 for the model alone and 0.890 for the router alone.

| System | Internal test split (28 questions): accuracy / macro F1 | Classmate set (35 questions): accuracy / macro F1 |
|---|---|---|
| ORACLE router | 0.964 / 0.968 | 0.886 / 0.889 |
| A. word n-grams + LR (baseline) | 0.821 / 0.748 | 0.914 / 0.914 |
| E. words + characters + SVM | 0.821 / 0.748 | 0.914 / 0.923 |
| F. embeddings + LR | 1.000 / 1.000 | 0.971 / 0.974 |
| Combination (model first, router backs up) | 0.964 / 0.968 | 0.971 / 0.974 |

How I read this:
- On the classmate set the embedding model got 34 of 35 right; the router got 31 of 35. Its four mistakes are all phrasings it has no keywords for ("can you tell me the target numbers for the oxygen controls?", "where do i start with the cooling calculation?"). The one question the model missed ("i saw the pattern but it disappears, how am i meant to input it?") the router missed too.
- On the internal split (28 questions) the model got all of them and the router got 27 of 28.
- These sets are tiny: three questions separate the model from the router on the classmate set, so I cannot claim the model is reliably better. What the results do support is that a trained embedding model is at least as good as the hand-written keyword router on this task, and copes better with phrasing the router has no keywords for.
- The chosen combination matched the model on both test sets, so it added nothing here, even though it looked best in cross-validation.

## Limitations

- Small data: 160 questions plus 35 from one classmate. The held-out sets have 28 and 35 questions, so one mistake moves the scores by 3 to 4 points.
- 130 of the 160 questions are AI-drafted, and the 30 I wrote are in the same style as one another. The classmate's questions come from one person, and I could not verify that no AI tool was used.
- The comparison with ORACLE's router is on questions written from the same manual the router's keywords come from, which probably favours the router.
- Model settings (such as `C=10`) were not tuned, and the sentence-embedding model was not fine-tuned.
- The model is not part of the game: it needs PyTorch and a downloaded model, while Last Station runs offline in Godot.

## Next steps

1. Collect questions from more people (ideally real players of Last Station), so the held-out set is bigger and more varied.
2. Fine-tune a small transformer if the data grows enough to justify it.
3. Try the trained model as a fallback inside the game, for example through an exported model, and measure the latency.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/split_data.py
.venv/bin/python scripts/baseline.py
.venv/bin/python scripts/compare_models.py
.venv/bin/python scripts/embeddings.py   # downloads the embedding model (about 90 MB) on first run

# ORACLE's router (needs Godot 4 and a checkout of the Last Station project, imported once):
godot --headless --path <last-station> -s scripts/oracle_router_eval.gd -- data/questions.csv results/oracle_router_predictions.csv
godot --headless --path <last-station> -s scripts/oracle_router_eval.gd -- data/friend_test.csv results/oracle_router_friend_predictions.csv
.venv/bin/python scripts/compare_with_oracle.py
.venv/bin/python scripts/make_figure.py        # redraws results/cv_accuracy.png (needs matplotlib)

# Final evaluation: run once, after the training data is frozen
.venv/bin/python scripts/final_evaluation.py
```

Requires Python 3, scikit-learn 1.10.0, and (for the embedding scripts) sentence-transformers 6.3.0 with PyTorch 2.16.0, and matplotlib (only for `scripts/make_figure.py`).
