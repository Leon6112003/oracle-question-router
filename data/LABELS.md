# Labels for the question router

One label per question. Six labels in total.

| Label | Meaning (ORACLE manual page) | Target count |
|---|---|---|
| `power_order` | Power: breaker order | 6 today, 30 later |
| `oxygen_table` | Oxygen: valve settings | 6 today, 30 later |
| `comms_formula` | Comms: frequency formula | 6 today, 30 later |
| `cooling_formula` | Cooling formula | 6 today, 30 later |
| `reboot_code` | Reboot code | 6 today, 30 later |
| `general` | Any other manual page (controls, hints, scoring, hazards, settings, difficulty, privacy...) | 30 today, 100 later |

## Rules for writing questions

- Write them the way a player would type them, in your own words.
- Do not copy the game's templates or the manual text.
- Mix styles: short ("breaker order?"), long, polite, with typos.
- No two questions that are nearly identical.
- `source` is `self` for questions you write. Questions a friend writes get `friend`.
  Those become the test set later, so keep them separate.
- If a question could belong to two labels, rewrite it so it clearly belongs to one.

## Columns in questions.csv

| Column | Meaning |
|---|---|
| `id` | Row number |
| `group` | The id of the original question. A formal question and its casual rewrite share one group. |
| `question` | The text a player might type |
| `label` | One of the six labels above |
| `source` | `ai_draft` (formal AI draft), `ai_draft_casual` (casual AI rewrite), `ai_draft_hard` (AI-drafted hard case), `self` (written or rewritten by me), `friend` (written by a classmate; the classmate says without AI) |

## Splitting the data (important)

Rows with the same `group` must always go into the same split (train or test).
If a question is in training and its casual twin is in testing, the model has effectively seen the answer.
That is data leakage. Use a group-aware split, like the group-aware cross-validation in the Titanic project.

Players type casually (lowercase, no punctuation, abbreviations, typos), so the test set should be casual too.
