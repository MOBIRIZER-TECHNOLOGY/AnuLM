# Review: own English questions v1 (`data/edtech/english_own_v1/`)

Written by Claude for this app on 19 Dec 2026, without any outside text (`english_own_v1.txt`, built by `build_english_own_v1.py`).
181 rows: 171 train, 10 validation.

**Why.** After its hand read `language_v1` had 158 rows, and about half of the 100 English topics of Classes 1-10 had none, all the
formal writing topics among them. This set has 53 topics; together every topic of Classes 1-10 has at least one row.

| Class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| rows | 21 | 28 | 15 | 19 | 4 | 16 | 11 | 18 | 23 | 26 |

Kinds: grammar 78, reading 44, words 40, writing 19.

**Checks.** Every answer that names a word limit keeps to it (the builder stops otherwise). Passages are inside the question. Licence check
passed. No question or 8-word run shared with 50 eval and test files. Validation never asks about a passage seen in training.

**Limits.** The writer also did the review; an English teacher has not read it. Most topics have 3-5 rows, writing topics 1 or 2. Open questions
("Write one sentence with the word tree") have one sample answer. "The thirsty crow" and "The ant and the dove" retell old fables. Not trained on yet.
