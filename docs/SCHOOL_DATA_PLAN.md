# School tests and training data, kindergarten to Class 10

20 Dec 2026. Pawan asked for test cases for every class from kindergarten to Class 10, about 50 times more school training and test data, and then a
new benchmark.

## What the tests cover today

| test | rows | what it covers |
|---|---|---|
| Phase 1 word-problem gate (dev / gate test) | 135 / 288 | one- and two-step sums in stories, about Class 1-5 level; no class label |
| reasoning | 645 | sums, money, clock, weekdays, order; about Class 2-6 level; no class label |
| tool choice, five sets | 1,351 | phone commands (timer, alarm, note ...); not a school subject |
| private tutor test, Class 6 | 80 | maths 20, science 18, social 16, English 13, Hindi 13 |
| private tutor test, Classes 9-10 | 50 | science 26, maths 24 |
| private tutor test, Class 12 | 60 | outside kindergarten to Class 10 |

So the pass marks used so far say nothing about school subjects by class. Kindergarten, Classes 1-5 and Classes 7-8 have no school test at all.

## Sizes

| | today | target (about 50x) | per class level (11 levels) |
|---|---|---|---|
| test questions, kindergarten to Class 10 | 130 | about 6,900 (576 topics x 12: 6 English, 6 Hindi) | about 630 |
| training rows | 19,428 | about 970,000 | about 88,000 |

Where 970,000 training rows can come from, counted honestly:

| source | rows | state |
|---|---|---|
| own exercises with computed answers (maths, science numericals, grammar drills), all levels | about 500,000 | generators exist for 65 topics; the other maths topics need new ones |
| open maths data already on this PC (MIT: Orca-Math English 200,035 and Hindi 200,000; GSM8K 7,473 in English and twice in Hindi) | about 400,000 after cleaning and removing anything near a test | on disk; needs a level for each row |
| questions from the 22,349 open passages (CC BY / CC BY-SA), written by the local model and judged | about 50,000 | 270 checked rows an hour measured on 18-19 Dec, so about 8 days of GPU time |
| own reading, grammar and fact questions | about 20,000 | 823 today |

Rows are not knowledge: half a million computed exercises teach methods, not science or history. The results are therefore always shown by class and
subject, never as one number.

## Order

1. **Test set first** (`schoolbench_v1`), so that nothing later can be written to fit it: computed maths questions, then own questions for the other
   subjects. Half is a development set, half a gate test that is not read. Baseline for v17 and the latest model.
2. **Training data in steps of 10x, 25x, 50x.** Train and benchmark after each step, and go on only while the school scores rise.
3. **New benchmark**, by class, subject and language.

## Rules

- Test questions are our own wording, never in a training set; their hashes go in `edtech/eval_private_keys.txt`.
- NCERT and board books are not trained on, not shown and not used in prompts. Only sources in `edtech/licences.json` marked for training.
- Every set gets a builder, a review and a registry entry, and is checked against every test set.
- One GPU: writing questions with the local model and training cannot run at the same time.

## Time

| step | estimate | basis |
|---|---|---|
| test set, all 576 topics | within a day | about 6,900 questions written by Claude, plus checking and reading them |
| training data 10x | within a day after that | mostly computed exercises and open maths data already on this PC; no GPU |
| passage questions for 50x | about 8 days of GPU time | 50,000 rows at the measured 270 checked rows an hour |
| one training pass over 970,000 rows | about 25 hours | v22 took 12,080 s for 4,000 steps of about 64 rows; school rows at half of the mix |

So 50x takes about 10 days, nearly all of it GPU time. Without the passage questions it is about 2-3 days, but science, social science and reading would
then stay thin.
