# Review: calculator-step data v15 (`data/reasoning/calc_v15/`)

Built 17 Dec 2026 by `experiments/reasoning/build_calc_train.py --version v15 --seed 1217 --per 400`.
13,203 rows: 12,675 train, 528 validation (not used for selection; `calc_v12/val_all.jsonl` is).

## Why

v14 with the calculator checks (commits 9744c3f, bfbc72e) on validation (`calc_v12/val_eval.jsonl`, 17 Dec):
order 79%, clock 76%, weekday 84%, total 86%, money 90%. What was still wrong was the model's own work:

- order chains put together wrong: a person left out or written twice (21 of 112), nearly all when the
  facts come out of order or there are four people;
- Hinglish day names written as other words ("Shan invoice", "Rav@gmail") - not fixable by the checks when
  the step has no operator;
- digits copied wrong in money and total sums (the first-step check fixes most, not all).

## What changed against v12

- `order_v15`: chains of 3-5 people (v12: 3-4), facts out of order 80% of the time (v12: 50%).
- More rows of order (x3.0), money (x2.5), weekday (x2.5), total and clock (x1.5).
- No question of `calc_v12` (train or validation) is repeated.
- Rows carry `src: anulm_written` (a manifest id) and `gen: build_calc_train`. v12's rows said
  `src: build_calc_train`, which the licence check refuses; the content was always our own.

The generators' space is nearly used up by v12 for weekday (100 new rows, all English), clock (389) and share
(714); the other kinds got their full count.

## Checks (all run 17 Dec)

| Check | Result |
|---|---|
| Rows | 13,203; en 4,458 / hi 4,377 / hl 4,368 |
| Duplicate questions | 0 |
| Steps whose result is not the calculator's (`check_steps`) | 0 |
| The test grader accepts every answer | yes (the builder drops any it rejects) |
| Licence check (`python -m anulm.data.licences check`) | train 0 problems, validation 0 problems |
| Test set `reasoning_set.jsonl` (144): exact / shared 8-word runs | 0 / 0 |
| Other eval sets (multistep test and reworded, multiquery, `mobile/eval`, `eval_private`; 15,586 questions) | 0 / 0 |
| Validation `calc_v12/val_all.jsonl` (645): exact / shared 8-word runs | 0 / 4,171 rows |

The validation overlap is template text: both come from the same generator, as v12's train and validation did
("खर्च किए। अब उसके पास कितने रुपये हैं?"). No question, and no set of numbers and names, is shared. Validation
therefore measures new numbers and people in known wordings; the test set, written apart, measures new wordings.

## Rows read by hand (14, seed 7)

All 14 right: every step's result, the end of each order chain, the answer word and the language.
One wording flaw, kept from v12's templates: Hinglish order questions about girls ask "Sabse chhota" (the
masculine), while the answer says "chhoti". It does not change the answer.
