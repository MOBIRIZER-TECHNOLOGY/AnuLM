# Review: DPO pairs v1 (data/edtech/dpo_v1, built 17 Dec 2026, reviewed 17 Dec 2026)

Builder: `experiments/dpo/build_pairs.py`. v11 answers TRAINING questions (`data/reasoning/calc_v12/train.jsonl`,
`data/edtech/tutor_v14/train.jsonl`). Where its reply is wrong, the pair is (chosen = the training answer,
rejected = v11's reply).

| set | asked | pairs | why rejected |
|---|---|---|---|
| reasoning | 4,000 | 946 | wrong number 453, wrong word/day/name 468, loop 25 |
| tutor | 2,400 | 1,627 | off-topic or wrong 975, loop 649, empty 3 (770 "unclear" replies were dropped, not paired) |

Checks run:
- Eval overlap against `reasoning_set.jsonl`, `multistep_test.jsonl`, `multistep_reworded_fresh_s41.jsonl` and
  `data/edtech/eval_private/` (1,810 questions): 0 exact matches, 0 shared 8-word runs.
- Licences: `python -m anulm.data.licences check` reports 0 problems on both files. The reasoning rows said
  `src: build_calc_train`, which is not a manifest id. These rows are our own code-made rows, so the builder now
  writes `src: anulm_written` and keeps the builder's name in `gen`. The existing files were relabelled the same way.
- Duplicates: 0 repeated questions, 0 pairs where chosen equals rejected. Language: en 1,290 / hi 1,283.
- Read 14 random pairs by hand. Every "chosen" checked was right: day arithmetic (Sunday+5 = Friday,
  Saturday-11 = Tuesday), 252 = 2·2·3·3·7, orderings, sums. Every "rejected" was really wrong: wrong operand,
  right working with a wrong final number, garbled or looping text.
- Watch: several rejected reasoning replies have the right `<<…=…>>` step but a wrong final number. DPO then
  pushes on the final number only. That is wanted: the phone's calculator writes the step result, and the model
  must copy it.
