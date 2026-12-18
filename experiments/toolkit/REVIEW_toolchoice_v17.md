# REVIEW: toolchoice_v17 (new wordings for set_timer, answer, datetime; mostly Hinglish)

Builder: `experiments/toolkit/build_toolchoice_v17.py` (seed 171; templates and word lists only, filled by the
v16 builder's helpers; no model rewording). Output (git-ignored): `data/omni/toolchoice_v17_train.jsonl`
(v16 train + new rows), `data/omni/toolchoice_v17_validation.jsonl` (new held-out wordings only). Build log:
`logs/toolchoice_v17_build.log`. Reviewed 18 Dec 2026.

## Why

v16 on its own validation set (18 Dec): 87.0% (301/346), but Hinglish 71.6%. 31 of its 46 misses come from two
held-out Hinglish wordings: "practice ke liye <n> minute ka countdown" (taken as set_reminder, 17) and
"mujhe <c> ke baare me batao" (taken as unsupported, 14). v16 learnt its trained wordings, not the choice.
v17 adds many more wordings per kind so the choice has to come from the meaning.

## Counts

| | rows | set_timer | calculator | datetime | answer | unsupported | en / hi / hi-latn |
|---|---|---|---|---|---|---|---|
| train (v16 + new) | 1,879 | 888 | 191 | 192 | 432 | 176 | 467 / 603 / 809 |
| of which new | 775 | | | | | | |
| v17 validation | 221 | 144 | 5 | 0 | 64 | 8 | 48 / 64 / 109 |

v16 validation (346 rows) is unchanged and stays the benchmark v16 was picked on. The v17 validation set has
no datetime rows: every held-out datetime template was dropped by the leak checks below. Datetime is
measured on v16 validation only.

## Leak checks (all passed)

- Against v16 validation: a new template is dropped whole if its text, fillers removed, is within difflib
  ratio 0.6 of a held-out v16 template, or any of its messages is within ratio 0.8 of, or shares a 5-word
  run with, a v16 validation message. This dropped 29 of 89 new templates, including every "ke baare me"
  wording and "agle <n> ke liye timer", so v16 validation still measures unseen wordings.
- Against every eval/test set (mobile/eval, multistep and multiquery tests, `*_test.jsonl`,
  reasoning_set, golden): `build_toolkit_v13.leak_check` plus `contains_eval`, as in v16. 996 new
  messages vs 29,636 eval strings: no hit; highest edit similarity 0.784
  ("hey anulm set a countdown 5 min now" ~ "hey anulm set a countdown of a minute"), below the 0.8 limit.
- Train and validation share no message (exact, case-folded), and the new train shares none with v16
  validation.

## Read by hand (24 new train rows, 8 validation rows, seed 5)

Labels and durations are right in every row read ("timer 30 minute pe set karo abhi" -> set_timer
30 minute; "4 ghante ko minute me badlo" -> calculator; "न्यूयॉर्क में अभी कितने बजे हैं" -> unsupported;
"गुरुत्वाकर्षण का मतलब क्या है" -> answer). Found and fixed: "Can you time my reading" plus the helper's
polite lead gave "can you can you ..."; the template is now "Time my reading for {dur}". Left as is: the
helper's "please ... please" on some English commands (as in v16), and one inherited v16 row with
"a a minute".

## Limits

- Templated text: real children word things in more ways. The phone check (mobile/eval, an eval set) stays
  the final word and is never used to pick wordings.
- Durations come from the v16 filler lists (numbers, Hindi number words, minute/ghante/second).

## Use

`bash experiments/run_agent_multistep.sh v17`: the v16 recipe with this train file at weight 0.05, 2900 steps.
Pick v17 over v16 only if, on validation, tool choice improves (v16 and v17 validation sets, scored with
`score_toolchoice.py`) and reasoning validation (calc_v12, script checks) does not drop.
