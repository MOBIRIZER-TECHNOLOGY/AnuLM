# REVIEW: toolchoice_v16 (set_timer, datetime, answer, each with a contrast)

Builder: `experiments/toolkit/build_toolchoice_v16.py` (seed 161; templates and word lists only, filled by the
helpers of `mobile/agent/toolcall_data.py`; no model rewording). Output (git-ignored):
`data/omni/toolchoice_v16_train.jsonl`, `data/omni/toolchoice_v16_validation.jsonl`. Build log:
`logs/toolchoice_v16_build.log`. Reviewed 18 Dec 2026.

## Why

v14 alone on the 65-command phone check (an eval set; only its miss *patterns* were used, never its text)
took set_timer as calculator or set_reminder, and datetime and answer as `unsupported`. On this set's own
validation split (CPU, `experiments/toolkit/score_toolchoice.py`, 18 Dec):

| model | all | timer | datetime | answer | timer_calc | unsupported |
|---|---|---|---|---|---|---|
| v14 | 58.7% (203/346) | 56.7 | 39.1 | 42.5 | 100 | 85.0 |
| v11 | 59.8% (207/346) | 53.3 | 40.6 | 51.2 | 100 | 85.0 |

v14's top confusions: set_timer -> set_reminder 40, answer -> unsupported 23, datetime -> unsupported 15,
datetime -> answer 15, answer -> add_note 13. By language v14 is weakest in Hinglish (41.0%).

## Counts

| | rows | set_timer | calculator | datetime | answer | unsupported | en / hi / hi-latn |
|---|---|---|---|---|---|---|---|
| train | 1,104 | 456 | 120 | 152 | 272 | 104 | 320 / 400 / 384 |
| validation | 346 | 120 | 42 | 64 | 80 | 40 | 102 / 110 / 134 |

Kinds: timer (study, break and test countdowns), timer_calc (arithmetic about minutes and hours: calculator,
the contrast for timer), dt (time, day, date, month, year), dt_unsup (another city's time, weather), ans
(class 6-10 concepts: what is / explain / define / example / note; 30 en, 29 hi, 28 Hinglish concepts),
ans_unsup (music, food, cab, social media).

## Checks

- **Leak check**: `build_toolkit_v13.leak_check` (exact, normalised edit similarity > 0.8, shared 6-word run)
  against 29,611 strings from 46 eval/test files, plus a new rule: no message may contain a whole eval message
  of 3-12 words ("hey anulm, <eval message>?"). Any template with a hit is dropped whole: 26 of 128
  templates were dropped (mostly short date/time questions such as "आज कौन सा दिन है", which the eval sets
  already hold). Final: 0 hits; highest similarity 0.760.
- **Validation split**: one template in four per kind and language is held out, so validation measures new
  wordings. Train/validation share no message; neither shares a message with `toolcall_validation.jsonl`;
  14 training messages equal rows of `toolcall_train.jsonl` (harmless: both are training data).
- **Spans**: every set_timer duration is a span of its message (`toolcall_data.row` asserts it).
- **Licence**: `python -m anulm.data.licences check`: train 1,104 rows and validation 346 rows, 0
  problems (src `anulm_written`, `gen` `build_toolchoice_v16`).
- **Read by hand**: 40+ rows across both files. Found and fixed: polite openings stacked on questions
  ("could you can you teach me about…", "कृपया अभी कितना बजा है"): politeness is now on commands only, and
  date/time questions get question openings instead ("hey anulm,", "सुनो,", "ek baat batao,").

## Known limits

- Validation holds only template wordings of our own; it is a checkpoint-choice set, not a measure of the
  phone. The phone measure stays `mobile/eval/model_tools.jsonl` (eval only).
- Timer vs reminder with a duration ("remind me in 10 minutes to …") is left out: the gold span for
  set_reminder's time is unclear there.
- Hinglish and English date/time have fewer templates after the leak drop.

## Use

Training mode `v16` in `experiments/run_agent_multistep.sh`: v15's recipe plus
`--task toolchoice=text:data/omni/toolchoice_v16_train.jsonl:0.04:8 --held toolchoice=...validation.jsonl`.
