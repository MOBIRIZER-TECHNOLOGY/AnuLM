# REVIEW: toolchoice_v18 (countdown wordings; alarm and reminder contrasts)

Builder: `experiments/toolkit/build_toolchoice_v18.py` (seed 181; templates and word lists only, filled by the
v16 builder's helpers; no model rewording). Output (git-ignored): `data/omni/toolchoice_v18_train.jsonl`
(v17 train + new rows), `data/omni/toolchoice_v18_validation.jsonl` (new held-out wordings only). Reviewed
18 Dec 2026.

## Why

v17 on its own validation set: 66.5% (147/221). All 74 misses are timers: a countdown taken as set_reminder (27),
set_alarm (26) or answer (17). Examples: "set a countdown 10 minutes" -> set_reminder, "25 मिनट बाद घंटी बजा देना"
-> set_alarm, "ulti ginti 2 ghante ki laga do" -> answer. The rule v18 teaches: a span of time from now is a timer,
a clock time is an alarm, a thing to do is a reminder. New frames for the countdown words (countdown, उल्टी गिनती,
ulti ginti, घंटी / ghanti / bell / beep, "when <n> have passed", "once <n> is over"), plus contrast rows with the
same words and a clock time (set_alarm) or a task (set_reminder).

## Counts

| | rows | timer | alarm contrast | reminder contrast | en / hi / hi-latn |
|---|---|---|---|---|---|
| new train | 538 | 384 | 84 | 70 | 114 / 186 / 238 |
| v18 validation | 192 | 192 | 0 | 0 | 48 / 72 / 72 |
| train total (v17 + new) | 2,417 | | | | |

The contrast kinds have 2-3 templates per language, so none is held out; validation is timers only.

## Leak checks (all passed)

- Against v16 AND v17 validation (567 messages, 38 held-out templates): a template is dropped whole if, fillers
  removed, it is within difflib 0.6 of a held-out template, or any message is within 0.8 of, or shares a 5-word
  run with, a validation message. 12 of 47 templates dropped, e.g. "I need a countdown of {dur}" (near "Set a
  countdown: {dur}"), "{dur} के बाद बीप बजाना" (near "{dur} बाद घंटी बजा देना"), every "ulti ginti ..." frame,
  "{time} baje ki ghanti laga do". So v16 and v17 validation still measure unseen wordings.
- Against every eval/test set (build_toolkit_v13.leak_check + contains_eval): 730 new messages vs 29,636 eval/test
  strings, no hit; highest edit similarity 0.667.

## Read by hand (22 new train rows, 6 validation rows, seed 5)

Every label and span is right: "can you beep when 15 minutes have passed" -> set_timer 15 minutes; "Ring the bell
at 8:05 p.m." -> set_alarm 8:05 p.m.; "रात 10:30 बजे पर बताना कि फॉर्म जमा करना है" -> set_reminder (text फॉर्म जमा
करना, time रात 10:30 बजे); "theek 2 baje pe jagane wala alarm" -> set_alarm 2 baje. Left as is: "बजे पर" reads a
little stiff, and the helper's "please ... please" on some commands (as in v16 and v17).

## Limits

Templated text. The phone check (mobile/eval, an eval set) stays the final word and is never used to pick
wordings. Answer -> unsupported ("mujhe <c> ke baare me batao", 13 of v17's misses on v16 validation) is not
addressed: every "ke baare me" frame is near that held-out template.

## Use

`bash experiments/run_agent_multistep.sh v18`: v17's recipe, this train file at weight 0.06, 3000 steps. Pick v18
over v17 only if tool choice improves on the validation sets (v16, v17, v18) and reasoning validation (calc_v12)
does not drop.
