# Review: tool choice v22 (`data/omni/toolchoice_v22_{train,validation}.jsonl`)

Built 20 Dec 2026 by `build_toolchoice_v22.py` (seed 221): v21's 4,346 rows + 834 new = 5,180 training rows, 289 validation rows. Own writing, no model.

**Why.** Model v22 lost 56 rows of the v17 set against v21, all timers: "set a countdown 3 minutes" went to a reminder or an alarm. More weight on the same
rows (v23) brought back less than half. Plain countdowns are rare in training: 48 English and 48 Hindi rows against 96 Hinglish.

**What is new.** The same verbs (start, put on, run, fix ... / चलाओ, लगाओ ...) with a span of time (timer), a clock time (alarm), and a clock time and a task
(reminder): 526 timer, 164 alarm and 144 reminder rows. Only the time words and the task tell the tools apart.

**Checks.** One sentence of every template read. No message twice, none with two answers, none shared with its own validation; every argument stands in its
message. 1,123 messages against 29,636 eval and test strings: 24 too close, removed; highest similarity kept 0.786. Against the v16, v17, v18, v20 and v21
validation sets: 7 templates near a held-out one and 10 with too many close messages dropped whole. Builds the same file twice. Licences: 0 problems.

**Limits.** Written after reading v22's and v23's misses on the v17 set, so that set is no longer a blind measure of countdowns; its own sentences stay out.
Timers are now 43% of the rows. Some sentences sound stiff because verbs are joined by machine ("Fix a kitchen timer, half an hour please").
