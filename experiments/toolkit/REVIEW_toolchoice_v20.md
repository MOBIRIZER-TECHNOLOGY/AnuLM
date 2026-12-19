# Review: tool choice v20 (`data/omni/toolchoice_v20_train.jsonl`, `toolchoice_v20_validation.jsonl`)

Built 19 Dec 2026 by `build_toolchoice_v20.py` (seed 201). Train = v18's 2,417 rows + the new ones. Counts: see the end.

**Why.** v19 gets 93.6% on v16's validation set, 81.4% on v17's and 76.6% on v18's. All 86 misses on the last two are timers: 40 taken as
set_alarm, 23 with the right tool but a wrong argument, 11 as answer, 8 as set_reminder, 4 others. "1 घंटे बाद घंटी बजा देना" is an
alarm to it.

**What is new.** The same actions (ring, buzz, signal, whistle ...) are joined to a span of time (set_timer), a clock time (set_alarm)
and a clock time with a task (set_reminder). Earlier sets had whole sentences and 2-3 contrast templates a language.

**Leak checks.** As for v18, now against the v16, v17 and v18 validation sets: a template is dropped whole if it is within 0.6 of a
held-out one, or a message is within 0.8 of, or shares a 5-word run with, a validation message. Then against 29,636 eval and test
strings. About a quarter of the 348 templates were dropped, mostly Hindi "बाद घंटी" ones, so those sets still measure unseen wordings.

**Read by hand:** about 80 new rows of all kinds and languages; labels and arguments right. Fixed: "बच्चों को लेना के लिए".
**Left as is:** "7 बजे पर" and "दवा लेना है" are stiff; a task and a span of time together ("remind me in 20 minutes to ...") is not covered.

**Validation v20** is new joins of known parts, so it is easier than the v17 and v18 sets.

## Counts

| | rows | timer | alarm | reminder |
|---|---|---|---|---|
| new train (en 188, hi 256, Hinglish 332) | 776 | 404 | 200 | 172 |
| validation v20 | 240 | 124 | 72 | 44 |
| train total | 3,193 | | | |
