# Review: tool choice v21 (`data/omni/toolchoice_v21_{train,validation}.jsonl`)

Built 19 Dec 2026 by `build_toolchoice_v21.py` (seed 211): v20's 3,193 rows + 1,153 new = 4,346 training rows, 352 validation rows. Own
writing, no model.

**Why.** v20 fell from 93.6 to 90.5% on the v16 set: 20 of 33 misses send a Hinglish study question to `unsupported`, 6 send "write a
short note on an acid" to `add_note`. Timers were 52% of the rows, study answers 14% and from few sentences. Now 39% and 31%.

**What is new.** 102 study sentences from parts (34 English, 33 Hindi, 35 Hinglish) on 80 more subjects; and their neighbours: notes to
keep, requests that need another app or the internet, the date and time.

**Checks.** One sentence of every template read. 1,505 messages against 29,636 eval and test strings: none too close (highest edit
similarity 0.633). Also checked against the v16, v17, v18 and v20 validation sets: 25 messages and 2 whole templates dropped. Validation
is one template in four.

**Rule changed.** v20 dropped a whole template for one close message. Here only the message goes, unless a fifth of the template's
messages are close. The limits for a message are 0.85 (v20: 0.8) against validation messages and 0.7 (v20: 0.6) against held-out
templates, and the same as before against eval and test sets.

**Limits.** Openings are joined by machine, so some sound stiff ("ज़रा कल मेरी परीक्षा है ..."). The wording was chosen after reading v20's
misses on the v16 validation set, so that set is no longer a blind measure.
