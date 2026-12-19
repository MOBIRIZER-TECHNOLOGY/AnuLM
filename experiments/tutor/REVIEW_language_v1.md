# Review: English language set v1 (`data/edtech/language_v1/`)

Written by the local model qwen3:30b-a3b (`gen_language_v1.py gen`), judged by the same model, then read by hand. English for
Classes 1-10 only: its Hindi was not good enough and was replaced by `hindi_grammar_v1` and `hindi_reading_v1`.

**Result: 158 rows** (147 train, 11 validation): grammar 94, reading 47 on 15 passages, words 13, writing 3, speaking 1.

| Class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| rows | 5 | 8 | 19 | 15 | 31 | 19 | 28 | 17 | 8 | 8 |

**Dropped by hand.** 160 items before the judge. After it, all 195 rows left were read and 37 more dropped (`reviewed_drops_language_v1.json`):
27 blanks or options with more than one right answer ("The ____ village had fields": small), 8 letters and paragraphs shorter than the length they
ask for (58 words for "60-110") or with a false word count, 2 answers the passage does not support. The judge had passed all of these.

**Fixed.**
- The trainer reads only `question` and `answer`. The passage and the options were in fields of their own and would have been lost, so
  the model would have learnt to guess. `anulm/data/ask.py` now puts them into the question, here and in both Hindi sets
  (53 training rows of `hindi_reading_v1`, 81 of `hindi_grammar_v1`). `tests/test_as_asked.py` checks six study sets. None had been trained on.
- The judge had no length limit and one reply ran past 21,000 tokens. Limit 2,500, one retry; jobs that had timed out were judged again.
- All questions on one passage now go to the same side of the train / validation split.

**Checks.** Licence check 0 problems; no question, near copy or 8-word run shared with 50 eval and test files.

**Limits.** Small, and thin in Classes 1, 2, 9 and 10. Passages are plain and alike (village, school, banyan tree). Almost no writing
tasks are left. Not checked by an English teacher. Not trained on yet.
