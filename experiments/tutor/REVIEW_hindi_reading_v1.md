# REVIEW: hindi_reading_v1 (Hindi reading and writing, Classes 3-10)

Builder: `build_hindi_reading_v1.py` (stories, poems, passages, letters and paragraphs written for this app; no model run, no
outside text). Data: `data/edtech/hindi_reading_v1/` (not in git). Written and checked 19 Dec 2026 by Claude.
**No Hindi teacher has checked it yet.**

- **Why:** the local model asked about poems and passages it never wrote (REVIEW_hindi_grammar_v1.md), so these topics had no rows.
- **Size:** 76 rows: 71 train, 5 validation (selection only). 58 questions on 16 passages and poems, 18 model answers (letters,
  applications, e-mail, notice, dialogue, advertisement, story, paragraphs). Classes 3-10: 6, 8, 8, 10, 10, 10, 10, 14.
- **Checks:** each answer was checked against its passage while writing. Eval overlap (39,027 strings, 49 files): 0 for
  questions, answers and passages. Licence check: 0 problems. `tests/test_hindi_reading_v1.py`: every reading row has its
  passage, and no passage is on both the train and validation side.
- **Limits:** very small. The literature topics (Class 9-10 prose and poetry lessons) are not covered, because those books are
  all rights reserved. Names and places in the letters are invented.

**Fixed 19 Dec 2026, before any training:** the passage was only in a field of its own, which the trainer does not read. It is now part of
the question (`anulm/data/ask.py`).
