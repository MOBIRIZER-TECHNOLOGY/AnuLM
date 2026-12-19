# REVIEW: hindi_grammar_v1 (Hindi grammar, Classes 1-10)

Builder: `build_hindi_grammar_v1.py` (hand-written tables, no model, no outside text). Data: `data/edtech/hindi_grammar_v1/`
(not in git). Written and checked 19 Dec 2026 by Claude. **No Hindi teacher has checked it yet.**

## Why

The local model's Hindi (410 of the 838 items in language_v1) was read on 19 Dec: all grammar and word items, and the reading
and writing items with long texts cut short. It is left out of language_v1 (`SKIP_SUBJECTS` in `gen_language_v1.py`):

- invented facts: idioms that do not exist, "10 kinds of samas", a made-up synonym for "market", wrong sandhi
- items that ignore the topic (fill in any village name, under "nouns")
- questions about a poem or passage that was never written
- long answers in weak Hindi, with gender and case errors

## What is in it

450 rows: 434 train, 16 validation (selection only), 53 grammar and word topics, 96 of them multiple choice.
Classes 1-10: 35, 38, 43, 33, 21, 48, 56, 66, 45, 65. Own work (`anulm_written`, `generator: hand`).

## Checks

- Every table row was read while writing; the wrong options of every four-option question were read after the build.
- `tests/test_hindi_grammar_v1.py`: unique ids, exactly one right option, no Latin letters, and letter splits that spell
  the word again.
- Eval overlap (39,027 strings, 49 files): 0. Licence check: 0 problems.

## Limits

- Where school books differ, the common school answer is given (8 karak, 6 samas, 8 sentence types by meaning; nouns 3 or 5).
- No reading passages, poems, letters or essays. Those Hindi topics still have no usable rows.
- Small set: 4-15 rows per topic.

**Fixed 19 Dec 2026, before any training:** the list of options was only in a field of its own, which the trainer does not read. It is now part of
the question (`anulm/data/ask.py`).
