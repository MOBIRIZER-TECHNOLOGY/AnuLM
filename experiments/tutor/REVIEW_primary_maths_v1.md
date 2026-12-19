# REVIEW: primary_maths_v1 (Class 1-5 maths, 34 topics, English and Hindi)

Builder: `build_primary_maths_v1.py` (templates, no model, no outside text). Data: `data/edtech/primary_maths_v1/` (not in git).
Checked 19 Dec 2026 by Claude, not by a teacher.

## Why

The local model's Class 1-5 questions (`raw_primary2.jsonl` of class1_9_qa_v1) were read in full: 201 of 493 cannot be used,
110 of them because they ignore the topic (shapes, patterns, bar graphs, angles and nets all became mango sums). 34 maths
topics were left with 3 or fewer good rows in both languages together. This set covers those 34.

## What is in it

664 rows: 637 train, 27 validation (selection only). Class 1: 156, 2: 116, 3: 116, 4: 120, 5: 156. 6-10 rows per topic and
language. Own work (`anulm_written`, `generator: template`). Each language has its own numbers, so rows are not translated pairs.

## Checks

- `tests/test_primary_maths_v1.py` recomputes every equation in every answer, and the odd/even, prime, factor, divisibility
  and ordering answers, apart from the builder's code. It also checks that two builds are identical.
- Read by hand: every fact row, and at least one row of each template in each language. Not every numeric variant was read.
- Eval overlap (39,027 strings, 49 files): 4 near duplicates dropped (common factors and multiples, English); 0 exact, 0 shared 8-word runs.
- Licence check: 0 problems.

## Limits

- Templates repeat their wording with new numbers, so variety is low. Keep this set's weight small in a training mix.
- `verified` is left empty: that field means "sympy checked it", and these rows are computed by the builder instead.
- Text only: shape, graph and clock questions describe the picture in words.
