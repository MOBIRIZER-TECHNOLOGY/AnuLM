# Review: wordproblems_v7 (22 Dec 2026)

Why: v25 and v26 missed v3val by reading the second step's sign wrongly (docs/SCHOOL_DATA_PLAN.md). 28 own stories (`wordstories_v7.txt`)
in English, Hindi and Hinglish: A_R 12, R_R 8, R_A 5, R 3 (two with "kha liye", "kharch kar diye").
Built by `build_wordproblems_v5.py --set v7` (seed 2016).

- Rows: train 1,224 (408 per language), validation 45. No repeated question. Every answer is computed and checked (`eval(sum) == x > 0`).
- Verbs that v3/v4 hold out (lent, returned, won, gave back ... `HELD_VERBS`) are not used, so v3val still asks about verbs never trained on.
  "came back" / "वापस आ गए" is not a held verb and is used.
- Checked against wordgate dev and gate test, reasoning_set, v3/v4/v5/v6 validation and the v3val items: a story in a language that shares a
  6-word run (numbers masked) with any of them is dropped. 18 story-language pairs were dropped (list printed by the builder).
- Read 4 random rows: question, steps and answer agree; Hindi and Hinglish read naturally.
- Licence check: 1,224 rows, 0 problems (src anulm_written).
- Not in any training mode yet. Use in the next mode as part of the older-stories group, keeping v24's shares (mix rule 1).
