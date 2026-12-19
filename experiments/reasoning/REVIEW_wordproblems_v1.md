# Review: word problems v1 (`data/reasoning/wordproblems_v1/`)

Built 19 Dec 2026 by `build_wordproblems_v1.py`: 10,590 training rows (English, Hindi, Hinglish 3,530 each), 180 validation rows
from 10 held-out frames. 69 frames written by hand, 14 kinds of sum, answers computed.

**Why.** On stories it had not seen v18 picks the wrong operation: wordgate_v1/dev 40% (v17 44%). "43 aam the. 27 bik gaye" gave
43 * 27. One-step addition, "how many at first" and two-step stories were near 0%. calc_v12 has only a few wordings per kind.

**Checks.** Licence check 0 problems. No 7-word run (numbers masked) shared with wordgate_v1 dev or gate_test. One Hindi and one
Hinglish row of every frame read. Fixed after reading: "480 प्लेटें में से" (case), "35-35 ... के पैकेट" with feminine nouns, a
grandfather 5 years older than the child, people eating bricks.

**Limits.** The same author wrote these frames and the tests, so the tests may be easier than a real schoolbook. Some stories are
odd (2,753 people on a boat). Not checked by a teacher. dev is used to choose; gate_test is only for the final gate.

## Result of the short check run (`wp_check`, 1,200 steps from the phone base, v1 rows, 19 Dec)

| Validation set | v17 | v18 | wp_check |
|---|---|---|---|
| word problems (wordgate_v1/dev, 135) | 44.4% | 40.0% | **71.1%** |
| reasoning (calc_v12/val_all, 645) | - | 98.9% | 89.6% |
| tool choice (v16 set, 346) | - | 94.2% | 90.2% |

The stories work, so they go into the one combined run. The gate is 90%, so it is not passed. gate_test was not run. Reasoning and
tool choice fell in this short run, which starts again from the base with a smaller share for them: the combined run needs more
steps and must be checked on all three sets. Weakest kinds: "more came" 27% ("15 more got on" became 76 - 15) and "how many at first" 40%.

## v2 (`--v2`, `data/reasoning/wordproblems_v2/`): 13,034 training rows, the same 180 validation rows' frames

16 new frames: 7 "more came", 6 "how many at first", and 3 opposite "some left" stories in the same settings, so the verb decides
and not the place. v1 still rebuilds byte for byte. Licence check 0 problems. 40 English rows of one new frame (birds flying away)
shared a 7-word run with a test and were dropped. One Hindi or Hinglish row of nearly every new frame was read. Not trained on yet, so its effect
is not known. The new frames were written after seeing dev's mistakes; gate_test was not looked at.
