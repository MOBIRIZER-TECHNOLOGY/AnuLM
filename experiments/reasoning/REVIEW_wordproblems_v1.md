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
