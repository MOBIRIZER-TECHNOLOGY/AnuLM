# Review: schoolbench_v1, part 1 (maths, kindergarten to Class 5)

20 Dec 2026. 900 questions: all 75 maths topics from kindergarten to Class 5, six in English and six in Hindi for each. 450 are the development half; the 450
of the gate half have been counted and machine-checked, not read. The questions and their builder are private (`data/edtech/eval_private/`, not in git);
their hashes are in `edtech/eval_private_keys.txt`, so the licence check refuses them in any training set.

| check | result |
|---|---|
| answers | computed in code from the numbers in the question; shape and calendar facts from small tables |
| the right answer is accepted by the grader | 900 of 900 |
| repeating the question would score | 113, all of them "which of these two" questions, marked `choice`; results are also given without them |
| same question in a training set (402,877 rows read) | 0 |
| same sentence with other numbers in a school training set | 0 |
| reading | about a third of the development half read; fixed: one Hindi grammar slip, 15 questions that gave their own answer away, seven sentences also used in training |

Limits: the two halves share sentence patterns (the numbers differ), so a high gate score shows arithmetic and reading of these patterns, not every wording.
Questions are text only: reading a real clock, a drawn graph or a picture is not tested. No teacher has checked it yet.

Still to write: maths for Classes 6-10 and all other subjects (docs/SCHOOL_DATA_PLAN.md).

## Part 2: maths, Classes 6 to 10 (20 Dec 2026)

Built by `data/edtech/eval_private/make_schoolbench_v1_b.py` (private, like part 1): 895 questions, 75 topics, English and Hindi, 449 development and 446 gate. One more ("What is the cube of 7?") was taken out before any version was scored: it is also in class1_9_qa_v1, which v25 is trained on. Part 1 rebuilds byte for byte the same.

- The grader accepts the right answer for all 895. 37 offer the answer as a choice and are flagged.
- One question, "What is the cube of 7?", is also in the training data (class1_9_qa_v1, of 402,877 rows read).
- mat.07.04.03 (congruent triangles) has 4 gate questions short of the planned 12 (2 in each language).
- I read the English development questions. The Hindi ones have not been read through, and a maths teacher has not checked either.
- Not scored on any model yet. The other subjects are on hold: open datasets come first.
