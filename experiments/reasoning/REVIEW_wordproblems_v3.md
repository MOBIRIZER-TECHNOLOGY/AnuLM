# Review: word problems v3 (`data/reasoning/wordproblems_v3/`)

Built 19 Dec 2026 by `build_wordproblems_v3.py` (seed 1920): 18,000 training rows (English 5,998, Hindi 6,022, Hinglish 5,980),
300 validation rows. Own writing, no model; the sums are computed.

**Why.** v19 (with v2's hand-written stories) reached 77.8% on wordgate_v1/dev, but 2 of 15 on "some sold, then some bought": the
first step became a plus, or the second step was left out. English "15 more got on" was always subtracted (0 of 5). v2 has only a
few frames of each kind, so a sentence decided the sum, not the verb.

**What is new.** A story is an opening, one or two events and a question, put together from parts: 6 settings, 60 verbs (31 "taken
away", 29 "added"), four ways to tell one event and five to tell two. Events come in every order (minus-plus, plus-minus,
minus-minus, plus-plus), from a number or from equal groups, and the question can ask for the start. The same openings and
questions go with every verb, so only the verb tells the sum.

**Checks.** Licence check 0 problems. Every verb read in Hindi and Hinglish for both genders; 60 whole rows of all ten shapes read,
no wrong sum. No 6-word run (numbers masked) shared with wordgate_v1 dev or gate_test; sheep replaced goats, which are in a gate
story. A second build gives the same file (sha256). `tests/test_wordproblems_v3.py` checks the signs against the verbs.

**Validation** holds out nine verbs (missing, brought back, handed out, won ...). It shows whether the idea is learnt beyond the list.

**Limits.** Written after reading dev's mistakes, so dev is no longer a blind measure; gate_test is the blind one. The same author
wrote the test stories. Some stories are odd (1,653 people in a park; 49 monkeys "came back"). No comparison or sharing here (v2 has
them). Not checked by a teacher.
