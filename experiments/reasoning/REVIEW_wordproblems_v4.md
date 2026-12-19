# Review: word problems v4 (`data/reasoning/wordproblems_v4/`, `_all`, `_why`)

Built 19 Dec 2026 by `build_wordproblems_v4.py` (seed 1921): 20,000 training rows (English 10,047, Hindi 5,030, Hinglish 4,923), 300
validation rows. Own writing, no model; the sums are computed. `_all` is v2 + v3 + v4 (51,034 rows). `_why` has the same questions in
the same order, with a short line before the sum ("17 less, 32 more.").

**Why.** v20 got 91.1% on dev, 81.9% on the gate test and 79.0% on verbs it had never seen, mostly with the wrong sign. It had learnt
v3's 60 verbs, not "less" and "more". 9 of its 12 dev misses are English stories with one subject for both actions.

**What is new.** 43 verbs in v3's story form and 35 actions of one person, joined under one subject ("She sold 17 and then bought 32
more"); groups in all worlds; 10 sentences for equal shares and 5 for plain groups. Half of the rows are English.

**Was the gate test used?** Its stories were not read. Its scores by kind were seen (sharing 50%, groups then left 42%), and v4 has more
of both kinds. So the next gate score is a second look, not a fully blind one.

**Checks.** About 100 rows of every form read: no wrong sum; four wordings fixed. The calculator agrees with every step. A second build
gives the same files. Licence check 0 problems. No training question in a validation, dev, gate or reasoning set; no 6-word run shared
with dev or gate (3,006 rows dropped for that). v3's nine held-out verbs are not used, so `wordproblems_v3/validation` stays fair; v4
holds out 12 verbs and 3 sentences of its own.

**Limits.** Same author as the test stories. Some stories are odd (a teacher shares 812 sacks among 14 children). Division always comes
out even. Not checked by a teacher.
