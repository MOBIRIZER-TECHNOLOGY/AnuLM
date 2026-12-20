# Review: word problems v6 (`data/reasoning/wordproblems_v6/`, `wordproblems_v6_all/`)

Built 20 Dec 2026 by `build_wordproblems_v5.py --set v6` (seed 2015) from `wordstories_v6.txt`: 99 more own stories in English, Hindi and
Hinglish, written by Claude. 5,928 training rows from 84 stories, 135 validation rows from 15. `_all` is v2 to v6 (65,722 rows).

**Why.** The short check on v5 showed that stories with their own wording carry over to new ones (held-out v5 stories 52.3% to 67.3%). v6 adds
more of the kinds that stayed weak: two losses in a row (40.0% to 14.3%, the model read "and 46 more were stolen" as an addition), groups then
more, equal parts asked both ways, and how many there were at first.

**How far the validation sets steered this.** The kinds were chosen from scores and misses on the v3, v4 and v5 validation sets, and the "how many
crates for {a} apples" form was prompted by misses on v4's held-out sentence. So v4's equal-share score is no longer fully independent. v3's
held-out verbs stay out of training by the same word list as in v5. The gate test was not read; the builder only reports which stories overlap it.

**Checks.** One random training row of every kind and language (42) read: no wrong sum. Four English wordings fixed before the build. A second build
gives the same files. Licence check 0 problems. No training question is in a validation, dev, gate or reasoning set. 5 story-language pairs shared a
6-word run with a test set and are left out in that language.

**Limits.** As for v5: same author as the test stories, up to 72 rows per story that differ only in numbers, not checked by a teacher.
