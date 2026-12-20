# Review: word problems v5 (`data/reasoning/wordproblems_v5/`, `wordproblems_v5_all/`)

Built 20 Dec 2026 by `build_wordproblems_v5.py` (seed 2014) from `wordstories_v5.txt`: 168 own stories, each written out in English, Hindi
and Hinglish. 8,760 training rows (3,000 / 2,856 / 2,904) from 128 stories, 333 validation rows from 40. The sums are computed. `_all` is
v2 + v3 + v4 + v5 (59,794 rows), all with the short line before the sum.

**Why.** v21 gets 97% of its own training stories and 77% with new verbs. v2-v4 have 51,034 rows but only a few dozen sentence patterns. Here
every story has its own setting, verbs and sentence form: seats, steps, pages, prices, ages, battery per cent, litres, scores.

**Who wrote it.** Claude, as in v1-v4. The local qwen3:30b-a3b was tried first in two small pilots and dropped: it returned placeholders
("story1"), the wrong number of stories in 14 of 21 jobs, or stories that all sounded alike. None of its text is used.

**Held out.** Every eighth story of a kind (19 stories), and every story with a verb that v3 or v4 held out, such as won, lent or paid
back (21 stories). Without the second rule the v3 and v4 validation sets would stop being about verbs never trained on. The verbs are found
with a word list, so a rare wording could slip through.

**Checks.** One random training row of every kind and language (42) read after the build; four English wordings fixed. A second build gives the
same files. Licence check 0 problems. No training question is in a validation, dev, gate or reasoning set. 28 story-language pairs shared a
6-word run with one of those sets and are left out in that language; the builder prints which set, never its text.

**Limits.** Same author as the test stories, so scores here may flatter. One story gives up to 72 rows that differ only in numbers. Some
Hindi and Hinglish lines change the thing counted to sound natural. Not checked by a teacher.
