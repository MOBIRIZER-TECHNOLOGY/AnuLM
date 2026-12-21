# Review: readbook_v1 (22 Dec 2026)

Builder: `gen_readbook_v1.py`. Data: `data/edtech/readbook_v1/` (not in git, not for upload). For v29: the reader said "not found" for 69 to 79 of
80 book questions it could answer (docs/RESULTS.md, "Book search and book answers").

## What it is

| | train | validation |
|---|---|---|
| rows | 6,644 | 337 |
| question in English / Hindi / Hinglish | 3,383 / 1,964 / 1,297 (about) | 337 in all |
| "not in the passages" rows | 1,335 (20%) | 62 |
| passages in a row: 1 / 2 / 3 | about a third / half / a sixth | same |
| our own text / DIKSHA (CC BY) | 6,431 / 215 | 332 / 7 |

Six hours of the local qwen3:30b-a3b on the queue (21 Dec, 01:15 to 07:15) read 2,879 passages. Its answer must be copied from the passage; the same
model then answered the questions again in mixed order, from the passage alone, and only rows where the two agree are kept. A "not there" row is kept
only when the second pass also found nothing. The other passages in a row are from the same subject and do not hold the answer.

## Dropped

Quiz pages (623 of the 717 DIKSHA passages were multiple-choice pages, not book text): 2,455 questions. "Not there" questions the check could answer:
2,192. Second answer differs: 879 (and 186 where it found nothing). Answer not copied from the passage: 611. Answer is just the question's words: 521.
Wrong script: 245. Duplicates: 157. Shares text with a test, or is a private-test question (checked by hash, not read): 11. More "not there" rows than
one in five: about 800.

## Read by hand (Claude, 22 Dec)

24 rows across language, kind and source. Answers came from the passage and fit the question in all but two: a DIKSHA quiz page gave "आधा महीने"
(now dropped with all quiz pages), and a bank passage that joins unrelated answers made "How many meters for three rounds?" vague. "Not there" rows
are right but often easy: the other passage is on another topic. Hinglish questions read like a child typing ("taare kya hote hain").

## Checks

- `python -m anulm.data.licences check`: 0 problems, on the rows and on the bare questions.
- No passage the book test uses (74 Class 6 passages of `edtech/packs/rag_eval`), no question or passage sharing 8 words in a row with any test.
- No NCERT, state-board or ShareAlike text. IndicQA left out: it is one of the reading tests.

## Limits

Questions and answers are by one local model and agree with itself, not with a teacher. Bank passages are answers put side by side, not book pages.
Answers are short spans: good for "what / how many", weaker for "why". Enough for a first try: v29 = v24 + this set, measured on the book test.
