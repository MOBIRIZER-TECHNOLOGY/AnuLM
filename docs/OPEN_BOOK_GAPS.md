# Where there are no open books (Classes 1-10), 18 Dec 2026

The owner asked for this list on 18 Dec: Classes 1-10 come first, for both CBSE and Bihar Board.
"Open" means the licence allows both training and redistribution (see edtech/licences.json). NCERT, BSEB/BTBC and
SCERT Bihar books are all rights reserved, so none of them are used.

What we have: English, Simple English and Hindi Wikipedia, Hindi Wikibooks, OpenStax CC BY first editions, DIKSHA
items licensed CC BY, and public-domain readers. This list comes from data/edtech/open/class_coverage.md and the
class packs (edtech/packs/REVIEW_class_packs_v1.md).

## No usable open material

| class | subject | why | stopgap |
|---|---|---|---|
| 1-5 | English | 400-700 passages match the topic, but none fit the level (0%); Wikipedia is adult text | language_v1 (own, qwen3-written and judged) |
| 1-5 | Hindi | 30-80 passages, none at the level | language_v1 |
| 1-5 | Maths | only 16-29 passages fit the level; after dropping teacher-training (D.El.Ed) items, 5-22 pieces are left, and they are pitched years too high | own-written maths with machine checks (planned: class1_9_qa_v1) |
| 3-5 | EVS | 1,500-1,900 passages, none at the level | own-written, judged (planned) |
| 1-5 | all | so no class packs for Classes 1-5 yet (builder skips them) | the questions above |

## Thin (pack exists, but small or patchy)

| class | subject | topics covered | note |
|---|---|---|---|
| 6-10 | Hindi (language) | 6-8 of 9-12 | grammar and literature topics thin; language_v1 helps |
| 9-10 | English | 6-9 of 10-11 | literature / writing topics; language_v1 helps |
| 6 | maths | 13/15 | |
| 8 | maths | 11/14 | |
| 7 | all | hand check 12/20 on topic | Wikipedia often off-level (titration curves under "acids, first look") |

## Bihar Board

- 19 Dec: Class 6-8 maths and science chapter titles compared, from third-party pages: docs/BIHAR_6_8_SYLLABUS.md. Not confirmed yet.
- Classes 9-10: Bihar uses the NCERT syllabus (maths and science "same"), so the packs are `both_9_*` and `both_10_*`.
- **Classes 1-8: the Bihar syllabus is marked "unsure"** in edtech/syllabus/classes.json, so the packs are CBSE only.
  Someone needs to check the SCERT Bihar book contents (only the topic lists; the text stays unused) to say
  same / close / differs.
- No open Bihar-specific material was found. BTBC/SCERT books carry no open licence.

## Possible open sources (each needs the owner's yes before any download)

- **StoryWeaver (Pratham Books)**: children's story books in Hindi and English, most under CC BY 4.0. This would
  fill Class 1-5 English/Hindi reading. Each book's licence must be checked; skip NC ones.
  18 Dec: the owner said yes. The public search API lists 5,168 Hindi and 10,000+ English books (metadata only).
  But the story text is not served without signing in ("You are not authorized to read this story"), and the per-book
  licence is not in the public metadata either. So nothing has been downloaded. It needs either the owner's own
  StoryWeaver account (they sign in and download; Claude does not create accounts or enter passwords) or a bulk
  copy from Pratham Books.
- **Pratham "Read India" / other CC BY primary maths material**: not checked yet.
- More DIKSHA items tagged Class 1-5 for students (not teacher courses). The fetcher already does this and found
  few CC BY ones.
