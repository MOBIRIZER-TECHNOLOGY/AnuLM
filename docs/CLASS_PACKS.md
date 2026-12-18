# Class packs: one class at a time, every class 1-12

Goal: the child picks a board and class (Class 10 and 12 first) and the app loads only that class's
on-device search packs. This page is the interface between the content builders and the app. It extends
the existing pack format (`StudyPack.kt`, `Catalog.kt`, `edtech/packs/*/build_pack.py`). It does not replace it.

Pieces that exist now (2026-12-18):

| file | what |
|---|---|
| `edtech/syllabus/classes.json` | classes 1-12 x CBSE / Bihar Board: subjects, chapters, topics (en + hi, our own words), search words, Bihar notes. Built by `experiments/tutor/build_syllabus.py` (`--check` verifies the file is current) |
| `experiments/tutor/map_chunks_to_class.py` | maps each open passage (`data/edtech/open/chunks.jsonl`, 22,349 rows) to the classes and topics it serves. Keyword match in English and Hindi plus a subject gate, CPU only. Output `data/edtech/open/chunks_by_class.jsonl` (16,377 rows, git-ignored, every licence field kept) and `class_coverage.{json,md}` |
| `edtech/syllabus/cbse_class6.json` | the finer Class 6 topic map the class-6 demo packs use (unchanged) |

## 1. Class ids

`<board>-<class>`: `cbse-1` ... `cbse-12`, `bseb-1` ... `bseb-12`.

- `board`: `cbse` or `bseb` (Bihar School Examination Board). The app's `Profile.board` stores `"cbse"` /
  `"bihar"`, so the app maps `bihar` to `bseb` when it builds a class id. Use one constant for this, not
  string building spread across the code.
- Classes 11-12 are the **science stream core** for now (Physics, Chemistry, Biology, Maths, English Core,
  Hindi Core). Later streams get a suffix: `cbse-12-commerce`, `cbse-12-arts`. A class id without a suffix
  always means the science core.
- Topic ids do not depend on the board: `<subject code>.<class 2 digits>.<chapter 2 digits>.<topic 2 digits>`,
  e.g. `sci.10.04.01` (Ohm's law). `cbse-10` and `bseb-10` share ids. Each `bseb-*` subject carries
  `"bseb": "same" | "close" | "unsure"`, which says how far the shared list holds for Bihar (see
  `classes.json` notes). Codes: `mat sci sst evs eng hin phy che bio`.
- Subject keys are the app's `SubjectStyle` keys (`maths science social english hindi`) plus new ones the
  app needs styles for: `evs`, `physics`, `chemistry`, `biology`. Until those are added they show the
  "Study" style (`SubjectStyle.of` fallback), which works.

## 2. Pack files (one subject of one class)

The format stays the same: a zip with `manifest.json` + `chunks.jsonl` (+ optional `questions.jsonl`,
`learn.jsonl`, `qa.jsonl`, `vectors.f16`, `qa_vectors.f16`, `demo.json`). Every file is listed with its
sha256 and checked on load. The changes below are **additions only**: an old app ignores them, and old
packs (no `board` field) keep working.

File name: `<pack_id>_v<version>.pack`. For new packs, pack_id = `<board>_<class>_<subject>[_<lang>]`, e.g.
`cbse_10_science_v1.pack`, `both_10_maths_hi_v3.pack`. Use `both` when one pack serves CBSE and Bihar
(maths and science 9-12, see `bseb` = `same`). Existing ids (`class10_maths_hi`, `class6_science`) stay as
they are. `Catalog.versionOf` already reads `_v<N>.pack`.

New manifest fields:

```json
{
  "pack_id": "both_10_science",
  "class": 10,
  "subject": "science",
  "boards": ["cbse", "bseb"],
  "class_ids": ["cbse-10", "bseb-10"],
  "stream": null,
  "syllabus": {"file": "edtech/syllabus/classes.json", "version": 1},
  "topics": {"sci.10.04.01": 37, "sci.10.04.02": 21},
  "lang": "hi+en",
  "licence": {
    "src": ["anulm_written", "openstax_cc_by", "english_wikipedia", "hindi_wikipedia", "diksha_cc_by"],
    "share_alike": true,
    "summary": "Explanations by the AnuLM team plus open passages: OpenStax and DIKSHA (CC BY 4.0), Wikipedia (CC BY-SA 4.0). Wikipedia passages stay CC BY-SA 4.0; credits are in credits.jsonl.",
    "credits_file": "credits.jsonl"
  }
}
```

- `boards`: which boards may show this pack. Missing means every board, so old packs still appear.
- `topics`: topic id to number of chunks. The class screen can mark topics that have no content yet.
- New chunk row fields (`chunks.jsonl`): `topic_id`, `licence`, `url`, `attribution`. `StudyPack.read`
  reads only the fields it knows, so these are safe to add. `chapter_no` / `chapter` / `topic` come from the
  chapter and topic of `classes.json`, so `KidCatalog.parse` builds the chapter list without any change.
- `credits.jsonl` (new, listed in `files`): one row per source document, with title, url, licence, licence
  url, attribution and share_alike. The app shows it on a "Where this comes from" screen, and the answer
  card names the source of the passage it quotes. CC BY and CC BY-SA require this.

## 3. Class manifest (one per class id)

A small JSON next to the packs. It lets the class picker show what a class has and how big it is without
opening any zip: `packs/classes/<class_id>.json`.

```json
{
  "class_id": "bseb-10",
  "board": "bseb",
  "class": 10,
  "title": {"en": "Class 10 (Bihar Board)", "hi": "कक्षा 10 (बिहार बोर्ड)"},
  "manifest_version": 1,
  "syllabus_version": 1,
  "languages": ["hi", "en"],
  "subjects": [
    {"subject": "maths", "pack_id": "both_10_maths_hi", "file": "both_10_maths_hi_v3.pack", "version": 3,
     "size": 2600000, "sha256": "…", "lang": "hi+en", "topics": 16, "topics_covered": 15, "bseb": "same"},
    {"subject": "science", "pack_id": "both_10_science", "file": "both_10_science_v1.pack", "version": 1,
     "size": 4200000, "sha256": "…", "lang": "hi+en", "topics": 24, "topics_covered": 24, "bseb": "same"}
  ],
  "missing_subjects": ["social", "hindi", "english"],
  "total_size": 6800000,
  "licence_summary": "Own work + CC BY 4.0 + CC BY-SA 4.0 (Wikipedia). No NCERT, BSEB or BTBC textbook text.",
  "min_app_version": "0.4.0",
  "notes": "Bihar social science uses its own books; the CBSE-outline pack is marked 'close'."
}
```

`packs/index.json` lists every class manifest the app knows about (`class_id`, title, total_size,
bundled or downloadable). The class picker uses it to show "on the phone", "can download" and "coming soon".

## 4. Where packs live

| place | what | how it gets there |
|---|---|---|
| `app/src/main/assets/packs/` (in the APK) | starter packs: today the Class 6 demo and `class10_maths_hi_v2`. For a Class 10 build: `cbse-10`/`bseb-10` maths + science, about 5 MB | built by `edtech/packs/*/build_pack.py`, copied in before `assembleDebug` |
| `files/packs/` (app-private storage) | downloaded or side-loaded packs, flat `*.pack` as now, plus `files/packs/classes/<class_id>.json` | a download screen (not built yet), or `adb push` / a file shared from another phone during testing |

The existing rule stays: for each pack_id, the highest version wins, and a downloaded pack wins a tie
(`Catalog.load`, `StudyPack.newest`). Packs are checked by sha256 whichever place they come from. We have
not chosen a download host yet. Whatever host we use must serve the class manifest and the packs over
HTTPS, and the app must check the sha256 values in the class manifest against what it downloaded.

Size per class if every mapped open passage is packed (text zipped + 256-d float16 vectors):
Class 10 about 2.6 + 1.9 MB, Class 12 about 1.4 + 1.0 MB, Class 6 (largest) about 3.6 + 2.6 MB. Our own
written chunks, questions and Q&A banks add 0.1-1 MB per subject (the class-6 packs are about 1 MB each).
A full class is 5-10 MB. All twelve classes for one board would be about 80 MB, so one class at a time
is the right unit.

## 5. Loading one class at a time

Today `KidCatalog.load` reads only the small files of every pack (manifest, chunks, demo), which is
cheap. But `StudyPack.loadAll` (from `ChatViewModel`, at model load) reads **every** pack in full,
vectors and Q&A banks included, into `Assistant.packs`. That works with six packs. It will not work with
50. The change:

1. `Profile` (board, classNo) gives the class id. `KidCatalog.forClass` already filters the home screen
   by class. Add a board filter: keep a pack when it has no `boards` field or its `boards` contains the
   profile's board.
2. `StudyPack.loadAll(ctx, classId)` reads only the packs of that class: the manifest first (stop reading
   the zip when the manifest's class or board does not fit), then the rest of the zip.
3. When the child changes class in Settings or onboarding, drop `Assistant.packs` and load the new
   class's packs on the IO dispatcher. The model stays loaded. Only the packs change.
4. Cross-class questions ("what is Ohm's law" asked in Class 12) are answered from the class's own packs.
   Class 12 physics has its own Ohm's law topic (`phy.12.02.01`). We do not search other classes.

## 6. Coverage snapshot (open passages only, 2026-12-18)

From `map_chunks_to_class.py --min 3`. A topic counts as covered when at least 3 passages are mapped to
it. "level fits" counts only passages whose `class_hint` includes the class. Full English Wikipedia and
OpenStax also count for Classes 11-12. These figures count **open passages only**, not our own written
packs. They say whether material exists, not that it is good. On a 40-link read for Classes 10 and 12,
about 3 links in 4 were right. The others use a topic's words only in passing.

| class | subject | topics | covered (>=3) | % | covered in Hindi | covered, level fits | passages | en | hi |
|---|---|---|---|---|---|---|---|---|---|
| 10 | maths | 16 | 15 | 94 | 10 | 15 | 641 | 562 | 79 |
| 10 | science | 24 | 24 | 100 | 23 | 24 | 1918 | 1527 | 391 |
| 10 | social | 22 | 21 | 96 | 18 | 21 | 826 | 525 | 301 |
| 10 | english | 10 | 6 | 60 | 3 | 6 | 159 | 100 | 59 |
| 10 | hindi | 11 | 6 | 55 | 6 | 5 | 150 | 0 | 150 |
| 12 | physics | 17 | 16 | 94 | 6 | 15 | 380 | 332 | 48 |
| 12 | chemistry | 10 | 9 | 90 | 3 | 9 | 640 | 546 | 94 |
| 12 | biology | 15 | 13 | 87 | 9 | 13 | 673 | 537 | 136 |
| 12 | maths | 13 | 5 | 38 | 0 | 5 | 33 | 26 | 7 |
| 12 | english | 6 | 3 | 50 | 3 | 3 | 98 | 52 | 46 |
| 12 | hindi | 7 | 3 | 43 | 3 | 0 | 128 | 0 | 128 |
| 11 | physics / chemistry / biology / maths | 14 / 12 / 18 / 14 | 14 / 12 / 18 / 13 | 93-100 | 10 / 4 / 14 / 7 | 13 / 12 / 17 / 13 | 543 / 364 / 1446 / 524 | | |
| 9 | maths / science / social | 15 / 12 / 20 | all | 100 | 9 / 12 / 16 | all | 799 / 2392 / 1208 | | |
| 6-8 | maths, science, social | 14-19 each | 15-19 | 94-100 | 8-17 | 12-19 | 677-2374 | | |
| 6-9, 11 | english / hindi | 7-13 | 4-12 | 57-92 | 4-9 | 0-12 | 82-455 | | |
| 1-5 | all | 6-14 each | keyword hits only | 50-100 | | **0-6** | | | |

The full table, with every topic below the bar, is in `data/edtech/open/class_coverage.md`. Rebuild it
with the mapper.

Weakest:
- **Class 12 maths** (5 of 13 topics; inverse trig, applications of derivatives, definite integrals,
  linear programming and Bayes have almost nothing). The corpus has no calculus or Class 12 algebra text.
- **Classes 1-5: nothing at their level.** The corpus was fetched for Classes 6-10, so the "covered"
  numbers there are adult text that happens to use "addition" or "water". It is not usable for small
  children. These classes need our own short written material (like the class-6 packs) or readers at
  their level.
- **Hindi-medium maths and science at 11-12**: Class 12 chemistry has 3 topics covered in Hindi, maths 0,
  physics 6. Class 10 maths has 10 of 16 in Hindi.
- **Language subjects** (English, Hindi, all classes): unseen passages, letter and notice writing, and
  textbook literature are not in the open corpus, and the literature never will be (the books are all
  rights reserved). Grammar topics are covered.

## 7. Licences

- Textbook text (NCERT, Bihar Board / Bihar State Textbook Publishing Corporation, SCERT Bihar, UP Board)
  is all rights reserved and is never in a pack. `classes.json` holds only topic names in our own words
  and a chapter grouping of our own. Facts about which subjects and topics a class studies are not text
  we copy.
- Of the mapped Class 10/12 passages, about 75 % are Wikipedia (**CC BY-SA 4.0**). A pack that contains
  them must keep those passages under CC BY-SA 4.0 with attribution (title, link, "Wikipedia
  contributors", licence), and must say so in the pack and in the app. Zipping them next to our own text
  is aggregation and is fine. **Rewording or shortening a Wikipedia passage makes an adaptation**, which
  must also be CC BY-SA. If we ever want a pack under a non-share-alike licence, use only OpenStax / DIKSHA
  (CC BY) and our own text.
- OpenStax and DIKSHA (CC BY 4.0) need the credit line. DIKSHA items name the state organisation that
  made them (UP SCERT, Tamil Nadu, ...). Keep the `attribution` field.
- Vectors made with EmbeddingGemma carry the Gemma Terms of Use notice in the manifest, as the current
  packs do.
- `python -m anulm.data.licences check` must pass on every pack's rows before a release.

## 8. What a Bihar-government demo package would contain, and what is missing

**It would contain:** the app APK with the model, with Bihar Board picked at onboarding, and the
`bseb-10` class (maths and science first, Hindi and English medium). Maths: the existing Hindi Class 10
maths pack, written by us. Science: our own explanations, plus open passages from OpenStax, DIKSHA and
Wikipedia, each credited. Practice questions written by us. Offline search, read-aloud and the copy
check. A credits screen and a one-page licence note: no textbook text, open sources named.

**What is missing:**
- **Textbook licence.** We cannot show or train on Bihar's own books (BTBC / SCERT Bihar) or NCERT books.
  A government partner could give us a licence. Until it does, answers cannot quote "the book", and
  page-by-page help for a lesson is not possible. This matters most for Hindi, English and social
  science, where Bihar uses its own books.
- **Bihar syllabus check.** `classes.json` uses the CBSE outline for Bihar. Maths and science 9-12 are
  marked "same" from what we know. Social science and languages are "close". Classes 1-8 are "unsure".
  We have not checked whether BSEB still examines the topics CBSE dropped in 2023. A Bihar teacher or the
  BSEB model papers must confirm this before a demo.
- **Bihar exam style.** BSEB papers are about half multiple-choice. Our practice sets are mostly short
  written answers, and MCQ practice for Bihar does not exist yet.
- **Coverage.** Class 10 social science, English and Hindi have no packs of our own. Class 12 maths has
  almost no open material. Hindi-medium Class 11-12 material is thin. Classes 1-5 have nothing at their
  level.
- **Quality and eval.** The topic mapping is keyword-based (about 3 links in 4 right on a small read) and
  no teacher has reviewed it. Wikipedia text is not written for a Class 10 child. The private tutor evals
  cover Class 9-10 maths and science (50 items) and Class 6 (80 items). Nothing measures Class 11-12, the
  social sciences beyond Class 6, or Bihar-specific questions. We cannot report a Bihar Board answer
  accuracy yet.
- **Delivery.** Packs for more than one class need a download host (not chosen) or side-loading, and the
  app still loads every pack at start. Section 5 describes the fix.

## Rebuild

```bash
P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe
$P -X utf8 experiments/tutor/build_syllabus.py            # edtech/syllabus/classes.json
$P -X utf8 experiments/tutor/build_syllabus.py --check    # fails if the JSON is out of date
$P -X utf8 experiments/tutor/map_chunks_to_class.py       # data/edtech/open/chunks_by_class.jsonl + coverage (~1.5 min, CPU)
```
