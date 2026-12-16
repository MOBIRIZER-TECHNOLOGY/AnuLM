# Class 6 demo packs: content spec

One small offline pack per Class 6 CBSE subject, for showing the study app to children and parents:
`class6_maths`, `class6_science`, `class6_english`, `class6_hindi`, `class6_social`. Each pack is bilingual
(every item in Hindi and in English, except where the subject is itself a language, see below).

## Licence (hard rule)

- Everything is **our own writing** (`"src": "anulm_written"`). NCERT, Bihar Board and UP Board books are all
  rights reserved: do not copy, translate or closely paraphrase their text, exercises, stories or poems.
  Chapter and topic *names* and general facts ("water boils at 100 °C") are fine; the sentences must be ours.
- No text from any other book or website either. No real living people's quotes.
- Topics follow the current CBSE Class 6 syllabus (2024-25 NCERT books: Ganita Prakash, Curiosity,
  Exploring Society: India and Beyond, Poorvi, Malhar); the wording, examples, names and numbers are new.

## Files in `edtech/packs/class6_<subject>/`

All UTF-8, LF line endings, one JSON object per line for `.jsonl`.

### `chunks.jsonl`: short explanations the app searches and reads aloud (16-24 rows)

```json
{"id": "c6sci_en_03_01", "chapter_no": 3, "chapter": "Mindful Eating", "topic": "Nutrients in food", "lang": "en",
 "text": "Food gives us nutrients. Carbohydrates and fats give energy ...", "keys": "nutrients carbohydrate protein vitamin", "src": "anulm_written"}
```
- 8-12 topics, each written once in Hindi (`"lang": "hi"`, chapter and topic names in Hindi) and once in
  English (`"lang": "en"`). The two versions say the same thing; the Hindi is natural Hindi, not a word-by-word
  translation. Use simple words for an 11-year-old.
- `text`: 2-5 sentences, 200-550 characters, one idea, with one small example. Answers a question on its own.
- `keys`: 4-10 search words a child might use, including everyday words and (in `hi` rows) the English term
  and common Hinglish spellings (e.g. "पोषक तत्व nutrient poshak").
- ids: `c6<subj>_<lang>_<chapter 2 digits>_<n 2 digits>`; subj = mat, sci, eng, hin, sst.

### `questions.jsonl`: sample questions with answers (5-8 per language)

```json
{"id": "q6sci_en_01", "chapter_no": 3, "chapter": "Mindful Eating", "lang": "en", "marks": 2,
 "question": "Name two foods rich in protein and say why our body needs protein.",
 "answer_text": "Dal and eggs (also milk, paneer, beans). Protein builds and repairs the body.",
 "steps": [], "answers": [],
 "points": [["dal", "pulses", "beans", "egg", "milk", "paneer", "soya"], ["build", "repair", "growth", "grow"]],
 "src": "anulm_written"}
```
- Every question is answered by one of the pack's chunks (the app reads the chunk as the answer).
- `answer_text`: the model answer, 1-3 short sentences.
- **Maths**: `answers` = the numeric final answer(s) as numbers (e.g. `[40]`, `[0.875]` for 7/8), `steps` = the
  worked lines, each a line of working a child would write (`"2 × (12 + 8) = 40"`), and `points: []`.
- **Other subjects**: `answers: []`, `steps: []`, `points` = 2-4 key points the answer must contain; each point
  is a list of 1-7 alternative short words or phrases (lower case, as written in a copy), any one of which counts.
  Hindi points in Devanagari (add a Roman Hinglish spelling only if children often write it that way).
  `marks` = number of points (1 mark a point).

### `demo.json`: the four demo examples

```json
{
 "pack_id": "class6_science", "subject": "science",
 "title": {"en": "Class 6 Science", "hi": "कक्षा 6 विज्ञान"},
 "intro": {"en": "one line on what this demo covers", "hi": "..."},
 "samples": {"en": ["q6sci_en_01", "..."], "hi": ["q6sci_hi_01", "..."]},
 "page_scan": {
   "en": {"heading": "Chapter 7: Temperature", "lines": ["short printed line", "..."], "ask": ["question about the page", "..."]},
   "hi": {"heading": "अध्याय 7: ताप", "lines": ["..."], "ask": ["..."]}
 },
 "copy_check": {
   "en": {"question_id": "q6sci_en_02", "handwritten": ["what a child wrote, line by line"], "expect": "2/3: misses ..."},
   "hi": {"question_id": "q6sci_hi_02", "handwritten": ["..."], "expect": "..."}
 },
 "voice": {"en": "a question a child would ask aloud", "hi": "बोलकर पूछा जाने वाला प्रश्न"}
}
```
- `samples`: all question ids of that language, in a good showing order.
- `page_scan.lines`: a short "textbook page" in our own words (8-13 lines, each at most 46 characters, plain
  sentences, no bullets or tables; maths may use `=`, `×`, `÷`, `/`). It must contain the facts that the
  `ask` questions (2 of them) are answered by. Printed, so spelling must be perfect.
- `copy_check.handwritten`: 3-6 short lines (at most 34 characters each) a child wrote for that question,
  with **one realistic mistake**: maths, one wrong step that makes the final answer wrong; other subjects, one key
  point missing (the others present using words from `points`). `expect`: the result the check should give.
- `voice`: one question that a pack chunk answers, as a child would say it (no symbols, numbers as words are fine).

## Language subjects

- **English** pack: the subject is English, so explanations and questions are in English (`"lang": "en"`).
  The Hindi rows (`"lang": "hi"`) explain the same grammar point in Hindi for a Hindi-medium child (the example
  sentences stay English). Questions: 5-8 in English, 5-8 Hindi-language questions about English
  ("'happy' का विलोम शब्द अंग्रेज़ी में क्या है?").
- **Hindi** pack: grammar and usage (संज्ञा, सर्वनाम, विशेषण, क्रिया, लिंग, वचन, विलोम, पर्यायवाची, मुहावरे,
  पत्र लेखन) plus one short original passage. The `hi` rows are in Hindi; the `en` rows explain the same point in
  English for an English-medium child (examples stay Hindi).

## Review

Write `REVIEW_class6_<subject>.md` (short): topics covered, counts, how you checked facts and maths, the
licence statement, and anything you are unsure of. Run `python -X utf8 edtech/packs/class6_check.py <subject>`
and fix every error before you finish.

### `learn.jsonl`: step-by-step lessons for Learn mode (added 2026-12-16)

For **every chapter that has chunks, in both languages**, 3-5 small teaching steps. The app shows one step's
`bit`, asks its question, waits for the child's answer (typed, spoken or a tapped option), praises or gently
corrects with `hint` / `explain`, then moves on. Own writing only, based on that chapter's chunks (never NCERT text).

```json
{"id": "l6sci_en_03_1", "chapter_no": 3, "chapter": "<exactly the chunks' chapter name in this lang>", "lang": "en",
 "step": 1, "chunk": "c6sci_en_03_01",
 "bit": "Food gives our body nutrients. Rice, roti and potato have carbohydrates. They give us energy to run and play.",
 "type": "mcq", "q": "Which nutrient gives us energy?",
 "options": ["Carbohydrates", "Water", "Fibre"], "answer": "Carbohydrates",
 "accept": [["carbohydrate", "carbohydrates", "carbs"]],
 "hint": "Think of rice and roti.", "explain": "Rice, roti and potato are rich in carbohydrates, which give energy.",
 "src": "anulm_written"}
```

- ids `l6<subj>_<lang>_<chapter 2 digits>_<step>`; `step` 1..n in teaching order; `chunk` = a chunk id of the
  same chapter and language that the bit is based on.
- `bit`: 1-3 short sentences, at most 220 characters, words a 11-year-old knows, one idea only. Hindi rows in
  natural Hindi (Devanagari), English rows in English; the language-subject rule above applies (English pack's
  Hindi rows keep English example sentences, Hindi pack's English rows keep Hindi examples).
- `type`: `mcq` (3-4 `options`, `answer` is exactly one of them, the others plainly wrong for a child who read
  the bit), `blank` (`q` has `____` once; `answer` is the missing word or number), or `short` (one-line answer).
  Each chapter and language has at least one `mcq` and one `blank` or `short`.
- `accept`: like `points` in questions: a list of groups, each a list of alternative words; ALL groups must be in
  the child's answer for it to count right. 1-2 groups, short words (maths: the number, e.g. `[["46"]]`).
  `answer` must itself pass `accept`.
- `hint`: a gentle nudge that does not give the answer away. `explain`: one sentence with the right answer and why.
- No `q` gives away its own answer (for `blank`, the answer word is not elsewhere in `q`).

### `demo.json` `answer_sheet`: the paper answer-sheet example (added 2026-12-16)

```json
"answer_sheet": {
  "en": {"questions": ["l6sci_en_03_1", "l6sci_en_02_2", "l6sci_en_08_4", "q6sci_en_06", "q6sci_en_08"],
         "handwritten": ["1. Carbohydrates", "2. parallel", "3. The folded towel", "4. They grow, breathe, need", "food and reproduce.", "..."],
         "wrong": [3, 5], "expect": "3 is wrong: ...; 5 misses ..."},
  "hi": {...}
}
```
- `questions`: 4-6 ids of this pack's learn steps (`l6…`) or questions (`q6…`); the app makes the practice set from them
  in this order (numbered 1..n). `handwritten`: what a child wrote on paper, each answer starting with its number
  ("1. …"), longer answers carried on to the next lines; lines at most 34 characters; an mcq answer is one option's
  exact text. `wrong`: the 1-2 question numbers that lose marks (a wrong option, a missing key point or a wrong
  final number); the checker simulates the marking and they must match. The builder draws it as `sheet_<lang>.jpg`.
