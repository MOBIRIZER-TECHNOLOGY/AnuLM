# Original study Q&A rows (AnuLM tutor training data)

Rows of questions and teaching answers that **we write ourselves**, one file per class and subject:
`edtech/qa/class6/<subject>.jsonl` (`maths`, `science`, `social`, `english`, `hindi`). They are small, our own
work, and are committed. The model for every subject is `class6/maths.jsonl` with its review
`REVIEW_class6_maths.md`. Check every file with `check_qa.py` (0 errors) before committing.

## Licence (hard rule)

- `"src": "anulm_written"` on every row. Everything is our own writing.
- NCERT, Bihar Board, UP Board and Cambridge books, papers and frameworks are all rights reserved: never copy,
  translate or closely paraphrase their sentences, exercises, examples, stories or poems. Do not reuse a book
  exercise with new numbers. Chapter and topic *names* and general facts are fine; the sentences are ours.
- No text from guide books, "NCERT solutions" sites or other websites. Language subjects: ask about a story or
  poem in your own words (what happens, why, what it teaches); never quote more than a 3-4 word phrase of it.
- Never look at the eval sets to write rows (`data/edtech/eval_private/`, every set listed in `CLAUDE.md`).
  The checker refuses overlaps, but do not write near them either.

## Topics

Every row belongs to one topic of `edtech/syllabus/cbse_class6.json` (`topic_id` like `mat.06.04`;
`chapter_no` = its chapter; skill strands of the language books are chapters 101+). A Cambridge-only topic
(`edtech/syllabus/cambridge_stage7.json`, `cbse: "extra"`) uses its `cam7.*` id, `chapter_no: 0` and
`board: "cambridge"`. If a topic has `"verify": true`, check the fact yourself before writing on it.

## Row format (one JSON object per line, UTF-8, LF)

```json
{"id": "mat6_en_06_04_03", "subject": "maths", "class": 6, "chapter_no": 6, "topic_id": "mat.06.04",
 "lang": "en", "kind": "worked", "difficulty": 2, "board": "both",
 "question": "A classroom floor is 8 m long and 6 m wide. How many square tiles of side 1 m cover it?",
 "answer": "Each tile covers 1 square metre, so we need as many tiles as the floor's area. Area = length × breadth = <<8 × 6=48>> square metres. So 48 tiles cover the floor.",
 "steps": ["Area = 8 × 6", "= 48 square metres", "Tiles needed = 48"],
 "src": "anulm_written"}
```

| field | rule |
|---|---|
| `id` | `<code>6_<lang>_<chapter 2 digits>_<topic 2 digits>_<n 2 digits>`, e.g. `mat6_hi_07_04_05` (code `mat sci sst eng hin`; chapters 101+ keep 3 digits; a Cambridge-only row uses `cam_<last part of its id>`, e.g. `mat6_en_cam_n7_01`). Unique. |
| `subject` | `maths`, `science`, `social`, `english` or `hindi`; same as the topic's subject. |
| `class` | `6` |
| `chapter_no`, `topic_id` | as above; the topic must be in that chapter. |
| `lang` | `hi` or `en`: the language the child asks and is answered in. |
| `kind` | one of the kinds below. |
| `difficulty` | 1 (recall, one step), 2 (two or three steps, apply), 3 (reasoning, multi-step, unfamiliar). |
| `board` | `cbse`, `both` (the topic is in Class 6 CBSE and a Cambridge Stage 7 topic maps to it) or `cambridge` (Cambridge-only topic). |
| `options` | `mcq` only: 3 or 4 distinct short options. The answer **starts with the correct option exactly as written**, then explains why (and why a tempting wrong option is wrong). |
| `steps` | maths `worked` rows (required) and optional elsewhere: the lines a child writes in the copy, e.g. `"2 × (15 + 9)"`, `"= 2 × 24"`, `"= 48 cm"`. Plain text, no `<<>>`. |
| `src` | `anulm_written` |

No other fields.

### Kinds

| kind | what it is |
|---|---|
| `explain` | "Explain / why does ..." - a short teaching explanation |
| `concept` | definition or idea in a child's words, with one small example |
| `mcq` | multiple choice (`options`) |
| `fill` | fill in the blank: the question has `____` exactly once |
| `short` | one- or two-sentence answer |
| `long` | 4-8 sentence answer (describe, compare, give reasons) |
| `numeric` | a calculation with one numeric answer |
| `worked` | a fully worked example: steps a child can copy (`steps` required in maths) |
| `misconception` | a common mistake: show it, say why it is wrong, give the right way |
| `real_life` | the idea in Indian daily life: rupees, cricket, farms, markets, festivals, trains, cooking |
| `hots` | higher-order thinking: puzzle, "is it always true?", find the error, make your own example |

Mix per topic and language, **8-12 rows**: at least one `real_life` and one `misconception`; maths topics
also at least one `worked` and one `numeric`; at least one row of each difficulty 1, 2 and 3 where it fits.

## How an answer teaches (tutor voice)

- Talk to the child: one or two short sentences of explanation (the idea or the rule), then the answer.
  Simple words for an 11-12 year old. No "As per NCERT", no headings, no markdown, no emojis.
- The question must be answerable on its own: give all numbers and facts needed.
- End with the result plainly ("So the perimeter is 48 cm.", "इसलिए उत्तर 3/4 है।").
- **Maths**: every piece of arithmetic is a calculator step, written as in `experiments/reasoning/build_calc_train.py`
  and `anulm/inference/calc_steps.py`: `<<expression=result>>`, e.g. `<<2 × (15 + 9)=48>>`. The expression may use
  digits, `+ - × ÷ * / ( )` and `.`, plus the comparison form `<<-3 > -5=yes>>`. The result is exactly what the
  calculator prints (`48`, `0.75`, `-5`, `yes`). Then say the result in words around it. `numeric` and
  `worked` maths rows must have at least one step. For fractions keep the fraction form in the text and do the
  numerator and denominator arithmetic in steps (`3/4 = <<3 × 2=6>>/<<4 × 2=8>>`), since the calculator
  prints decimals.
- Plain `a op b = c` written in the text or `steps` is also recomputed by the checker, so it must be right.
  Mixed numbers written `2 3/4` are read as 2 + 3/4 there; negatives may be written `−5` (the checker reads
  `−` as minus); inside `<<>>` write `-5` or `(-5)`, e.g. `<<4 - (-6)=10>>`.
  Write unit facts in words ("1 m is 100 cm"), not as `1 = 100`. When a question or a `misconception`
  answer shows a child's wrong working, write it without `=` ("she wrote 2 × 3, that is 6, for 2 cubed").
- Hindi rows: natural Hindi in Devanagari, the words a Hindi-medium school uses (परिमाप, क्षेत्रफल, भिन्न,
  अंश, हर); add the English term in brackets once where it helps (परिमाप (perimeter)). Digits 0-9 and
  symbols as in English rows. Use `।` at sentence ends. Not a word-by-word translation of the English row:
  the Hindi and English sets may use different questions.
- English subject: `hi` rows explain English in Hindi, so the English words and sentences being taught stay
  in English inside Hindi sentences. Hindi subject: `en` rows explain Hindi in English with Hindi examples.
- Use Indian names, places, money (rupees, ₹) and contexts. No real living people. Mix boys' and girls' names.
- Facts must be right. If unsure, leave the row out.

## Length

question 15-500 characters; answer 20-700 characters (`worked`, `long`, `hots`: up to 1200); at most 12
steps of at most 120 characters.

## Checks (`edtech/qa/check_qa.py`)

```
python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/maths.jsonl --full      # one subject, full coverage
python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/*.jsonl                 # all subjects together
python -X utf8 -m anulm.data.licences check edtech/qa/class6/maths.jsonl
```

Errors (exit 1): schema and field values; id format and uniqueness; subject, chapter and topic exist and
match; board allowed for the topic; language (hi rows at least 60% Devanagari letters, 15% for the English
subject; en rows at most 2% Devanagari letters, except the Hindi subject); Devanagari digits in maths; lengths;
`fill` has one `____`; `mcq` options valid and the answer starts with exactly one of them; every
`<<expr=value>>` recomputed (`calc_steps.evaluate`), and every plain `a op b = c` chain in answers and steps;
maths `numeric`/`worked` rows have a step and `worked` rows have `steps`; exact duplicate questions and near
duplicates (same language, similarity >= 0.9) across all files given; the licence manifest and private-eval
hashes (`anulm.data.licences.check_rows`); overlap with every eval/test set in `CLAUDE.md` plus
`data/edtech/eval_private/` (an exact question match, or any 8-word run shared by the question or answer);
any 12-word run shared with text under `data/edtech/open/<folder>/` whose source is not CC licensed or not
known (NCERT copy guard; the folder's licence comes from `edtech/licences.json`, by source id or the avoid
list). A word run counts only if at least 3 of its words have letters (runs of plain numbers do not).

With `--full`, also errors: a topic of the subject with fewer than 8 rows in a language, or missing a
required kind. Warnings (do not fail): questions that are the same template with only the numbers changed;
a topic without all three difficulties; a 12-word run shared with CC-licensed text under `data/edtech/open/`
(still not our own words: rewrite it).

The checker prints counts by chapter, kind, language and difficulty; paste them into the review.

## Review (`edtech/qa/REVIEW_class6_<subject>.md`)

Counts (chapter, kind, language, difficulty), the check results, 10 sample rows, what you checked (every
number recomputed for maths; facts against your own knowledge for the others), what was fixed, and anything
uncertain. Commit the jsonl and the review together.
