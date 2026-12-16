# Review: Class 6 Science Q&A (`edtech/qa/class6/science.jsonl`)

What ran: `check_qa.py edtech/qa/class6/science.jsonl --full` gives **928 rows, 0 errors, 0 warnings**
(eval overlap and copy guard included; about 55 s). `python -m anulm.data.licences check` gives
**928 rows, 0 problems**. All class 6 files checked together (`edtech/qa/class6/*.jsonl`, 5888 rows at the
time) also give 0 errors and 0 warnings, so there are no near duplicates across subjects.

## What it is

Original study questions and tutor answers for CBSE Class 6 science (NCERT *Curiosity*, 2024-25 book),
written by us (Claude, for AnuLM) in our own words from the topic list in `edtech/syllabus/cbse_class6.json`.
No book text, guide book or website was read or used; facts are general science knowledge. Every row has
`src` `anulm_written`, `class` 6 and `subject` `science`. The row format is in `edtech/qa/QA_SPEC.md`.

All 58 topics in the 12 chapters have 8 rows per topic per language, one of each kind:
- `concept` (difficulty 1)
- `mcq` (1-2), 3 options each
- `fill` (1)
- `short` (1-2); for 4 measurement topics a `numeric` row with calculator steps takes this slot
  (sci.05.02 lengths, sci.07.03 thermometer scale, sci.07.05 max/min temperature, sci.11.02 water saved)
- `explain` (2)
- `misconception` (2)
- `real_life`, set in India (2): matka, sattu, chhath, mid-day meal, kabadiwala, rahat, aahar-pine, tanka,
  salt pans, Lonar Lake, solar pumps, monsoon wells, mandi and kitchen scenes
- `hots` (3): fair-test plans, predictions, "is it alive?", multi-step separations

Board: `both` for the 55 topics that a Cambridge Stage 7 science topic maps to in `cambridge_stage7.json`
(880 rows); `cbse` for the 3 topics with no mapping: sci.03.01 food across regions, sci.07.01 touch misleads,
sci.11.02 water as a resource (48 rows). The board is set by `src_science/assemble.py` from that map.

The Hindi rows were written separately, not translated line by line; most use different examples and names.

## Counts

| chapter | title | topics | hi | en | all |
|---|---|---|---|---|---|
| 1 | The Wonderful World of Science | 4 | 32 | 32 | 64 |
| 2 | Diversity in the Living World | 5 | 40 | 40 | 80 |
| 3 | Mindful Eating | 5 | 40 | 40 | 80 |
| 4 | Exploring Magnets | 5 | 40 | 40 | 80 |
| 5 | Measurement of Length and Motion | 5 | 40 | 40 | 80 |
| 6 | Materials Around Us | 5 | 40 | 40 | 80 |
| 7 | Temperature and its Measurement | 5 | 40 | 40 | 80 |
| 8 | A Journey through States of Water | 5 | 40 | 40 | 80 |
| 9 | Methods of Separation in Everyday Life | 5 | 40 | 40 | 80 |
| 10 | Living Creatures | 4 | 32 | 32 | 64 |
| 11 | Nature's Treasures | 5 | 40 | 40 | 80 |
| 12 | Beyond Earth | 5 | 40 | 40 | 80 |
| | **total** | **58** | **464** | **464** | **928** |

| kind | hi | en | all |
|---|---|---|---|
| concept, explain, fill, hots, mcq, misconception, real_life | 58 each | 58 each | 116 each |
| short | 54 | 54 | 108 |
| numeric | 4 | 4 | 8 |

- Difficulty: 337 rows at 1, 475 at 2, 116 at 3 (every topic and language has all three).
- 30 rows use calculator steps `<<expr=value>>` (unit changes, temperature differences, water saved,
  thermometer divisions, the Halley's comet year); all are recomputed by the checker.
- MCQ key position: the right option is moved by `assemble.py` to a position chosen from a hash of the row id,
  so keys are spread 47 / 36 / 33 over positions 1 / 2 / 3.

## Ten samples

1. `sci6_en_03_03_08` (hots, 3) - Q: Using only a few drops of iodine (with your teacher) and some paper, plan how to find out which of these has starch, which has fat and which has neither: groundnut, a slice of raw potato, a piece of cucumber.
   A: First do the paper test ... The groundnut will leave a lasting oily patch, so it has fat. Next, with the teacher, put a drop of dilute iodine on each food. The potato will turn blue-black ... Do not eat any food after testing.
2. `sci6_hi_04_01_06` (misconception, 2) - Q: प्रिया कहती है कि चमकीली चीज़ें ही चुंबक से चिपकती हैं। क्या यह सही है?
   A: नहीं। चमक से यह तय नहीं होता कि चीज़ चुंबकीय है या नहीं। चाँदी की पायल या एल्युमिनियम की पन्नी चमकीली होकर भी चुंबक से नहीं चिपकतीं, जबकि जंग लगी फीकी लोहे की कील चिपक जाती है। ...
3. `sci6_en_05_02_06` (misconception, 2) - Q: Asha converts 3 km to metres and writes 300 m. What is her mistake?
   A: She multiplied by 100, as if converting metres to centimetres. One kilometre has 1000 metres, not 100. So 3 km is <<3 × 1000=3000>> metres. A quick check: 300 m is less than a third of a kilometre ...
4. `sci6_hi_07_03_04` (numeric, 2) - Q: डॉक्टरी तापमापी पर 36 °C और 37 °C के बीच 10 छोटे खाने हैं। पारा 36 के आगे 8वें खाने पर है। ताप कितना है?
   A: ... हर खाना <<1 ÷ 10=0.1>> डिग्री का है। 8 खाने यानी <<8 × 0.1=0.8>> डिग्री। ताप है <<36 + 0.8=36.8>> °C, जो सामान्य ताप के आस-पास है।
5. `sci6_en_08_02_06` (misconception, 2) - Q: Meera sees drops on the outside of a cold water bottle taken out of the fridge and says the bottle is leaking. How can she check whether she is right?
   A: She can fill the same bottle with water at room temperature and dry the outside; if it were leaking, drops would appear anyway. They will not, because the drops on the cold bottle come from water vapour in the air ...
6. `sci6_hi_09_03_06` (misconception, 2) - Q: रीता ने मटमैले पानी को कपड़े से छाना और पानी साफ़ दिखने लगा। वह कहती है कि अब यह पीने के लिए पूरी तरह सुरक्षित है। उसकी गलती बताइए।
   A: ... बीमारी फैलाने वाले रोगाणु बहुत छोटे होते हैं और कपड़े से निकल जाते हैं। ... पीने से पहले पानी को कुछ मिनट उबालना चाहिए या सही फ़िल्टर या स्वास्थ्य कर्मी की दी क्लोरीन गोली का उपयोग करना चाहिए।
7. `sci6_en_10_03_06` (misconception, 2) - Q: Asha thinks seeds must be planted in soil to germinate. How can she check this?
   A: She can place a few moong seeds on wet cotton in a plate ... In a day or two the seeds will sprout, even without any soil. ... germination itself needs water, air and warmth.
8. `sci6_hi_02_05_07` (real_life, 2) - Q: राजस्थान का बिश्नोई समुदाय पेड़ों और काले हिरण की रक्षा के लिए जाना जाता है। ऐसी परंपराएँ जैव विविधता के लिए क्यों ज़रूरी हैं?
   A: बिश्नोई लोग खेजड़ी जैसे पेड़ नहीं काटते और जंगली जानवरों का शिकार नहीं होने देते। उनकी वजह से उनके इलाके में काले हिरण, चिंकारा और कई पक्षी सुरक्षित रहते हैं। ...
9. `sci6_en_12_05_04` (short, 2) - Q: What did India achieve with Chandrayaan-3 in August 2023?
   A: Its lander made a soft, safe landing on the Moon near its south pole, the first mission to land in that region. India became the fourth country to soft-land on the Moon.
10. `sci6_hi_11_02_04` (numeric, 2, board cbse) - Q: एक परिवार रोज़ 5 बाल्टी पानी बचाने लगा। हर बाल्टी में 15 लीटर पानी आता है। एक हफ़्ते में कितना पानी बचेगा?
   A: रोज़ की बचत: <<5 × 15=75>> लीटर। एक हफ़्ते में 7 दिन होते हैं: <<75 × 7=525>> लीटर। इसलिए परिवार एक हफ़्ते में 525 लीटर पानी बचाएगा।

## What was checked

1. **By the checker**: schema, ids, topic ids and chapters against the syllabus, board against the Cambridge
   map, language share (hi rows mostly Devanagari, en rows none), lengths, `fill` blanks, MCQ options distinct
   and the answer starting with exactly one option, every calculator step and plain `a op b = c` chain,
   exact and near duplicates (also across all class 6 subjects), the licence manifest and private-eval hashes,
   no 8-word run shared with any eval/test set (38,526 strings from 47 files), and no 12-word run shared with
   text under `data/edtech/open/` (about 8,200 files; 0 hits, CC or non-CC).
2. **By hand, like a teacher**: every row was re-read once while writing each chapter, and a random 10%
   (93 rows, seed 6) was read again at the end for facts, Class 6 level, language, kindness and safety.
3. **Facts** were checked against my own knowledge, kept to standard textbook-level science, and hedged where
   the true answer is "usually" (tap root goes with net venation; groundnut may show faint starch; rubber
   erasers usually sink; tulsi called a herb in some books, a small shrub in others).
4. **Safety**: 71 answers send the child to a teacher, adult, doctor or health worker where it matters. Iodine
   and protein tests are teacher-only and the tested food is never eaten; mercury spills are left to an adult
   and not touched; no looking at the Sun, even in an eclipse; small magnets kept from toddlers; boiling,
   heating ghee, cutting bottles and electrical work are done by an adult; filtered or clear-looking water is
   not called safe to drink without boiling or proper purification; snakes are avoided, not handled or killed.
   No experiment uses fire, strong chemicals at home, or electricity from the mains.
5. **MCQ giveaways**: a script compared option lengths and key positions (see fixes).

## Fixes made during review

- **MCQ key was nearly always the middle option** (98 of 116), because I wrote the right answer second. The
  assembler now places the right option by a hash of the row id; keys are now 47 / 36 / 33 by position.
- **Right option was much the longest** in 18 MCQs (a test-wise child could guess it). Distractors were
  lengthened to similar size (and in one case the right option shortened); where an answer quoted a changed
  distractor, the answer was reworded. Now the right option is the strictly longest in 40 of 116, about the
  one-in-three you would get by chance.
- One English concept question ("What is a hypothesis?") was word-for-word a question in an eval set; it
  was reworded to a longer, different question.
- Unit facts written as equations ("5 सेंटीमीटर = ...") rewritten in words.
- Wording made safer or more exact: Diwali "new moon night of Kartik" changed to "a new moon night" (months
  are counted differently in different calendars); "the oldest use of solar energy" to "a very old use";
  the black-cat superstition answer no longer claims a result before the test is done; "Bishnoi tradition
  works better than the law" softened; "water leaving drying clothes" made "moisture"; the new moon
  explanation in Hindi made clearer.

## Doubts and known limits

- **Topic list**: rows follow `cbse_class6.json`, which was built from third-party chapter listings, not the
  NCERT PDF. If a topic there is off, rows may stress a slightly different point than the book.
- **sci.12.05 India in space** is marked `verify` in the syllabus. I kept to well-known facts I am sure of:
  Aryabhata (1975), ISRO (1969), Chandrayaan-3 landing near the south pole on 23 August 2023 and National
  Space Day, India as the fourth country to soft-land on the Moon, Mangalyaan reaching Mars orbit on the first
  attempt (2014), NavIC, weather and cyclone warnings. No future mission dates.
- Some numbers are rounded the way school books round them: air about 78% nitrogen and 21% oxygen, about
  97% of Earth's water salty, normal body temperature about 37 °C, clinical range 35-42 °C, lab thermometer
  -10 to 110 °C, Moon cycle about 29.5 days, Halley's comet about every 75-76 years (next around 2061).
- The `hots` row on Halley's comet assumes the year 2026 for the child's age; it says so in the question.
- Science `steps` are not used; only 8 `numeric` rows. More numeric rows (measurement, temperature) would help.
- Experiments are described in words; there are no figures.
- Bihar Board Class 6 uses its own science book; topics overlap well (food, materials, separation, living
  things, magnets, measurement, water), so the rows should still serve Bihar students.
- One author wrote everything, so the style is uniform. A science teacher or the data-reviewer agent should
  read a sample before training.

Rebuild: the rows are hand-written in `edtech/qa/class6/src_science/chNN.py`;
`python -X utf8 edtech/qa/class6/src_science/assemble.py` writes the JSONL, then re-check with
`python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/science.jsonl --full`.
