# Review: Class 6 Science demo pack (`class6_science`)

Files: `chunks.jsonl`, `questions.jsonl`, `demo.json` (this folder). Spec: `../CLASS6_DEMO_SPEC.md`.

## Counts

- Chunks: 24 (12 topics × `en` + `hi`), each text 200-550 characters, 4-10 search keys.
- Questions: 16 (8 `en`, 8 `hi`, same questions in both languages), 2-4 key points each, `marks` = points.
- `class6_check.py science`: 0 problems.

## Topics (chapter: topic)

| ch | chapter (Curiosity) | topic | question |
|---|---|---|---|
| 2 | Diversity in the Living World | Roots and leaf veins (taproot/fibrous, reticulate/parallel) | - |
| 3 | Mindful Eating | Nutrients in food | q_01 |
| 3 | Mindful Eating | Balanced diet and deficiency diseases | - |
| 4 | Exploring Magnets | Poles of a magnet | q_03, page scan |
| 5 | Measurement of Length and Motion | Units of length (m, cm, mm, km; reading a scale) | - |
| 7 | Temperature and its Measurement | Clinical vs laboratory thermometer | q_02 (copy check en) |
| 8 | A Journey through States of Water | Evaporation (and the three states) | q_04 |
| 9 | Methods of Separation in Everyday Life | Handpicking, sieving, winnowing, filtration | - |
| 9 | Methods of Separation in Everyday Life | Separating sand and salt | q_05 (copy check hi) |
| 10 | Living Creatures | Features of living things | q_06 |
| 11 | Nature's Treasures | Renewable and non-renewable resources | q_07 |
| 12 | Beyond Earth | The Sun, planets and the Moon | q_08, voice |

## Demo

- Page scan (both languages): Chapter 4, magnets, 12 lines; the two `ask` questions (direction of a freely
  hanging magnet; two north poles facing) are answered by lines 5-6 and 9.
- Copy check `en` (q6sci_en_02, thermometers): the child writes the body use and the 35-42 °C range but
  not the kink. Expected 2/3.
- Copy check `hi` (q6sci_hi_05, रेत और नमक): the child dissolves and filters but forgets to evaporate the
  salty water. Expected 2/3.
- Voice: "how many planets go around the sun" / "सूरज के चारों ओर कितने ग्रह घूमते हैं" (chunk c6sci_*_12_01).

## How facts were checked

All facts are standard Class 6 science, written from general knowledge and checked against each other line by
line (no book or website was opened or copied): normal body temperature about 37 °C; clinical thermometer
35-42 °C with a kink; laboratory thermometer about -10 to 110 °C; evaporation happens at any temperature and is faster with heat,
wind and a larger surface; SI unit of length is the metre, 1 m = 100 cm, 1 cm = 10 mm, 1 km = 1000 m
(15 cm = 150 mm); like poles repel, unlike attract, a freely suspended magnet rests north-south; magnets
attract iron, nickel, cobalt; reticulate venation goes with taproots and parallel venation with fibrous roots
(hibiscus, mango vs grass, wheat); vitamin C - scurvy, iron - anaemia, iodine - goitre; eight planets in
order, Mercury nearest, Jupiter largest, the Moon reflects sunlight; coal, petroleum and natural gas are
non-renewable. The Hindi and English rows of each topic were compared to make sure they state the same facts.
`answer_text` of every question contains all its points (checker), and the copy-check lines were run through
the same point matcher: exactly the intended point is missing.

## Licence

Everything here is our own writing (`"src": "anulm_written"`). Only chapter names and general facts come
from the syllabus; no NCERT (or other) text, exercise or example was copied, translated or paraphrased.

## Unsure

- Hindi chapter names are our own renderings; the official Hindi edition (जिज्ञासा) may word them differently.
- Hindi science terms follow common Hindi-medium usage (मूसला/झकड़ा जड़, जालिकावत शिराविन्यास, चालना, फटकना,
  निस्यंदन, अभावजन्य रोग, रूक्षांश); "मोड़ (किंक)" for the thermometer kink is a plain-word choice.
- "Taproot with reticulate veins, fibrous roots with parallel veins" is the usual rule, with exceptions
  that Class 6 does not cover; the text says "usually".
- Clinical thermometers are now mostly digital; the kink applies to the mercury type, which the chunk describes.
- Keyword point-matching cannot judge sense: q_06 (four features of living things) accepts only grow,
  breathe, food and reproduce, so a child who writes "respond" or "excrete" loses that mark.

## Learn steps (`learn.jsonl`, added 2026-12-16)

- 86 steps: 43 `en` + 43 `hi`, the same lesson in both languages, for all 10 chapters that have chunks
  (2, 3, 4, 5, 7, 8, 9, 10, 11, 12). 4 steps a chapter; 5 for chapters 3 and 9 (two chunks each) and 10.
  Types: 46 mcq, 20 blank, 20 short. Every chapter and language has an mcq and a blank or short. Bits are
  at most 158 characters.
- Each step is based on one chunk of its chapter, and goes from naming a fact to using it (e.g. ch 5: SI unit ->
  6 cm in mm -> best unit for towns -> length on a scale whose zero end is broken; ch 2: net veins -> parallel
  veins -> taproot -> "wheat has parallel veins, so which root?").
- `class6_check.py science`: 0 problems.
- What I checked beyond the checker (small script, not committed): no hint passes its own `accept` (two did and
  were reworded); every `explain` contains the answer; no `short` question already contains its accepted answer
  (the towel question did, so it is now an mcq); a list of typical wrong typed answers (renewable, attract,
  taproot, clinical, Venus, 600 mm, 9 cm, ...) is rejected.
- Facts are the same as the chunks (see "How facts were checked" above), plus "over a thousand Earths fit
  inside Jupiter" (about 1300 by volume). Hindi was read again for natural wording; Hindi `accept` groups
  include the English term and a Hinglish spelling where children use one (protein, fibrous/jhakda, budh).

Doubtful / known limits:
- `l6sci_hi_11_3` (blank, answer अनवीकरणीय): the app's fuzzy match (one letter may differ in words of 5+
  letters) also accepts the opposite word नवीकरणीय. The English row is safe ("non renewable" needs both words).
  This needs a fix in the matcher (PointCheck.kt / class6_check.py, not my files), e.g. no fuzzy match
  when the difference is a leading अ / "non" / "un".
- Typed answers that negate the right word still pass in general (keyword matching); avoided where I could by
  asking for the term that carries the negation (non-renewable) or by using mcq.
- `l6sci_*_10_2` accepts "droop"/सिकुड़ as well as "close"/बंद for the touch-me-not; the leaflets fold and
  the leaf droops, so both are fair for Class 6.
