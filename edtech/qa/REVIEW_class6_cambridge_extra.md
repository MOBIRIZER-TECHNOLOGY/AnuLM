# Review: Class 6 Cambridge-only Q&A (`edtech/qa/class6/cambridge_extra.jsonl`)

What ran: `check_qa.py edtech/qa/class6/cambridge_extra.jsonl` gives **320 rows, 0 errors**, with the eval
overlap and copy guard included (320 rows against 38,526 strings from 47 eval/test files; copy guard over
7,960 files under `data/edtech/open`, about 45 s). `python -m anulm.data.licences check` gives
**320 rows, 0 problems**. Run together with every other `class6/*.jsonl` file (`--no-eval`), none of these
rows is an exact or near duplicate of a row in another subject file, and none of them gets a same-template
warning.

## What it is

These are original study questions and tutor answers for the 20 Cambridge Lower Secondary Stage 7 topics that
`edtech/syllabus/cambridge_stage7.json` marks `cbse: "extra"`, meaning CBSE Class 6 does not teach them.
They cover maths, science and English. We (Claude, for AnuLM) wrote every row ourselves. Only the topic names
come from the syllabus file. No Cambridge framework, textbook or past-paper text was read or used. Every row
has `src` `anulm_written`, `class` 6, `chapter_no` 0, `board` `cambridge` and its `cam7.*` topic id. Ids look
like `mat6_en_cam_n2_01` (QA_SPEC.md).

Every topic has 8 rows in each language, one of each kind:
- maths: `concept`, `mcq`, `fill`, `numeric`, `worked` (with `steps`), `misconception`, `real_life`, `hots`
  (the same mix as `maths.jsonl`)
- science: `concept`, `mcq`, `fill`, `explain`, `long`, `misconception`, `real_life`, `hots`. In p1 (forces),
  the English `long` row is a `numeric` row instead: rice of 6 kg weighs about 60 N on Earth and about 10 N on
  the Moon.
- English: `concept`, `mcq`, `fill`, `short`, `long`, `misconception`, `real_life`, `hots`

Each topic and language has difficulty 1 (concept, mcq, fill), 2 (the middle kinds) and 3 (hots).
The Hindi rows were written separately, not translated line by line, and most use different numbers and
settings from the English rows. The English-subject Hindi rows explain in Hindi and keep the English phrases
being taught in English.

## Counts

| subject | topic | name (from the syllabus) | hi | en |
|---|---|---|---|---|
| maths | cam7.mat.n2 | Multiplying and dividing integers | 8 | 8 |
| maths | cam7.mat.n6 | Order of operations with brackets | 8 | 8 |
| maths | cam7.mat.n7 | Decimals: the four operations | 8 | 8 |
| maths | cam7.mat.n9 | Fractions, decimals and percentages as the same amount | 8 | 8 |
| maths | cam7.mat.n10 | Ratio and direct proportion | 8 | 8 |
| maths | cam7.mat.a1 | Letters for unknowns; expressions; substitution | 8 | 8 |
| maths | cam7.mat.a2 | Simple linear equations and formulae | 8 | 8 |
| maths | cam7.mat.a4 | Function machines; coordinates and straight-line graphs | 8 | 8 |
| maths | cam7.mat.g7 | 3D shapes, nets, surface area and volume of cuboids (verify) | 8 | 8 |
| maths | cam7.mat.g9 | Coordinates and transformations | 8 | 8 |
| maths | cam7.mat.s3 | Averages: mode, median, mean and range | 8 | 8 |
| maths | cam7.mat.s4 | Probability: the 0 to 1 scale | 8 | 8 |
| science | cam7.sci.b2 | Plant and animal cells | 8 | 8 |
| science | cam7.sci.b3 | Specialised cells; cells, tissues, organs, systems | 8 | 8 |
| science | cam7.sci.b5 | Microorganisms: helpful and harmful; decay | 8 | 8 |
| science | cam7.sci.c6 | Acids, alkalis and indicators (verify) | 8 | 8 |
| science | cam7.sci.p1 | Forces: gravity, mass and weight, friction, air resistance | 8 | 8 |
| science | cam7.sci.p4 | Simple electric circuits (verify) | 8 | 8 |
| english | cam7.eng.s2 | Group discussion and listening to others | 8 | 8 |
| english | cam7.eng.s3 | Drama and role play | 8 | 8 |
| | | **total, 20 of 20 topics** | **160** | **160** |

By subject: maths 192, science 96, English 32. All rows are in chapter 0, and every row's board is `cambridge`.

| kind | hi | en | all |
|---|---|---|---|
| concept | 20 | 20 | 40 |
| mcq | 20 | 20 | 40 |
| fill | 20 | 20 | 40 |
| misconception | 20 | 20 | 40 |
| real_life | 20 | 20 | 40 |
| hots | 20 | 20 | 40 |
| numeric | 12 | 13 | 25 |
| worked | 12 | 12 | 24 |
| long | 8 | 7 | 15 |
| explain | 6 | 6 | 12 |
| short | 2 | 2 | 4 |

| difficulty | hi | en | all |
|---|---|---|---|
| 1 | 60 | 60 | 120 |
| 2 | 80 | 80 | 160 |
| 3 | 20 | 20 | 40 |

## Ten samples

1. `mat6_en_cam_n2_08` (hots, 3)
   - Q: Without multiplying, decide whether (−1) × (−2) × (−3) × (−4) × (−5) is positive or negative. Then find its value.
   - A: Every pair of negative signs makes a positive. Here there are 5 negative numbers: two pairs and one left over, so the product is negative. The size is <<1 × 2 × 3 × 4 × 5=120>>, so the product is −120. ...
2. `mat6_hi_cam_n6_06` (misconception, 2)
   - Q: रीना ने 24 ÷ 4 × 2 में पहले 4 × 2 किया और 24 ÷ 8 से उत्तर 3 लिखा, क्योंकि उसे लगा गुणा हमेशा भाग से पहले होता है। सही उत्तर क्या है?
   - A: गुणा और भाग का दर्जा बराबर है; इनमें जो बाईं ओर पहले आए, वही पहले होता है। यहाँ भाग पहले है: <<24 ÷ 4=6>>, फिर <<6 × 2=12>>। इसलिए सही उत्तर 12 है, 3 नहीं।
3. `mat6_en_cam_n9_08` (hots, 3)
   - Q: Meena scored 17 out of 20 in a Hindi test and 21 out of 25 in a maths test. In which test did she do better? Use percentages.
   - A: To compare fairly, change each score to 'out of 100'. Hindi: <<17 ÷ 20 × 100=85>>%. Maths: <<21 ÷ 25 × 100=84>>%. So she did slightly better in Hindi, 85% against 84%, even though she got more marks in maths. ...
4. `mat6_en_cam_n10_06` (misconception, 2)
   - Q: A nimbu pani recipe uses 2 cups of water for 1 lemon. Tara wants to use 3 lemons, so she adds 2 more cups and uses 4 cups of water. What is wrong?
   - A: Tara added the same amount instead of multiplying. In a ratio, both parts must be multiplied by the same number. ... <<2 × 3=6>> cups. With only 4 cups the drink would be too sour.
5. `mat6_hi_cam_a2_08` (hots, 3)
   - Q: पिता की उम्र बेटे की उम्र के तीन गुने से 4 साल ज़्यादा है। पिता 40 साल के हैं। बेटे की उम्र निकालिए और सोचिए कि क्या उत्तर ठीक लगता है।
   - A: बेटे की उम्र a साल मानिए। तब पिता की उम्र 3a + 4 है, इसलिए 3a + 4 = 40। दोनों पक्षों से 4 घटाइए: <<40 - 4=36>>, यानी 3a = 36। फिर <<36 ÷ 3=12>> ... जाँच: <<3 × 12 + 4=40>>। ...
6. `mat6_en_cam_g7_06` (misconception, 2)
   - Q: Raju says a box 10 cm by 2 cm by 3 cm and a box 5 cm by 4 cm by 3 cm hold the same amount, so they must need the same amount of cardboard. Is he right?
   - A: The volumes are equal: <<10 × 2 × 3=60>> and <<5 × 4 × 3=60>> cm³. But cardboard covers the outside ... <<2 × (10 × 2 + 10 × 3 + 2 × 3)=112>> cm² ... <<2 × (5 × 4 + 5 × 3 + 4 × 3)=94>> cm². ...
7. `mat6_hi_cam_s3_05` (worked, 2)
   - Q: छह बच्चों की लंबाई सेमी में है: 140, 152, 138, 145, 150, 143। माध्यिका निकालिए।
   - A: पहले क्रम में लगाइए: 138, 140, 143, 145, 150, 152। मान 6 हैं, यानी सम संख्या, इसलिए बीच में दो मान हैं ... <<(143 + 145) ÷ 2=144>>। इसलिए माध्यिका 144 सेमी है।
8. `sci6_en_cam_b3_08` (hots, 3)
   - Q: Some cells lining the windpipe have tiny hairs called cilia, and other cells nearby make sticky mucus. Suggest how these two kinds of cell work together to keep the lungs clean.
   - A: The mucus-making cells cover the inside of the windpipe with sticky mucus, which traps dust and germs ... The ciliated cells beat their tiny hairs together, pushing the mucus up towards the throat ...
9. `sci6_hi_cam_c6_07` (real_life, 2)
   - Q: किसान कभी-कभी खेत की मिट्टी में चूना क्यों मिलाते हैं?
   - A: कुछ खेतों की मिट्टी ज़्यादा अम्लीय हो जाती है ... चूना एक क्षारीय पदार्थ है। मिट्टी में मिलाने पर यह अतिरिक्त अम्ल को उदासीन कर देता है ...
10. `eng6_hi_cam_s2_08` (hots, 3)
   - Q: चर्चा में एक साथी बार-बार दूसरों की बात काट रहा है। आप उसे नाराज़ किए बिना कैसे रोकेंगे? English में आप क्या कहेंगे?
   - A: पहले शांत और विनम्र रहिए। आप कह सकते हैं: 'Let's give Anu a chance to finish, and then we'll hear your point.' ...

## What was checked

1. **Arithmetic.** The checker recomputes every maths `<<expr=value>>` step, plus the few steps in science rows,
   with `calc_steps.evaluate`. It also recomputes every plain `a op b = c` chain in answers and `steps`.
   Every `numeric` and `worked` maths row has a step, and every `worked` row has `steps`. Children's wrong
   working is written without `=`, and unit facts are written in words. No step puts a letter in the
   calculator; algebra substitutions are written with numbers only (`<<3 × 4 + 2 × 5=22>>`).
2. **Final answers.** A script listed every number in the last sentence of the maths answers that was neither a
   calculator result, a number in a step, nor a number in the question. I read all 37 rows it listed. All are
   right: they are wrong-option explanations in MCQs (for example 48 for 20 − 4 × 3 done left to right), unit
   changes (0.9 m is 90 cm), simplified fractions, and sign wording (−21 °C, a fall of 21 degrees).
3. **Teacher read.** I read a random 10% (32 rows) again after writing, and I read every row once while
   writing. I checked that each MCQ key is the only right option and that the question does not give it
   away. I checked that each misconception is a real mistake a child makes and is fixed correctly, and that
   each hots row has one clear answer (for example: one pair of brackets in 2 + 3 × 4 + 5, at most 29; the
   two integers with product −24 and sum 5 are unique; there are 6 cuboids of 24 unit cubes). I also checked
   that the Hindi reads like a Hindi-medium classroom.
4. **Science facts**, checked against my own knowledge and kept to standard school facts:
   - cell parts and what each does
   - specialised cells (red blood, nerve, root hair, ciliated and mucus cells)
   - decomposers, Lactobacillus and yeast, diseases caused by bacteria and by viruses, vaccines
   - litmus, turmeric and red-cabbage colours, pH 7 neutral, lemon juice about pH 2, soap solution about
     pH 9-10, antacid (magnesium hydroxide) and lime on acidic soil
   - about 10 N per kg on Earth and about one sixth of that on the Moon, air resistance, friction
   - series and parallel circuits, conductors and insulators, graphite as a conductor
5. **Format, duplicates and licence.** The checker found no errors and no warnings on this file. There are no
   near duplicates within the file or against the other `class6` files, no shared 8-word runs with any eval
   set, no shared 12-word runs with `data/edtech/open`, and the licence and private-eval hash check passed.

## Fixes made during review

- Seven short questions were near duplicates, either of each other or of integer and decimal rows in
  `maths.jsonl`. Examples are the bare "रिक्त स्थान भरिए: 9 × (−6) = ____" fills and "What is (−6) × 5?" against
  "What is (−6) + (+4)?". Each was reworded to say what it is testing.
- MCQ keys were biased: 26 of the 40 keys sat in the second place. `assemble.py` now moves the key so the
  places are spread evenly (3 options: 12, 11 and 11 keys in places 1, 2 and 3; 4 options: 1, 1, 2, 2).
  No answer refers to an option by its place.
- n6 hots (English): the answer said brackets "around the multiplication alone, or around the whole thing"
  change nothing. That was true but incomplete. It now says every other place for the brackets still gives 19.
- n10 misconception (Hindi): the steps divided by 5 without saying why. The answer now shows the 5 parts first
  (<<2 + 3=5>>).
- s3 numeric (Hindi): "3रा" (a step result glued to a suffix) was rewritten as "3 नंबर पर".
- While writing, a Hindi leaf-cell hots draft said the topmost cells of a leaf hold the most chloroplasts. That is wrong:
  the top layer is clear. It now says the cells just below the top layer, with the clear top layer letting
  light through.
- A science real_life draft on bee stings and baking soda was dropped. The "sting is acidic"
  claim is shaky, so the antacid example (stomach acid) is used instead.

## Doubts and known limits

- The three topics marked `verify` (g7 cuboids and nets, c6 acids and alkalis, p4 circuits) may sit in Stage 6
  or Stage 8 of the current framework rather than Stage 7. The rows keep to standard facts that are right at
  any of those stages. pH numbers and series/parallel circuits may be a little ahead of Stage 7.
- `check_qa.py --full` counts only CBSE topics, so it cannot test coverage of Cambridge-only topics. On this
  file alone it reports every CBSE topic of maths, science and English as missing. Coverage of the 20 cam7
  topics (8+ rows per language, the required kinds, all three difficulties) is checked by
  `src_cambridge_extra/assemble.py` instead, and it passes. A checker change to count `cam_only` topics
  under `--full` would close this gap (owner of `check_qa.py`).
- The two English topics are speaking skills. Text rows can only teach the phrases and habits; they cannot
  practise speaking.
- These rows have 8 rows per topic per language, the low end of the 8-12 range. More `numeric` and `worked`
  rows for n7, n9 and s3 would help most next.
- One author wrote everything, so the style is uniform. A second reader (a teacher, or the data-reviewer
  agent) should read a sample before training.

Rebuild: the rows are hand-written in `edtech/qa/class6/src_cambridge_extra/cam_*.py`, and
`python -X utf8 edtech/qa/class6/src_cambridge_extra/assemble.py` writes the JSONL and checks coverage.
Re-check with `python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/cambridge_extra.jsonl`.
