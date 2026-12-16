# Review: Class 6 Mathematics Q&A (`edtech/qa/class6/maths.jsonl`)

What ran: `check_qa.py edtech/qa/class6/maths.jsonl --full` gives **864 rows, 0 errors, 0 warnings**
(eval overlap and copy guard included; about 26 s). `python -m anulm.data.licences check` gives
**864 rows, 0 problems**.

## What it is

Original study questions and tutor answers for CBSE Class 6 maths (NCERT *Ganita Prakash*, 2024-25 books),
written by us (Claude, for AnuLM) in our own words from the topic list in `edtech/syllabus/cbse_class6.json`.
No book text was read or used. Every row has `src` `anulm_written`, `class` 6, `subject` `maths` and
`board` `both`, because each of the 54 topics overlaps a Cambridge Stage 7 topic in `cambridge_stage7.json`.
The row format is in `edtech/qa/QA_SPEC.md`.

All 54 topics in the 10 chapters have 8 rows per topic per language, one of each kind:
- `concept` (difficulty 1)
- `mcq` (1-2)
- `fill` (1-2)
- `numeric` (2)
- `worked`, with `steps` (2-3)
- `misconception` (2)
- `real_life`, set in India (1-2): rupees, ration shop, mandi, rangoli, Leh/Drass temperatures, panchayat, dairy co-op, bullock cart, Ashoka Chakra and so on
- `hots` (3)

The Hindi rows were written separately, not translated line by line. Most of them use different numbers and
settings from the English row of the same kind.

## Counts

| chapter | title | topics | hi | en | all |
|---|---|---|---|---|---|
| 1 | Patterns in Mathematics | 5 | 40 | 40 | 80 |
| 2 | Lines and Angles | 6 | 48 | 48 | 96 |
| 3 | Number Play | 6 | 48 | 48 | 96 |
| 4 | Data Handling and Presentation | 5 | 40 | 40 | 80 |
| 5 | Prime Time | 6 | 48 | 48 | 96 |
| 6 | Perimeter and Area | 6 | 48 | 48 | 96 |
| 7 | Fractions | 6 | 48 | 48 | 96 |
| 8 | Playing with Constructions | 5 | 40 | 40 | 80 |
| 9 | Symmetry | 4 | 32 | 32 | 64 |
| 10 | The Other Side of Zero (integers) | 5 | 40 | 40 | 80 |
| | **total** | **54** | **432** | **432** | **864** |

- Kinds: 108 rows of each of the 8 kinds (54 hi + 54 en).
- Difficulty: 274 rows at 1, 479 at 2, 111 at 3.
- Board: all 864 rows are `both`.

## What was checked

1. **Arithmetic, by the checker.** Every `<<expr=value>>` step is recomputed with
   `anulm/inference/calc_steps.evaluate`. Every plain `a op b = c` chain in questions, answers and `steps` is
   recomputed too, including fractions (`2/4 = 1/2`), mixed numbers (`4 3/5`) and negatives written with `−`.
   Every `numeric` and `worked` row has at least one calculator step.
2. **Meaning, by hand, like a teacher.** All rows of chapters 4-10 were read again after writing, and a
   random sample of chapters 1-3. For each one I checked that the final answer follows from the steps, that
   the MCQ key is the only right option, that the misconception is a real child's mistake and is fixed
   correctly, and that the Hindi reads like a Hindi-medium classroom.
   A script listed every number in the last sentence of numeric/worked/real-life answers that was neither a
   calculator result nor a number from the question. The 44 rows it listed were read; all were correct
   (listed factors, sequences, unit facts).
3. **Format.** Schema, ids, topic ids against the syllabus map, language share, Devanagari digits (none),
   length limits, `fill` blanks, MCQ options distinct and the answer starting with exactly one option, and
   `steps` shape.
4. **Duplicates.** No exact or near duplicates (similarity at least 0.9), and no same-template-new-numbers
   pairs.
5. **Eval sets.** No question is in any eval/test set, and no question or answer shares an 8-word run with
   38,526 strings from 47 files. These are the `data/omni` test/eval sets, `experiments/reasoning/reasoning_set.jsonl`,
   `data/edtech/eval_private/`, `mobile/eval/` and `golden/`. The private-eval hash check in
   `anulm.data.licences` also passed.
6. **Copy guard.** No 12-word run is shared with any text under `data/edtech/open/`: 5,191 files, of which
   20 are treated as non-CC (`gutenberg` and top-level files, since they are not in the manifest) and the rest
   are CC (diksha, openstax, wikipedia). The guard was tested on a doctored copy: it caught a planted eval run
   (error) and a planted Wikipedia run (warning).

## Fixes made during review

- Two answers wrote a unit fact as an equation ("1 किलो = 1000 ग्राम", "1 किमी = 1000 मीटर"), which breaks the
  spec rule. Both now say it in words.
- A Symmetry hots row about the symmetry of Devanagari letters made shaky claims. It was replaced with a
  checkable one about the digits 0, 1, 3, 4 and 8.
- A rangoli hots answer reasoned in a muddled way about lines through petals and gaps. It was rewritten.
- Wording made exact: the diagonal of a frame given as "about 51 cm", the long thin rectangle with a 10 cm
  diagonal given as about 9.9 by 1.4, and "BC लगभग 4" changed to "BC 4".
- Fill questions that were only an equation (shorter than 15 characters) now have an instruction in front.
- Two Symmetry worked rows had no calculator step, so a total was added.
- Integer MCQ and fill rows in 10.03 and 10.04 used one template with changed numbers, so they were reworded.

Checker fixes found while writing:
- MCQ options "2" and "−2" were seen as the same, because the sign was stripped. Options are now compared
  with signs kept.
- Mixed numbers were skipped in `=` chains. They are now read as a + b/c.
- The copy guard held every run of `data/edtech/open` in memory. That folder grew to about 400 MB while
  other helpers were fetching, and the guard needed more than 5 GB. It now indexes the rows and streams the
  corpus, and the full check takes 26 s instead of about 3 minutes.

## Ten samples

1. `mat6_en_01_02_04` (numeric, difficulty 2)
   - Q: Find the 8th triangular number.
   - A: The nth triangular number is 1 + 2 + 3 + ... up to n, because each row has one more dot. So the 8th is <<1 + 2 + 3 + 4 + 5 + 6 + 7 + 8=36>>. The 8th triangular number is 36.
2. `mat6_hi_02_05_04` (numeric, difficulty 2)
   - Q: किसी कोण का प्रतिवर्ती कोण 300° है। मूल कोण कितना है और वह किस प्रकार का है?
   - A: कोण और उसका प्रतिवर्ती कोण मिलकर पूरा चक्कर, 360°, बनाते हैं। मूल कोण <<360 - 300=60>>° है, जो 90° से छोटा है, यानी न्यून कोण।
3. `mat6_en_03_03_07` (real_life, difficulty 2)
   - Q: A car's meter shows 15951 km, which is a palindrome. What is the next palindromic reading, and how many more km is that?
   - A: A 5-digit palindrome has the form ABCBA. With 1 and 5 at the ends, the middle digit is already 9 and cannot go higher, so the next palindrome raises the second and fourth digits: 16061. Distance to go: <<16061 - 15951=110>> km.
4. `mat6_hi_04_03_05` (worked, difficulty 2)
   - Q: एक चित्रालेख में (कुंजी: 1 चित्र = 100 किलो) गेहूँ की उपज: रामपुर 7 चित्र, सीतापुर साढ़े 5 चित्र। दोनों गाँवों की उपज और उनका अंतर निकालिए।
   - A: हर पंक्ति को कुंजी से गुणा कीजिए। रामपुर: <<7 × 100=700>> किलो। सीतापुर: <<5.5 × 100=550>> किलो। अंतर: <<700 - 550=150>> किलो। इसलिए रामपुर में 150 किलो गेहूँ ज़्यादा हुआ।
5. `mat6_en_05_02_07` (real_life, difficulty 2)
   - Q: A shopkeeper has 36 red and 48 yellow bangles. She wants to make as many identical packets as possible with none left over. How many packets, and what is in each?
   - A: The number of packets must divide both 36 and 48, and we want the biggest such number, the HCF. The common factors of 36 and 48 are 1, 2, 3, 4, 6 and 12, so she makes 12 packets. Each has <<36 ÷ 12=3>> red and <<48 ÷ 12=4>> yellow bangles.
6. `mat6_hi_06_04_05` (worked, difficulty 2)
   - Q: एक आयताकार बगीचा 20 मीटर लंबा और 15 मीटर चौड़ा है। उसके बीच में 5 मीटर भुजा वाला वर्गाकार तालाब है। बाकी ज़मीन पर घास लगानी है। घास कितने क्षेत्रफल पर लगेगी?
   - A: बगीचे का क्षेत्रफल: <<20 × 15=300>> वर्ग मीटर। तालाब का क्षेत्रफल: <<5 × 5=25>> वर्ग मीटर। घास वाला भाग: <<300 - 25=275>> वर्ग मीटर।
7. `mat6_en_07_06_06` (misconception, difficulty 2)
   - Q: Varun wrote 1/2 + 1/3 as 2/5, adding tops and bottoms. Show why this cannot be right.
   - A: 2/5 is less than 1/2, but adding 1/3 to 1/2 must give more than 1/2. Halves and thirds are different-sized pieces, so first make them the same size: 1/2 is 3/6 and 1/3 is 2/6. Then <<3 + 2=5>>, so the sum is 5/6.
8. `mat6_hi_08_05_07` (real_life, difficulty 2)
   - Q: एक सीधी सड़क पर दो बस-स्टॉप 1 किमी दूर हैं। बीच में ऐसा चाय का ठेला लगाना है जो दोनों से बराबर दूर हो। वह कहाँ होगा?
   - A: सड़क पर बराबर दूरी वाला बिंदु बीच का बिंदु है। 1 किमी में 1000 मीटर होते हैं, और <<1000 ÷ 2=500>>। ठेला हर स्टॉप से 500 मीटर दूर होगा।
9. `mat6_en_09_03_06` (misconception, difficulty 2)
   - Q: Deepa says the letter S has no symmetry at all, because it has no line of symmetry. Is she right?
   - A: No. S has no line of symmetry, but if you turn it half way round, 180 degrees, it looks the same. So it has rotational symmetry of order <<360 ÷ 180=2>>. Line symmetry and rotational symmetry are different kinds.
10. `mat6_hi_10_05_08` (hots, difficulty 3)
   - Q: एक खाते का शेष −800 रुपये है। 3 बराबर जमा करके शेष 400 रुपये करना है। हर जमा कितनी होनी चाहिए?
   - A: कुल ज़रूरी जमा = 400 − (−800) = <<400 - (-800)=1200>> रुपये। 3 बराबर जमा में: <<1200 ÷ 3=400>>। हर जमा 400 रुपये की होनी चाहिए।

## Known limits

- 8 rows per topic per language, the low end of the 8-12 range in the brief. Each topic has every kind once;
  more `numeric` and `worked` rows per topic would help most next.
- The topic list follows `cbse_class6.json`, and that was checked against third-party chapter listings,
  not the NCERT PDF (ncert.nic.in could not be fetched). If a topic name there is off, rows for it may stress
  a slightly different point than the book does.
- Constructions and symmetry rows describe drawings in words. There are no figures yet.
- Fraction answers keep fractions in the text and do numerator and denominator arithmetic in steps (the
  calculator prints decimals). The text fraction itself (for example "11/12") is checked only when it is
  part of an `=` chain.
- Bihar Board Class 6 uses its own books, so the board tag is CBSE/Cambridge only. The topics are standard,
  so the rows should still serve Bihar students.
- One author wrote everything, so the style is uniform. A second reviewer (a teacher, or the data-reviewer
  agent) should read a sample before training.

Rebuild: the rows are hand-written. The JSONL in git is the source. Re-check with
`python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/maths.jsonl --full`.
