# Review: class 10 maths, Hindi medium content pack (v1)

Files (this folder): `chunks.jsonl`, `questions.jsonl`, `answer_checks.json` (one independent Python check per
question), `check_pack.py`, `build_pack.py`. Built pack: `data/packs/class10_maths_hi_v1.pack` (git-ignored).

## What ran

- `check_pack.py`: **OK, 0 failures, 7 warnings** (below).
- Licence check (`python -m anulm licences check`): chunks 102 rows / 0 problems, questions 173 rows / 0 problems.
  The first run refused **two** questions as private-eval questions (an AP sum "3, 7, 11 … first 20 terms" and
  "sin 30° + cos 60°"); both were replaced with different questions. The private eval itself was never opened.
- `build_pack.py`: 46,111 bytes, sha256 `1a0b3dc25f66382686a0c374f6bdfb16d4b893b9d57c93dee1827da13f8d1b4d`
  (byte-identical on rebuild: fixed zip timestamps).

## Counts

| ch | chapter | chunks | questions |
|---|---|---|---|
| 1 | वास्तविक संख्याएँ | 8 | 13 |
| 2 | बहुपद | 8 | 11 |
| 3 | दो चर वाले रैखिक समीकरण युग्म | 8 | 13 |
| 4 | द्विघात समीकरण | 8 | 14 |
| 5 | समांतर श्रेढ़ी | 7 | 13 |
| 6 | त्रिभुज | 7 | 11 |
| 7 | निर्देशांक ज्यामिति | 8 | 12 |
| 8 | त्रिकोणमिति का परिचय | 7 | 13 |
| 9 | त्रिकोणमिति के कुछ अनुप्रयोग | 7 | 11 |
| 10 | वृत्त | 7 | 11 |
| 11 | वृत्तों से संबंधित क्षेत्रफल | 7 | 12 |
| 12 | पृष्ठीय क्षेत्रफल और आयतन | 7 | 13 |
| 13 | सांख्यिकी | 6 | 12 |
| 14 | प्रायिकता | 7 | 14 |
| | **total** | **102** | **173** |

Questions: 139 Hindi, 34 English (20 %); marks 1: 27, 2: 61, 3: 73, 5: 12. Chunk text 250-600 characters
(all pass), keys mix Hindi, English and Hinglish words.

## How answers were verified

1. **Answers**: 150 questions have numeric answers; each is recomputed from `answer_checks.json` with exact
   fractions or `math` (roots of the quadratic, Cramer's rule for pairs, AP formulas, distance/section formula,
   grouped mean/median/mode, counting dice/coin/card outcomes by enumeration, trig by `math.sin`). 14 more
   (word/"yes-no" answers, two trig identities) have a truth check; 9 proofs have none.
2. **Steps**: `check_pack.py` ports the app's `CopyCheck.checkLine` / `finalAnswer` / `Calc.Parser` to Python.
   Every step line the app can read must hold at the right answer (also at a stricter 0.1 % tolerance), and the
   app's final-answer reader must pick out one of the answers. Result: 237 readable lines, all right; 396 lines
   with "=" are not readable as maths (Hindi labels, √, π, sin), which the app shows but never marks. Given data
   such as "a = 5, d = 3" was written with a Hindi label on purpose: the app replaces any single letter with the
   answer and would otherwise mark it wrong.
3. **Duplicates**: no near duplicates inside the pack (char 3-gram Jaccard < 0.8; one 0.66 pair, see below); no
   question within 0.6 Jaccard or sharing an 8-word run with the 12 practice_v1 items or 16,153 questions from the
   readable eval/test sets (`mobile/eval/*.jsonl`, `data/omni/*test*`, `multiquery_eval_*`); private eval by hash only.

## Ten rows re-read

| row | verdict |
|---|---|
| q10m_hi_07_008 (x-axis point equidistant from (5,3),(1,7)) | right: x = −2, both squared distances 58; Hindi natural |
| q10m_hi_04_002 (3x² − 5x − 2, en) | right: 2, −1/3 |
| q10m_hi_09_002 (tree, 60°, 20 m) | right: 20√3 ≈ 34.64 m; √3 = 1.732 stated in the question |
| q10m_hi_14_008 (two dice: doublet, product 12) | right: 1/6, 1/9 |
| q10m_hi_01_013 (tiles 672 × 480 cm) | right: HCF 96, 7 × 5 = 35 tiles |
| q10m_hi_02_006 (zeroes of a cubic, en) | right: 3 |
| c10m_hi_10_01 (secant, tangent, number of tangents) | right; terms छेदक / स्पर्श रेखा as in Hindi books |
| c10m_hi_02_05 (form quadratic from sum/product) | right: x² + 3x − 10, zeroes 2, −5 |
| c10m_hi_07_01 (coordinate plane, quadrant signs) | right; uses भुज/कोटि |
| c10m_hi_10_07 (circle mistakes, concentric chord 16 cm) | right |

## Licence and originality

All rows `src: anulm_written`. Text written from general maths knowledge; formulas and theorem statements are
facts. Where a familiar textbook exercise came to mind (420/130 sweets, 7 × 11 × 13 + 13, 3 + 2√5, the 360 km
train, the 3.5 cm / 15.5 cm toy, the 75 m lighthouse, two 64 cm³ cubes, (x − 2)² + 1 = 2x − 3,
kx(x − 2) + 6 = 0, the "x, x − 2, x + 2, x − 1" BPT question), the numbers and the set-up were changed. No book
text was available to run an 8-word comparison against, so this rests on writing from scratch.

## Uncertain / for the parent to decide

- **Syllabus**: follows the CBSE 2023+ rationalised syllabus (no Euclid's division lemma, cubic zero relations,
  cross-multiplication, area of a triangle by coordinates, areas of similar triangles, frustum, ogives). I am
  not sure the Bihar Board dropped exactly the same topics; a later pack may need those.
- **CopyCheck.solve warnings (6)**: for questions whose text contains a one-letter equation that is not the thing
  asked (e.g. "5 cos A = 4" reads as A = 0.8, "sin A = cos A" as every A, "2x² − 7x + 3 = 0" where the
  discriminant 25 is asked, "∠A = 50°"), the app's own solver would get a wrong answer. Harmless while the app
  uses the pack's `answers`; worth fixing in `CopyCheck.solve` (skip trig words, prefer bank answers).
- Similar pair q10m_hi_11_005 / 11_006 (90° vs 60° minor segment): kept on purpose.
- Proof questions (9) have no machine check; I re-read each.
- Hindi register: textbook terms (यादृच्छया, इति सिद्धम्, वाम पक्ष) kept because students meet them in exams.
