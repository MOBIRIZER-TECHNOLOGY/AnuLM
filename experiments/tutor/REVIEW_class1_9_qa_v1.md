# REVIEW: class1_9_qa_v1 (Classes 1-5 and 7-9, CBSE and Bihar Board, Hindi and English)

Builder: `experiments/tutor/gen_class1_9_qa_v1.py` (seed 109; local `qwen3:30b-a3b` only). It reuses the pipeline of
`gen_class10_12_qa_v1.py` (prompts for these classes, job list, and hooks; the sympy checks, judge, eval and copy
guards and licence check are the same code). Output (git-ignored): `data/edtech/class1_9_qa_v1/{train,validation,dropped}.jsonl`;
raw model output `raw.jsonl` (Classes 7-9, 359 jobs), `raw_primary2.jsonl` (Classes 1-5, 166 jobs), `judge.jsonl`.
Rebuild: `gen --classes 7,8,9`, `gen --classes 1,2,3,4,5 --raw raw_primary2.jsonl`, `judge --raw raw.jsonl raw_primary2.jsonl`,
`finish --raw raw.jsonl raw_primary2.jsonl`. Ids `c0109_` + hash; validation = 1 id-hash bucket in 25 (`--held` only).

**Class 6 is not in this set**: it already has reviewed Q&A (`edtech/qa/class6/*.jsonl`, `REVIEW_class6_*.md` for
maths, science, social, Hindi, English, Cambridge extra).

**Status:** Classes 7-9 are final (**566 rows** after the full hand read of 19 Dec, below; 683 before it). Classes 1-5 are generated; their judge pass is waiting for the GPU
(v18 training holds `TRAINING.lock`), so they are not in train.jsonl yet — see "Classes 1-5" below.

## Full hand read, 19 Dec (683 -> 566 rows, 538 train / 28 validation)

Every one of the 683 rows was read (by Claude, not by a teacher). **117 (17 %) were rejected**, so the judge alone is
not enough for this data. They are listed with a reason in `reviewed_drops_v1.json`, which `finish` applies on every rebuild.

| reason | rows |
|---|---|
| wrong, or the question makes no sense | 42 |
| far above the class level or off the syllabus | 28 |
| dated figure, legend given as fact, or demeaning / unsuitable for children | 15 |
| does not answer the question | 14 |
| garbled wording or wrong term | 10 |
| depends on a passage the student cannot see | 8 |

- `verified: true` means only that sympy agrees with the arithmetic. It does not check the setup: a parallelogram area
  with half the right formula, a circle with two impossible chords, and "ate more mango than he bought" all had it.
- Rejected own-written rows: 17 of 248 (7 %). Rejected passage rows: 100 of 435 (23 %).
- Near misses may remain: facts were checked against general knowledge, not looked up one by one.

| class | maths en | maths hi | science en | science hi | social en | social hi | total |
|---|---|---|---|---|---|---|---|
| 7 | 48 | 46 | 23 | 25 | 21 | 32 | 195 |
| 8 | 44 | 37 | 22 | 25 | 21 | 32 | 181 |
| 9 | 45 | 41 | 27 | 31 | 19 | 27 | 190 |

## Classes 7-9 before the hand read (683 rows, 650 train / 33 validation)

| class | maths en | maths hi | science en | science hi | social en | social hi | total |
|---|---|---|---|---|---|---|---|
| 7 | 50 | 52 | 24 | 32 | 25 | 46 | 229 |
| 8 | 48 | 40 | 26 | 42 | 28 | 38 | 222 |
| 9 | 51 | 49 | 31 | 41 | 24 | 36 | 232 |

- Languages: Hindi 376, English 307. Subjects: maths 290, science 196, social science 197.
- Kinds: chunk_qa 421 (passage -> Q&A in its own language), chunk_qa_xlang 14 (English passage -> Hindi, with the
  English evidence sentence), worked 119, short 115, concept 14.
- **Licence split:** own work (`anulm_written`) 248; CC BY-SA 4.0 396 (Hindi Wikipedia 213, English Wikipedia 157,
  Simple English Wikipedia 23, Wikibooks / Wikiversity 3); CC BY 4.0 39 (DIKSHA 26, OpenStax CC BY editions 13).
  Every passage row carries `src`, `licence`, `attribution`, `url`, `share_alike`, `chunk`.
  `python -m anulm.data.licences check`: train 650 / validation 33 rows, **0 problems**.

Jobs: own-written maths for every Class 7-9 topic in English and Hindi (sympy-checked worked answers), own-written
numericals for the science topics with formulas (speed, pressure, sound, concentration, mole, motion, Newton's laws,
gravitation, work and energy, sound waves); per topic up to 1 Hindi and 1 English open passage mapped at the class's
level ("fits") -> 3 Q&A; science / social topics with no Hindi passage -> 1 English passage -> Hindi Q&A. DIKSHA
teacher-training items (D.El.Ed and similar, `TEACHER` regex from `edtech/packs/build_class_pack.py`) are left out.

**Verification:** own-written rows with a sympy check: 185 checked, 172 passed (**93 %**), 11 failed, 2 passed but
the final was not in the answer. Rows whose check only restated the answer went to the judge.

**Drops (905 items -> 683):** copy guard 56 (a 12-word run shared with a non-CC text: some Hindi Wikipedia passages
quote textbook sentences), judge off-topic 27, judge not supported 25, not grounded in the passage 22, passage /
book talk 13, own science without a numeric check 13, verify failed 11, length 10, number not in the passage 10,
calculator step wrong 6, arithmetic chain 5, worked without check 5, judge wrong / unclear 4, malformed step 3, no
working 2, final not in answer 2, no verdict 2, near duplicate 2, same numbers 2, eval 8-word run 2.

### Pilot (30 jobs, all rows read) and changes

- Hindi maths terms translated from English passages were often wrong ("अक्षय प्रणाली" for an axiomatic system,
  "संवृत्त गुण धराता है") -> no English -> Hindi passage jobs for maths; Hindi maths comes from own-written, checked
  rows.
- A Hindi Wikipedia orbit passage gave a Class 8 question with a garbled term ("गर्भ कक्षा") that the judge passed ->
  the passage judge now also fails questions far above the class level or with a wrong / made-up word for a
  standard term.
- Own-written Class 7-9 maths prompts no longer say "board exam" and ask to stay at the class level.

### My review (about 75 rows: 45 random Class 7-8, 30 random Class 9)

- Own maths and science numericals: every answer recomputed was right (integers on a submarine / temperature, Heron's
  formula 84, 36, 30 and 6√6, factorising 6x² + 11x - 10, remainder theorem p(2) = 3, 1.8066 × 10²⁴ Mg atoms = 72 g,
  work 2000 J, perimeter 40 cm -> 8 cm × 12 cm).
- Passage rows: correct to the passage and mostly on the syllabus topic (Chola, Vijayanagara, permanent settlement,
  digestion in earthworms, histograms, the Preamble and Article 368, monsoon onset). Weak spots (kept, true and
  sourced): some trivia or off-level facts (Cp - Cv = R under Class 7 "heat"; synchronous orbits under Class 8 "stars";
  Kenyan pastoralists; medieval European livestock), a few old Hindi Wikipedia terms, and one garbled Hindi answer
  about ultrasound "mechanical detectors".

## Classes 1-5 (generated; judge pending)

Own-written only (the open passages for these classes are teacher-facing or far above level):
- maths, every topic, English and Hindi, 3 questions per job, with numbers suited to the class (Class 1 up to 99 ...
  Class 5 large numbers, fractions, decimals), Bihar village / town settings;
- EVS (Classes 3-5), every topic, **English only**, simple facts.

Rules: a primary maths row is kept only if sympy recomputes its answer (`REQUIRE_CHECK`) **and** the judge marks it
correct and clear, including "the situation makes sense in real life" (`JUDGE_VERIFIED`). EVS rows need the judge.

What the pilots and the first run showed (why these rules):
- Hindi EVS facts were often wrong and the judge passed them ("पक्षी के पंजे चिपचिपे और तेज होते हैं", the beak is
  "for making eggs") -> Hindi EVS dropped. English EVS looked right in the pilot (birds' beaks, seed dispersal by
  wind, trains carry people and goods).
- With the full check schema, the first Class 1-5 run (stopped) leaked reasoning text into the `final` field, marked
  plain sums `none`, and wrote one-word answers: 7 rows survived out of 152 items. A small schema for primary maths
  (question, answer, kind, check_kind 'value', check_expr, final) and new prompts fixed it.
- Our restatement rule treated `30 - 10` as "only numbers written down" -> narrowed to a single bare number or
  fraction (in class10_12_qa_v1 this moved 8 rows from judge-only to verified, net +1 row).
- Of 302 sympy-verified primary maths rows (before the judge pass), the arithmetic was always right, but in a sample
  of 36 about 1 in 6 made no sense: "2/5 of the children are girls and 1/4 are boys, what fraction are girls or
  boys"; "Raju has 8 balls ... to give 16 balls"; a symmetry topic answered with a division; 5000 cows on one farm.
  Many questions are plain add / subtract sums whatever the topic. -> the judge now reads every primary maths row.

**Classes 1-5, after the judge pass (19 Dec 2026).** The judge kept 253 rows that also passed the checks; all 253 were read by hand. Every sum is
right. 19 were dropped (`reviewed_drops_v1.json`): 5 with wrong Hindi grammar ("पानी का बोतल था"), 4 whose answer names the wrong unit
("21 सिक्के" for 21 pictures), 9 whose story makes no sense (cycling at 3 km/h, a 3/4-rupee purchase), 1 wrong fact (houses of sand).

| Class | maths en | maths hi | EVS en |
|---|---|---|---|
| 1 | 17 | 10 | - |
| 2 | 21 | 3 | - |
| 3 | 24 | 13 | 30 |
| 4 | 20 | 9 | 30 |
| 5 | 12 | 9 | 36 |

Total: 800 rows (763 train, 37 validation): 234 in Classes 1-5 and 566 in Classes 7-9. There is no Hindi EVS, Class 2 Hindi maths is only 3 rows,
and Class 6 is not in this set. Many sums are plain add or take-away stories; `primary_maths_v1` covers the other topics.

## Eval sets and duplicates

Checked against 39,027 strings from 49 eval / test files (`edtech/qa/check_qa.eval_strings`: private tutor evals for
Class 6 / 10 / 12, golden sets, `mobile/eval`, multistep / multiquery tests, reasoning_set): exact 0, near 0,
shared 8-word runs 2 (Classes 7-9; dropped). Private-eval hash check: 0.

## Limits

- The judge is the same model that wrote the rows. Judge-only rows (all passage rows, EVS) are not machine-checked.
- Passage rows follow what the passage says; when the class mapper put a passage under a topic it only touches, the
  question can be off the core syllabus.
- Science in Classes 7-9 comes from passages (facts) and numericals; own-written science facts were not kept.
- GPU: Classes 7-9 about 2 h of qwen3 calls (shared with another qwen3 job) and 25 min judging; Classes 1-5 about 1.3 h
  so far (first run 35 min, stopped; second 58 min).
