# REVIEW: class10_12_qa_v1 (Class 12 maths; Class 10 Hindi-medium maths and science)

Builder: `experiments/tutor/gen_class10_12_qa_v1.py` (seed 1012; local `qwen3:30b-a3b` through Ollama, nothing else;
`gen` -> `judge` -> `finish`). Tests: `tests/test_class10_12_qa_verify.py` (the sympy checks and step fixes).
Output (git-ignored): `data/edtech/class10_12_qa_v1/{train,validation,dropped}.jsonl`: **764 train, 32 validation**
(validation = 1 id-hash bucket in 25, for `--held` only). Raw model output: `raw.jsonl` (485 jobs), `judge.jsonl`.
Rebuild: `$P -X utf8 experiments/tutor/gen_class10_12_qa_v1.py gen --classes 10,12 && ... judge && ... finish`
(the model is sampled with fixed seeds, but Ollama on a shared GPU is not bit-exact; `finish` on the same raw files is).

## Why

The class mapper (`data/edtech/open/class_coverage.md`) found the biggest gaps in Class 12 maths (0-2 open passages per
topic) and in Hindi-medium Class 10 / 12 maths and science. This set fills part of that with worked maths whose final
answers are recomputed by sympy, and Hindi Q&A grounded in open (CC BY / CC BY-SA) passages.

**Scope change (18 Dec, 20:27, owner):** Classes 1-10 first, Class 11-12 can wait. The Class 12 jobs that had already
run were kept (Class 12 maths en/hi: 349 rows, physics 3); the remaining Class 12 physics, chemistry and biology jobs
(own numericals, passages) were not run (`gen --classes 10` from then on). So Class 12 science is **not** covered here.

## Full hand read of Class 10, 19 Dec (796 -> 722 rows, 692 train / 30 validation)

All **444 Class 10 rows** were read (by Claude, not by a teacher) and **74 (17 %) were rejected**: 9 of 68 own-written and
65 of 376 passage rows. They are listed in `reviewed_drops_v1.json`; `finish` applies it on every rebuild.
**The 352 Class 12 rows have not been read in full** (Class 11-12 is paused); read them before training on them.

| reason | rows |
|---|---|
| wrong answer or fact | 30 |
| garbled wording, mistranslated term or leftover markup | 19 |
| question setup does not make sense or is ambiguous | 9 |
| needs the source passage to make sense | 8 |
| does not answer the question, circular or too vague | 8 |

- The earlier sample review below was too kind. It missed, for example, a tower height given as 60 m (right: 22.5 m) that
  sympy had "verified", x² + 6x "written as" (x + 3)², and four thyroid / parathyroid and adrenal mix-ups.
- `verified` covers the arithmetic only, never the setup of the question.

Current rows (kinds: worked 331, chunk_qa 228, chunk_qa_xlang 83, short 51, concept 29; licences: own 411, CC BY-SA 4.0 268, CC BY 4.0 43;
licence check 692 + 30 rows, 0 problems):

| class | subject | lang | source | rows |
|---|---|---|---|---|
| 10 | maths | hi | anulm_written | 58 |
| 10 | maths | hi | diksha_cc_by | 18 |
| 10 | maths | hi | english_wikipedia | 28 |
| 10 | maths | hi | hindi_wikipedia | 43 |
| 10 | maths | hi | openstax_cc_by | 13 |
| 10 | maths | hi | simple_english_wikipedia | 7 |
| 10 | science | hi | anulm_written | 1 |
| 10 | science | hi | diksha_cc_by | 12 |
| 10 | science | hi | english_wikipedia | 28 |
| 10 | science | hi | hindi_wikipedia | 159 |
| 10 | science | hi | simple_english_wikipedia | 3 |
| 12 | maths | en | anulm_written | 186 |
| 12 | maths | hi | anulm_written | 163 |
| 12 | physics | hi | anulm_written | 3 |

## What was in it before the hand read (796 rows)

| class | subject | lang | source | rows |
|---|---|---|---|---|
| 10 | maths | hi | anulm_written (own, sympy or judge) | 67 |
| 10 | maths | hi | hindi_wikipedia | 50 |
| 10 | maths | hi | english_wikipedia (passage -> Hindi) | 31 |
| 10 | maths | hi | openstax_cc_by (passage -> Hindi) | 20 |
| 10 | maths | hi | diksha_cc_by | 18 |
| 10 | maths | hi | simple_english_wikipedia (passage -> Hindi) | 7 |
| 10 | science | hi | hindi_wikipedia | 201 |
| 10 | science | hi | english_wikipedia (passage -> Hindi) | 33 |
| 10 | science | hi | diksha_cc_by | 13 |
| 10 | science | hi | simple_english_wikipedia (passage -> Hindi) | 3 |
| 10 | science | hi | anulm_written | 1 |
| 12 | maths | en | anulm_written | 186 |
| 12 | maths | hi | anulm_written | 163 |
| 12 | physics | hi | anulm_written | 3 |

- Class 10: 444 (maths 193, science 251), all Hindi. Class 12: 352 (maths 349, en 186 / hi 163).
- Languages: Hindi 610, English 186. Kinds: worked 338, short 51, concept 31, chunk_qa 278 (Hindi passage -> Hindi
  Q&A), chunk_qa_xlang 98 (English passage -> Hindi Q&A, with the English sentence it rests on in `evidence_en`).
- **Licence split:** own work (`anulm_written`) 420; CC BY-SA 4.0 325 (Hindi / English / Simple English Wikipedia);
  CC BY 4.0 51 (DIKSHA 31, OpenStax CC BY editions 20). Every passage row carries `src`, `licence`, `attribution`,
  `url`, `share_alike` and the `chunk` id copied from `chunks_by_class.jsonl`. `python -m anulm.data.licences check`:
  train 764 rows / validation 32 rows, **0 problems** (manifest and private-eval hashes).
- Row fields: question, answer, lang, class, class_id (`cbse-N`), class_ids (`cbse-N`, `bseb-N`), topic_id, subject,
  kind, src, generator (`qwen3:30b-a3b`), verified (True = sympy recomputed the final answer; None = judged only),
  check (the sympy check, when verified), id (`c1012_` + hash).

## How rows were made and filtered

1. `own` (Class 12 maths, all 13 topics x sub-topic foci, en and hi; Class 10 maths topics with < 6 Hindi passages;
   numerical foci for Class 10 light / electricity and Class 12 physics): 3 questions per call with worked answers,
   `<<expr=value>>` calculator steps, and a machine check (`check_kind` value / definite_integral / antiderivative /
   derivative / extremum / roots / tangent / normal / lp / ode / ode_implicit / none) that **recomputes** the answer.
2. `chunk`: a Hindi passage mapped to a Class 10 topic (<= 5 per topic) -> up to 3 Hindi Q&A from its facts.
3. `xchunk`: an English CC passage for a thin topic (<= 4 per topic) -> Hindi Q&A plus the verbatim English evidence
   sentence (checked to be in the passage).
4. `judge` (same model, temperature 0): passage rows -> supported / topic_match / clear; own rows that sympy cannot
   check (proofs, concept questions, checks that only restate the answer) -> correct / clear.
5. `finish`: length, script (Hindi rows must be Devanagari), book / passage talk, self-correction ("wait..."), prompt
   echo; passage grounding (60 % of content words, numbers must be in the passage, evidence verbatim); calculator steps
   re-run (`calc_steps.evaluate`, rounding within 0.5 % set to the calculator value, wrong steps drop the row) and
   arithmetic chains `a = b = c` re-checked; sympy verification and the final answer must appear in the answer text;
   own-written science rows without a numeric check dropped (see the pilot below); duplicates; eval and copy guards.

## Verification of numerical answers

Own-written rows with a machine check: 481 checked by sympy -> **312 passed (64.9 %)**, 143 failed, 26 passed but the
final value was not in the answer text (dropped). 141 more had a check that only restated the answer (e.g.
`check_expr = "175"`); those were treated as unchecked and went to the judge. Kept own rows: 279 sympy-verified,
141 judge-only (proofs, definitions, short concept answers, and maths whose check was a restatement).

The 65 % pass rate is a floor on the model's accuracy, not its accuracy: some failures are our checker being strict
(an implicit ODE solution given under `ode` instead of `ode_implicit`, e.g. `(y-1)^2 - (x+1)^2 - 3` for
dy/dx = (x+1)/(y-1), y(0) = 3, which is right; "equal matrices, find x, y" with the unknowns left in `check_expr`).
Those rows are dropped too: we keep only what we can show is right.

Wrong answers caught by the checks (examples, all dropped):
- LP: the model reported a non-optimal vertex (900 where the optimum is 640) and once a "maximum" of an unbounded
  region; the LP check enumerates vertices and tests unboundedness.
- ODEs: separation-of-variables slips (wrong sign or a lost factor) — "solution does not satisfy the equation".
- Extrema: a wire cut into a circle and a square, the model's "minimum" 44.0 where the function's minimum is 350.06;
  an open-interval local minimum given as the maximum (the check classifies with the second derivative).
- Calculator steps: 13 wrong `<<...>>` results, 14 malformed; 7 wrong `a = b = c` chains (e.g. `20 / 3 = 6`).

## Pilot and what changed (about 50 rows read by hand before the main run)

- LaTeX everywhere -> "plain text, no LaTeX" in the prompt and a LaTeX -> plain converter; difficulty labels
  ("Easy:") -> prompt rule and a strip; tuple / matrix answers unparseable -> tuple and Matrix comparison.
- Checks that copy the answer (`check_expr` = the final, or one bare number) -> detected and routed to the judge
  instead of counted as verified. (A check like `30 - 10` does compute and counts; an earlier rule treated it as a
  restatement — fixed during the Class 1-9 run: 8 rows here moved from judge-only to sympy-verified, net +1 row kept.)
- **Own-written Hindi science "concept" answers were often wrong** (a wrong statement of Gauss's law, an invented
  organism name "बीकॉप्टेरियम", a wrong definition of a mirror's pole, wrong d-block hybridisation). So own-written
  science is kept only as numericals with a passing check; science facts come only from passages.
- A keyword "on topic" filter dropped good rows (spinal cord under "control and coordination") -> replaced by the
  judge's topic_match.
- `think` mode tried on 8 jobs: about 8x slower and a lower pass rate (33 % vs 68 %) -> not used.
- Main run: some calls ran 80-140 s with runaway output -> output cap (`num_predict` 2400 own / 1200 passage / 600
  judge) and a single context size (8192) for all calls so Ollama does not reload the model between job types.

## My review of the final rows (about 110 read: 30 + 40 random, 33 judge-only Class 10 maths, all pilot rows)

- Class 12 maths (en, hi): every sampled answer I recomputed was right (matrix products, Bayes 7/11 and 14/23,
  conditional probability 3/11, closed-interval extrema, related rates 30π and -400π, ∫ dx/(x²-9),
  tan⁻¹(1/2) + tan⁻¹(1/3) = π/4). Hindi terms are the standard ones (आव्यूह, उच्चिष्ठ, निम्निष्ठ, सप्रतिबंध प्रायिकता).
- Class 10 judge-only maths (33 rows): all correct on recomputation (HCF/LCM 180 / 37800 and 360 / 7938000, linear
  pairs (55/13, 18/13) and (110/29, 49/29), heights and distances h = 18 m, 12√3 m, 3 common tangents for touching
  circles, irrationality proofs for √5, √7, √11, √13).
- Hindi passage rows: correct to the passage. Weak spots: Hindi Wikipedia's older terms (सोडियम संरस for sodium
  amalgam), some trivia (the date Raman announced his effect, "Granit found three kinds of receptors"), and a few
  rows above Class 10 level (testimony probability). Kept: true, sourced and on topic, but not core syllabus.
- English -> Hindi passage rows: translation is mostly good (असंगत समीकरण, स्पर्शी चतुर्भुज); evidence sentences
  match.
- Minor: a few questions start with "प्रश्न:" (now stripped in `finish`), one typo (असामान for असमान).

## Duplicates and eval sets

- Exact duplicates 3, near duplicates 12 (difflib >= 0.9 among questions with the same numbers), "same numbers in
  another wording" 35 — all dropped.
- Eval check against 39,027 strings from 49 eval / test files (`edtech/qa/check_qa.eval_strings`: private tutor evals
  for Class 6 / 10 / 12, golden sets, `mobile/eval`, multistep / multiquery tests, reasoning_set): **3 near duplicates
  and 2 shared 8-word runs dropped**; 0 exact. Private-eval hash check: 0.
- Copy guard: 25 rows shared a 12-word run with a non-CC source text or (own rows) with any source text — dropped.

## Drops (1,412 items -> 796 rows)

verify failed 143, judge 178 (off the mapped topic 83, not supported by the passage 72, wrong or unclear 21, no
verdict 2), length 43, same numbers 35, wrong script 26, final not in answer 26, copy guard 25, not grounded 23,
own science without a numeric check 18, number not in the passage 16, calculator step malformed 14, evidence not in
the passage 14, calculator step wrong 13, near duplicate 12, passage / book talk 9, arithmetic chain 7, self-correction
3, duplicate 3, eval near duplicate 3, eval 8-word run 2, no working 2, worked without check 1.

## Limits

- The judge is the same model that wrote the rows; it lets some odd questions through (see the Class 1-9 pilot in
  `REVIEW_class1_9_qa_v1.md`). Judge-only rows (141 own, all passage rows) are not machine-verified.
- Topic mapping comes from the class mapper; a passage on the right chapter can still be above level.
- Class 12 physics / chemistry / biology not done (scope change). Class 10 science has almost no own-written rows
  (numericals for light and electricity were few after the checks).
- GPU: about 3.5 h of qwen3 calls for generation (pilots ~25 min) and ~25 min for the judge, on a GPU shared with
  another qwen3 job; no training ran meanwhile (TRAINING.lock checked before every call).
