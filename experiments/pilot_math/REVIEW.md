# Review record: the math-data scripts (2026-12-15)

The owner delegated this review. Rule applied: training data must be correct (right final answers),
decontaminated against every eval set (GSM8K test, nvidia/GSM8K-Hi, ai4bharat/indic-gsm8k, the therajasekhar and
bingbangboom test files; exact and near-duplicate), free of loops, chrome and junk, licence-recorded, and eval-only
sets are never trained on. Where the choice was more data or cleaner data, cleaner was taken.

Nothing on disk was deleted. The three builders now write to new folders beside the first builds:
`data/pilot_math/worked_v2_clean/`, `hindi_math_clean/`, `orca_en_clean/`. The first builds (`worked_v2/`,
`hindi_math/`, `orca_en/`) are still on disk and are superseded. `clean_mix.py --measure --apply-sample` rewrote
`data/pilot_math/clean/` (measure.json, measure.md, meta.json, sample_*.u16), which it does by design. Everything
ran on CPU (`CUDA_VISIBLE_DEVICES=` empty) and used only files already in `data/pilot_math/raw`.

## Before and after

| set | before (first build) | after (reviewed build) |
|---|---|---|
| worked_v2 | 34,870 train / 697 val examples, 4.59M train tokens; includes hi/hl frame copies around English text | **21,162 / 431**, 3.19M / 0.06M tokens; English only |
| hindi_math | 84,083 / 1,712, 16.6M tokens; Orca-Hindi 58,800 (70%), with answers that could not be checked | **16,169 / 335**, 2.46M / 0.05M tokens; Orca-Hindi 4,083 (24.7%), every one checked against GSM8K's answer |
| orca_en | 80,000 rows, 22.9M tokens; 6.6% wrong answer lines (measured on the gold-labelled rows) | **6,575 / 137**, 1.59M / 0.03M tokens; every answer line equals GSM8K's gold answer |
| FineMath filter | strict 8/3 loop defaults, 16/6 proposed | 8/3 kept as the default after a hand check (item 4) |

Checks run on the final files, read back from the `.u16` files:
- **Decontamination re-check**, independent of the builders: every question decoded from the three sets was compared
  with 1,457 English eval questions (exact, normalised, 5-gram Jaccard >= 0.5, any shared 13-gram) and 6,739 Hindi
  test renderings (exact, normalised, Jaccard). Result: **0 matches** in each set. The highest English Jaccard among
  non-matches is 0.20 (worked_v2_clean, orca_en_clean). The same check on the first worked_v2 found 10 examples with
  a shared 13-gram.
- **Recomputation** on 50 random rows per set: every plain `a op b = c` was evaluated (158, 111 and 56 equations).
  None was wrong, and the answer line follows from the last steps in 50/50 rows of each set.
- **Automated content audit** over every row. No Devanagari in the English sets. Hindi has 8 examples with 3+ Latin
  words, all acronyms or names (COVID, NYC, ROI, "HAPPY NEW YEAR" as a quoted sign, the name Gwi); those are allowed.
  16 examples per GSM8K set state the answer earlier than the last two lines (a correct wording, not an error).
- The raw downloads: all 86 files in `raw/DOWNLOADS.json` (18.6 GB) were re-hashed and match their recorded size and
  sha256.

## Item 1: `build_mix.py`, `run_pilot.sh`, `after_pilot.sh`, `eval_gsm8k.py`, `RESULTS.md`

Committed as the record, unchanged. The pilot is done and not shipped. Its mix used GSM8K main/train decontaminated
by exact match only. The reviewed sets below replace it as the 1B math source.

## Item 2: `MIX_NOTES.md`

Committed unchanged. It is the analysis behind the item 4 thresholds and behind `docs/PLAN_1B.md`.

## Item 3: `build_worked_v2.py` → `data/pilot_math/worked_v2_clean/`

Issues found, and what was done:
- **Script mixing and templates.** The `hi_terse` and `hl_terse` copies put an English word problem inside a Hindi
  or Hinglish frame ("प्रश्न: Ethyl bought Lucy two new dolls…"). These are now **off by
  default** (`--templated` brings them back).
- **Decontamination was incomplete.** It covered GSM8K test only, with exact, normalised and Jaccard matching. It now
  checks every English eval question (`english_eval_questions`: GSM8K main and socratic test, ai4bharat's English
  `question`, therajasekhar's test `source_question`, the reasoning set). It adds two checks: any shared word
  13-gram, and the GSM8K-test (question numbers, answer) signature. Newly dropped:
  - 2 problems for a shared 13-gram. Pid 20 is a template twin of an eval item ("Bella bought stamps at the post
    office…").
  - 35 problems for a signature match. On inspection most of these are coincidences: short problems with the same
    two numbers and answer. They were dropped anyway, as the conservative choice.
  - 2 Jaccard near-duplicates were already being dropped.
- **Answer correctness.** Every final is GSM8K's `#### N`. Every terse line is re-evaluated, and so is the last step,
  which must equal the final. A new check drops a main or socratic variant whose prose holds a wrong
  `a op b = c` (`prose_arithmetic_wrong`): 58 main and 57 socratic variants ("2*8 = 24", "400 / 80 = 180"). In the
  hand check of 50 rows, 1 upstream inconsistency remains: pid 4842's socratic says "3 papayas" for 4, but its total
  and final are right.
- Hand check, 50 rows: the frames and EOS are correct. 1,212 socratic rationales repeat a sub-question (GSM8K's own
  restatement). They are kept, because they are not wrong. Pid 657 writes the time "0730" as `Answer: 730`, which
  is GSM8K's gold.

## Item 4: `clean_mix.py` → `data/pilot_math/clean/measure.md`

**FineMath loop thresholds: 8 / 3, the strict notes values, stay the defaults. 16 / 6 was rejected.** The hand check
used the 2,000-document FineMath sample, seed 2026.
- **100 random documents kept at 16/6:** 12 fall in the 8/3..16/6 band, and 7 of those 12 are junk:
  - a repeated essay-service ad (×5);
  - a MATLAB Cody solutions listing;
  - two GeeksforGeeks code dumps full of backtick debris;
  - a matrix page whose formulas were lost, leaving "Thus, is a symmetric matrix." ×4;
  - a tutor profile;
  - an NRICH "Stage: 2 Challenge Level:" listing.

  The other 5 are clean LaTeX or exercise lists. So 16/6 keeps about 7% loop or chrome junk.
- **100 random documents kept at 8/3:** none has a loop. The highest 8-gram repeat is 7 and the highest line repeat
  is 2. The kept documents still contain some non-loop web chrome and SEO filler. That is outside the loop rule and is listed as open below.
- **100 random documents dropped at 16/6:** all are loops, listings or tables. Examples: NRICH "Age 7 to 11
  Challenge Level" lists, `\newcommand` preambles, unit-conversion tables, "number 24645" pages, forum sidebars. A
  few are real math pages with repeated LaTeX n-grams, and losing them is accepted.
- Cost: 8/3 keeps 51.2% of FineMath tokens, against 78.2% at 16/6.

**Hindi math QA is now kept away from the film filter by the code, not by convention:**
- `hindi_ok` raises `ValueError` on a math-QA document (`is_hindi_math_qa`: "प्रश्न: …" followed by an "उत्तर"/"हल"
  line).
- `filter_doc(kind, text)` is the one entry point. It maps `"hindi_math_qa"` to `hindi_math_qa_ok`, which runs the
  adult and chrome rules only. Its adult rule is `ADULT_VARIANT`, because the verbatim rule dropped the word problem
  about "यूलंडा".
- The web sampler routes math QA the same way. `build_hindi_math.py` passes every example through
  `filter_doc("hindi_math_qa", …)`; 0 were dropped.
- `measure.md`: 7,473 of 7,473 Hindi GSM8K rows are kept. Under the old route F1–F3 would have dropped 104 of them (film
  density 74, entertainment hits 29, adult 1), now
  reported as "not applied". `RULES_VERSION` is 2026-12-15.3.

## Item 5: `build_hindi_math.py` → `data/pilot_math/hindi_math_clean/`

- **(a) The Orca-Hindi share is capped at half** (`--orca-max-share 0.5`; the effective cap is 12,671 =
  the other examples). It ends at 4,083 of 16,504 examples (24.7%), so the cap does not bind. The reason is item 6:
  an Orca-Hindi row is kept only when its English question is a GSM8K train question (normalised) and its answer
  equals GSM8K's gold. 191,011 rows have no gold and 1,299 disagree with it. Rows that pass also follow their GSM8K
  problem's split. No 100-row translation hand check was needed to exceed the cap. Of about 30 Orca-Hindi rows read,
  1 has a garbled phrase ("M&Ms" → "मीटर और एमएस").
- **(b) The bingbangboom socratic shard is dropped** (`--with-socratic` restores it).
- **(c) The displaced calculator marks are stripped, not flagged.** The prose (main) variant of all 2,749 kept
  `math_marker_mismatch` rows is removed, and the terse variant, rebuilt from the re-evaluated marks, is kept.
  The same prose check (`prose_math_problem`) is applied to every Hindi prose variant. It drops a variant for:
  - a dangling "=" (gsm8k_indic 171, gsm8k_hindi 1,725, orca_hindi 966);
  - a broken decimal such as "80 x. 8" (gsm8k_hindi 81);
  - an `a op b = c` that does not hold (62 / 175 / 88).

  To verify: a full recomputation of 50 random rows of the final set found 111 equations, 0 wrong.
- **Other issues the hand check found, and their fixes:**
  - **Numbers changed in translation.** Pid 3470's "$1200" became "$200", and pid 1931 lost "every 40 minutes". A
    question's numbers must now equal the English source's. Dropped: 1,207 gsm8k_indic, 424 gsm8k_hindi and 596
    orca_hindi rows. For Orca this was previously a sub-multiset check.
  - **Untranslated English.** Words such as "pies", "stuffed animals", "iPhone" and "Ziggy" were left in Latin
    script. An example with a word of 3+ lower-case Latin letters is dropped: 100 questions and 202 variants.
  - **Cross-lingual decontamination.** 39 GSM8K train rows whose English text matches an English eval question are
    dropped from every Hindi source (2 Jaccard, 2 13-gram, 35 signature). The reasoning set joins the Hindi lists.
  - **The val split** follows `worked_v2_clean`, so no GSM8K problem is in one set's val and another set's train.

## Item 6: `build_orca_en.py` → `data/pilot_math/orca_en_clean/`

**Answer rule: keep only rows whose answer can be checked.**

`trust_measurement` scores the text-only rules on the 8,956 Orca rows that carry a GSM8K gold answer:

| rule | precision |
|---|---|
| last number | 85.2% |
| prefer-new-number | 93.5% |
| consensus (both rules agree and "= F" is in the body), on 7,839 rows | 95.4% |

Other rules were measured on the side (no wrong arithmetic in the body; duplicates agree). The best reached 97.0%, on
2,307 rows. Most misses are GPT-4's own wrong solutions, which no reading of the text can fix.

No rule reaches 99%, so a row is kept only when its question is a GSM8K train question (normalised) and its derived
final equals GSM8K's gold. That gives **6,712 rows, with 100% agreement with gold by construction.**

Dropped:

| reason | rows |
|---|---|
| no gold answer | 191,036 |
| derived final disagrees with gold | 586 |
| duplicate question | 1,402 |
| too long | 181 |
| wrong prose arithmetic | 73 |
| GSM8K-test 13-gram match | 10 |
| answer doubts the question ("If Tom is not supposed to be included and it was a typo…") | 2 |
| no final / ratio answer | 33 |

Other fixes:
- Answer lines are canonical. "Answer: 630.00" was written before and is now "630".
- Decontamination now also runs against every English eval question (Jaccard, 13-gram, signature).
- `--prefer-new-number` is the default.
- Val follows `worked_v2_clean`.

Every row repeats a GSM8K train problem. A mix with `worked_v2_clean` therefore holds those problems twice, in two
solution styles. This is recorded in the registry.

## Item 7: registry, provenance, manifest

Errors found and fixed:
- The therajasekhar and bingbangboom entries were `pretrain` entries whose paths included their eval-only test files.
  They now point at their train files, and the test files are three new `test` entries.
- GSM8K's own English test files were not registered. They are now `gsm8k_main_test` and `gsm8k_socratic_test`.
- bingbangboom's `train_socratic` is recorded as unused.
- The three reviewed builds are registered as `math_worked_v2_clean`, `math_hindi_clean` and `math_orca_en_clean`.
  The registry now has 58 entries.
- The licences were re-read and are correct:
  - MIT: GSM8K and the four training sources;
  - CC-BY 4.0: nvidia/GSM8K-Hi (eval only);
  - Apache-2.0: ai4bharat (eval only);
  - ODC-By: FineMath.

  `hindi_math_clean/LICENSES.md` and `orca_en_clean/LICENSES.md` are written by the builders.
- `PROVENANCE.md` was missing the six second-batch sources. They were added with their commits, and the
  GSM8K-socratic-unused line was corrected.
- The checksums were re-verified: 86 of 86 files match.
- `tools/data_registry.py manifest` was run. `MANIFEST.md`/`.json` were refreshed and `CHANGELOG.md` has a
  2026-12-15 entry.
- `tools/data_registry.py check` reports leaks only in older sets (intent, toolcall), which this review does not
  cover. It reads jsonl only, so the math sets are covered by the decontamination re-check above.

## Still open

- **Semantic translation errors the numeric checks cannot see.** A side-by-side check of 15 random kept questions per
  source against their English source:
  - gsm8k_indic (NLLB): 5 of 15 have a wrong word ("lobster" → "लोमड़ी" (fox), "ham" → "हार्मोन", "shots" →
    "गोलियां" (bullets), "eraser" → "मिटाता है", "reading books" lost). The numbers are right; the problem still
    reads oddly.
  - gsm8k_hindi (IndicTrans2): 2 of 15 change the meaning ("20% of the remaining" → "the remaining 20%"; pennies →
    "पैसे", money).
  - Earlier reading also found "marbles" → "गुब्बारे" in a solution and garlic for lemon in an Orca row.

  A verifier pass (back-translation or a judge model) is the next step. It needs a model run, which is outside this
  CPU-only, no-download review.
- FineMath documents kept at 8/3 still carry some non-loop web chrome (preview walls, SEO filler). That needs a
  quality rule, not a loop threshold.
- `docs/PLAN_1B.md` still names `data/pilot_math/worked_v2` (35,567 examples). The reviewed source is
  `worked_v2_clean`. The plan was not edited here.
- Cross-cutting, unchanged: answer lines in `orca_en_clean` may be decimals or plain fractions, and every build uses
  the digit tokenizer `data/multi32k_digits.json`.
