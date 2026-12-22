# AnuLM work plan (to-do)

Kept in step with the phone's team to-do list (`mobile/android/app/src/main/assets/todo_team_v1.json`).

## Approvals (20 Dec 2026): look here before asking Pawan

**Approved. Do it, do not ask again.**

| what | limits | given |
|---|---|---|
| New AnuLM phone models public on Hugging Face `toonist/AnuLM-Omni-400M` | own `v<N>/` folder, older folders untouched, only if the checks pass | 18 Dec, directly |
| The training queue publishes v25 and later by itself | all pass marks, no lower tool-choice set; never data, never a checkpoint trained on NCERT text, no git push | 20 Dec, directly |
| Kokoro v1 voice files in `voices/kokoro-v1/` | Apache 2.0 note | 20 Dec, directly. **Done** |
| Push to `backup/*` (AnuLM) and `pc/sdk-model` (AnuLMMobile) | secret scan first; never main; no model file, AAR or secret | directly |
| Raw open school data downloaded now, cleaned next week | open licences | 20 Dec. **Downloaded**, 18 sets, 572 MB |
| The sets now in `toonist/AnuLM-data` | as uploaded | 19-20 Dec. **Done** |

**Reported by another session, not seen by this one. Pawan confirms once, then it moves up.**

- New open datasets to `toonist/AnuLM-data` without asking each time, once the end-to-end check passes; NCERT and anything not redistributable stays out.
  Nothing is waiting for this today: the next sets are cleaned next week.

**Not approved. Do not do it.**

- Publishing a model trained on NCERT text; renting cloud GPUs; paid APIs or anything that costs money; deleting original downloads; merging or pushing to main.

**Open: needs a decision or a person**

- [ ] Start the training by itself at Windows login?
- [ ] Multi-turn chat training data: on hold.
- [ ] Downloads: Common Voice Hindi, Svarah, LibriSpeech clean-100.
- [ ] People's checks (child safety, Hindi and English teachers, Bihar Class 6-8 books), StoryWeaver, `course/`: details under "Needs Pawan" below.

**Open choices from 22 Dec (Pawan away; noted instead of asked)**

- [ ] Row-type shares for school data: the plan's table or the doubt-clearing proposal (docs/SCHOOL_DATA_PLAN.md, last section).
- [ ] Which mode first takes the new sets (wordproblems_v7, taleem_maths_v1, numericals topic tags): a short run from v24 after v28, mix rule 1.
- [ ] schoolbench part 2 for science, social science, English and Hindi (about 6,000 own questions): written by Claude (many tokens) or by
  the local model after v27 and checked. Classes 6-10 maths is already in `data/edtech/eval_private/`.
- [ ] Class 6 test, at least 1,000 items, stories the biggest share (Pawan, 22 Dec): queue job `class6` after v27's checks, before v29.
  The local qwen3 writes 370 own passages (200 stories, 128 science / social, 42 letters, notices, poems, dialogues) from our theme lists and
  syllabus topic names only, then questions checked blind; plus the 180 Class 6 maths and 80 tutor items. Scores v24 and v27 on all of it:
  `logs/queue/class6_scores.txt` (says plainly if fewer than 1,000 or stories not the biggest). Set: `data/edtech/eval_private/class6_bench_v1_{dev,gate}.jsonl`,
  private, never trained on; the Mac gets a copy by hand, not by git or HF. After: run `licences keys`, read 100 dev items.
- [ ] Reading test, bigger (Pawan, 22 Dec: "ordinary language questions must be right, keep the test set bigger"): 559 passages held out
  (`edtech/eval_private_passages.txt`: 98 Hindi, 101 DIKSHA English, 300 OpenStax, 60 own; science, maths, social, English, Hindi), never read
  by training (gen_readbook_v1 skips them). GPU after v27, about 70 min: `data/edtech/eval_private/make_schoolbench_v2_reading.py gen`, then
  `finish` (dev / gate, about 1,500 questions in Hindi, English, Hinglish, one in five "not in the passage"), then `licences keys`, read the dev half.
- [ ] Hindi versions of taleem_maths_v1 (local model, GPU, after v27).
- [ ] Calculator steps must accept the Unicode minus "−" used by taleem_maths_v1 before it is trained on.

**Next on this PC, no approval needed**

- [ ] v25 to v28: train, test, publish if they pass (running by itself); then a row each in `MODEL_VERSIONS.md`.
- [ ] Clean and review the raw school sets (next week), then v29.
- [x] Book search and answers: right passage first 69% -> 95%, right answer shown 61% -> 93% (`docs/RESULTS.md`, last section).
- [ ] **readbook_v1** (Pawan, 20 Dec 23:44: "v29 डेटा शुरू करो"): queue job `v29data`, after v25 is published and before v26; at most 6 hours of the GPU, so v26 to v28
  came that much later. Builder: `experiments/tutor/gen_readbook_v1.py`; IndicQA left out (a reading test). **Done**: 6,644 rows, reviewed
  (`REVIEW_readbook_v1.md`). v29 (v24 + this set) is queued after v27, with the book test for v24 and v29. Local only, not for upload.
- [ ] The PC restarted by itself on 21-22 Dec (power or crash, 23:47; Windows event 41). The queue was started again by hand at 05:07. Watch for more.
- [ ] Book answers, next: (1) v29 rows that teach the reader to answer from our own short passages, in Hindi and English, and to say "not found" only when it is so;
  (2) the 15 of 73 uncovered questions still answered as if covered; (3) the same test on each new class pack as it is built (today only Class 6 and one Class 10 Hindi maths pack exist);
  for (2) write new dev questions first: only 3 of the 15 are in the dev part, too few to choose a rule on.
- [ ] Hinglish sums with eating and spending ("5 kha liye"), which v24 gets wrong.

## Future scope (Pawan, 20 Dec 2026: do these on 21-22 Dec, not now)

Three ideas from Koog, JetBrains' agent library. Koog itself is not added: it is heavy, and its on-device part is for LiteRT, not our ExecuTorch. It is said to be
Apache 2.0: check that before copying any code, and keep its licence notice. File names and sizes below come from another session's reading; not checked here.

- [ ] **Fewer tools per screen** (about half a day). Each screen offers the model only the tools that make sense there, built on our existing off-list.
  Measure on the tool-choice bench, Hinglish included. (Koog: `AIAgentSubgraph.kt`, `ToolSelectionStrategy`)
- [ ] **Check, then one retry** (about 1 day). A fixed rule, not the model, checks the result; if a needed detail is missing or the answer is not from the book page,
  try the next-best option once. (Koog: `SubgraphWithRetry.kt`)
- [ ] **Test kit from wrong phone answers** (about 1 day). Each wrong answer seen on a phone becomes a test with the model's output faked, so it cannot come back. (Koog: `agents-test`, `getMockExecutor`)

## GPU PC: next 15-20 hours (from 18 Dec, 17:30)

**Overnight order (owner, 18 Dec 19:36: plan the whole night and keep going without stopping):** 4+5 (running) ->
6 language learning data, Classes 6-12 English/Hindi + Classes 1-5 readers (Mac builds the language feature) -> 9 ->
11 v18 data -> v18 training overnight -> morning: v18 vs v17, export, HF `v18/`. Beside it on CPU: 13, 8, 7.
Pushed as docs/PC_TODO.md on AnuLMMobile `pc/sdk-model`. New phone models go to HF in their own `v<N>/` folder (owner's yes, 18 Dec).

## Where it stands (19 Dec, 07:30)

- [ ] v18 training: stopped at step 2,600 when the app closed (04:41), resumed from step 2,500; then v18 vs v17 (automatic).
- [x] Study questions, Classes 7-10: all 1,127 rows read, 191 dropped, 936 left (`reviewed_drops_v1.json`).
- [ ] Classes 1-5 questions, then language_v1: the qwen3 judge starts by itself after the v18 check; then read every row.
- [ ] Class 12 questions (352 rows): not fully read; do it before any training on them (Class 11-12 is paused).
- [x] `mac/full-app-study` merged into `pc/sdk-model` and pushed (288d2a5). Its learning-agents jobs stay on hold.

## Update, 19 Dec 07:50

- primary_maths_v1: 664 own rows, Classes 1-5, 34 topics the local model ignored.
- hindi_grammar_v1: 450 own rows, Classes 1-10. The local model's Hindi (410 items) is dropped from language_v1.
- hindi_reading_v1: 76 own rows, Classes 3-10 (16 passages and poems, 18 letters and paragraphs).
- language_v1 English: 160 items dropped by hand before the judge.
- Running: v18 training to step 3,000, then validation, then the Class 1-5 and English judges.

## Update, 19 Dec, after the plan doc

- [x] Word-problem check: v18 40.0% (dev) and 37.8% (gate test), v17 44.4% (dev). Pass mark 90%. **Phase 1 gate not passed; v18 is not uploaded.**
- [x] `wordproblems_v1` (10,590 own rows): short check run `wp_check` raised dev from 40.0% to 71.1%; still weak: "more came" 27%, "how many at first" 40%.
- [x] v19 = v18's mix + `wordproblems_v2`: word problems 77.8% on dev (v18 40.0%), reasoning 98.9%, tool choice 93.6 / 81.4 / 76.6% on the v16 / v17 / v18 sets. Below 90%: gate test not run, not uploaded (docs/RESULTS.md).
- [x] v20 = v19's mix + `wordproblems_v3` + tool choice v20: dev 91.1%, gate test **81.9% (fails)**, new verbs 79.0%, reasoning 98.9%, tool choice 90.5 / 88.7 / 93.2 / 99.2% on the v16 / v17 / v18 / v20 sets. Not uploaded (docs/RESULTS.md).
- [x] `wordproblems_v4` (20,000 rows) and `toolchoice_v21` (+1,153 rows) built; two short checks: saying what changed before the sum is slightly better (docs/RESULTS.md).
- [x] v21: reasoning 99.4%, tool choice 96.8 / 95.0 / 96.4 / 99.6% on the v16 / v17 / v18 / v20 sets; word problems dev 91.1%, new verbs 76.7%. Gate test not run, not uploaded (docs/RESULTS.md).
- [x] `wordproblems_v5` built: 168 own stories, each with its own wording (REVIEW_wordproblems_v5.md).
- [x] Short check `wp5`: held-out v5 stories 52.3% to 67.3%, new verbs 76.7% to 81.0% (docs/RESULTS.md).
- [x] `wordproblems_v6`: 99 more own stories (REVIEW_wordproblems_v6.md). Trainer: `--best-on`, `--save-final`.
- [x] v22 = v21's adapter + v5 + v6: word problems dev 96.3%, **gate test 91.7% (passes)**, new verbs 85.0%, reasoning 99.2%; tool choice 70.6% and 85.4% on the v17 and v18 sets (timers) **fails**. Not uploaded (docs/RESULTS.md).
- [x] Calculator: split answers ("1 15") joined, a number that is not in the question put back (Python and app).
- [x] v23 = v22 + 1,200 steps with more tool choice: v17 set 80.5% (needs 90%), the other marks reached. Gate test not run, not uploaded (docs/RESULTS.md).
- [x] `toolchoice_v22` (+834 own rows): countdowns, alarms and reminders with the same verbs (REVIEW_toolchoice_v22.md).
- [x] v23 against v17 (docs/RESULTS.md): gate test 91.3% (v17 38.9%), tool choice 94.1% over all sets (v17 66.5%). Phone file built, parity passes.
- [x] v23 released to testers, 20 Dec (HF `v23/`, commit 6ec85e8; Pawan's yes). Next: try it on the OPPO.
- [x] Unattended training queue (docs/UNATTENDED_TRAINING.md): v24, then v25 with all reviewed school data.
- [ ] **Needs Pawan:** start the queue by itself at Windows logon?
- [x] Word problems v4-v6 and tool choice v21-v22 uploaded to toonist/AnuLM-data on 20 Dec (commit 45fb3a1, 24 files verified; Pawan's yes).
- [x] Shruti, AksharSTT v4 and IndicConformer int8 downloaded (220 MB, hashes checked; Pawan's yes).
- [x] Speech comparison run (Pawan's yes): IndicConformer 13.3% word errors on FLEURS Hindi dev, ours 21.4%, Shruti 21.3%; AksharSTT could not start (docs/SPEECH_IMAGE_OPTIONS.md).
- [ ] Try IndicConformer on the OPPO for speed and memory before switching.
- [x] 18 open school datasets downloaded raw, 572 MB (edtech/raw_school_manifest.json).
- [ ] Week of 21 Dec: clean and review the raw sets; check the origin of the ROPES passages first.
- [x] Plan for kindergarten to Class 10 tests and 50x school data (docs/SCHOOL_DATA_PLAN.md); kindergarten topics in edtech/syllabus/kindergarten.json.
- [x] `schoolbench_v1` part 1: 900 maths questions, kindergarten to Class 5 (docs/REVIEW_schoolbench_v1.md); baseline for v17, v23, v24 is in the training queue.
- [ ] `schoolbench_v1` part 2: maths for Classes 6-10, then the other subjects (about 6,000 questions).
- [x] v24: every mark passed, uploaded to HF v24/ on 20 Dec.
- [x] Kokoro v1.0 voice files (Apache 2.0) in HF voices/kokoro-v1/ (commit a6f0ea7, Pawan's yes on 20 Dec).
- [x] The queue publishes v25 to v28 by itself if they pass (experiments/queue/release.py, Pawan's yes on 20 Dec).
- [x] Classes 1-5 read by hand: 253 rows, all sums right, 19 dropped; class1_9_qa_v1 is now 800 rows (REVIEW_class1_9_qa_v1.md).
- [x] English check (language_v1): 158 rows kept of 195 that passed the judge, all read by hand (REVIEW_language_v1.md). Passages and options are now inside the
  question in language_v1, hindi_reading_v1 and hindi_grammar_v1; before, training would have lost them.
- [x] `english_own_v1`: 181 own rows for 53 topics; with language_v1 every English topic of Classes 1-10 has a row (REVIEW_english_own_v1.md).
- [x] Public dataset toonist/AnuLM-data updated with Pawan's yes (19 Dec, commit 913e450): Class 1-9 and Hindi sets corrected; word problems v3, tool choice v20, language_v1 and english_own_v1 added. All 28 files downloaded without signing in and identical. Its `code/` folder is still commit 083aae6.
- [x] One clean data folder in **one row format**: `C:/workspace/AnuLM-data` (`tools/build_data_root.py`, `anulm/data/standard.py`).
  11.43 billion training tokens; every row has source, licence, language, class, subject and split. Checked: 831,600 rows, 0 without
  a field; 132,658 corpus documents encode back to the same tokens; 429,758 recordings and photos, 0 missing.
- [x] Clean-up: `book/` is now `archive/book/`, ten finished scripts are in `experiments/archive/`; nothing deleted.
- [x] MiniMind reviewed: `docs/MINIMIND_COMPARISON.md`. No plan change until Pawan decides.
- [x] One-command rebuild (`tools/reproduce.py --size small`): all nine steps pass on the starter data, 26 min on the CPU (19 Dec). Stage 8 had failed on a validation set in the wrong format; fixed in the registry.
- [x] Public data: https://huggingface.co/datasets/toonist/AnuLM-data (19 Dec, Pawan's yes): data 139.7 GB, starter, code, `tools/test_data.py`. Every file checked by sha256. Without Kathbath and NCERT.
- [x] New README (English and Hindi), one training guide (`docs/TRAINING.md`), starter data (`tools/build_starter.py`, 676 MB).
- After maths: Gurukul (CC BY-SA, for the KB and held-out test) and Vidya-4b (comparison only), both agreed by Pawan on 19 Dec.
- Later, agreed 19 Dec: Classes 11-12 after 1-10; LKG/UKG last (parent and child mode); Hindi and English together; rows tagged by language.

## Needs Pawan (left undone; work moves on to the next task)

Owner, 19 Dec 00:08: a step that needs his yes is not waited on; it is listed here and skipped.

- **Child-safety cards:** a trusted person who knows child protection checks the wording and calls each helpline once
  (mobile/knowledge/REVIEW_child_safety.md). Draft until then.
- **StoryWeaver books:** story text and per-book licence need a signed-in account (401 without). Pawan downloads with his
  own account, or asks Pratham Books for a bulk CC BY copy. Nothing downloaded (docs/OPEN_BOOK_GAPS.md).
- **Common Voice Hindi, Svarah, LibriSpeech clean-100:** downloads for pronunciation step 2 need a yes.
- **Bihar Class 6-8 books:** someone with the current books checks the contents page and year against
  docs/BIHAR_6_8_SYLLABUS.md (Class 6 first; it differs most).
- **English teacher check:** language_v1 (158 rows) and english_own_v1 (181 rows).
- **Hindi teacher check:** hindi_grammar_v1 (450 rows) and hindi_reading_v1 (76 rows) are our own writing
  and need a Hindi teacher's read.
- **Is `course/` part of the book?** It was left in place; only `book/` was moved.
- v18 is not uploaded: it failed the word-problem check (above).

This PC does the model and SDK work only; the app is built on the Mac (docs/PC_MAC_SYNC.md).
Local commits here; docs and SDK go to AnuLMMobile `pc/sdk-model`; no paid run, no new dataset download without a yes.

| # | task | GPU | hours | done when |
|---|---|---|---|---|
| 1 | v17 finishes training (step 2,600 of 2,900 at 17:25) | yes | 0.5 | `ckpt_agent_multistep_v17.pt` final, lock gone |
| 2 | v17 vs v16 on validation: tool choice (all + Hinglish, v16 87.0% / 71.6%), reasoning (v16 98.9%), multi-step | yes | 1.5 | table in docs/RESULTS.md, pick the better one |
| 3 | If v17 wins: export `anulm_omni_onefile_v17.pte` + parity check (no phone install) | yes | 1 | parity passes; phone install waits for the OPPO |
| 4 | Class 12 maths question data with local qwen3 (the 8 thin topics first) | yes | 3 | set + REVIEW, licences check, registry entry |
| 5 | Class 10 + 12 Hindi-medium science and maths questions (qwen3) | yes | 3 | same |
| 6 | Class 10 + 12 English and Hindi language practice (unseen passages, letters) written by us | yes | 2 | same |
| 7 | Per-class PC eval sets (held out, never trained on) and PC scores for Classes 6, 10, 12 | yes | 1.5 | score table in docs/CLASS_SCORES.md |
| 8 | Class 10/12 search packs built from the mapped open passages (+ CC BY-SA credits) | no | 2 | packs + manifests per docs/CLASS_PACKS.md |
| 9 | Pronunciation: the owed numbers on speechocean762 test (score vs human, words) | yes | 1 | numbers in docs/PLAN_AUDIO_PRONUNCIATION.md |
| 10 | Pronunciation step 2: phoneme LoRA, overnight run | yes | 4-6 | trained, scored on speechocean762 dev |
| 11 | Tool calling toward 90%: fix the misses v17 still has, plan v18 data (gen_chunk_qa_v18 + numericals_v18) | mixed | 2 | v18 mode ready, not run until v17 is decided |
| 12 | Classes 1-5: own short readers and questions for the zero-coverage topics (qwen3) | yes | 2 | set + REVIEW |
| 13 | SDK logging (levels, tags, a shareable log file, no user data) in `anulm-sdk` | no | 1 | tests pass; goes to the Mac with the next push the owner approves |
| 14 | Docs and work log kept current after each step (OVERNIGHT_LOG, RESULTS, this list) | no | ongoing | |

Waiting for the OPPO (not done until it is connected): Class 6 accuracy run (`experiments/tutor/phone_class_eval.py`, 23f95ea),
v17 install and phone checks, Class 10/12 runs on the phone, the Hindi highlight, permission explainer and camera-guide audio checks.

What is approved and what is not: "Approvals" at the top of this file.

## Reasoning and tool calling (target 90%)

- [x] v16 on the OPPO: reasoning 98.9% (val), tool choice 87.0% (val), phone check all pass
- [x] v17 picked over v16 (18 Dec, validation): tool choice 87.0 -> 93.6% (Hinglish 71.6 -> 88.8%), reasoning 98.9 -> 99.1%
- [ ] v17 on the OPPO (waits for the phone); v17 still misses held-out Hinglish timers (v17 val 66.5%)
- [ ] Tool calls on the phone: timer, date/time and study questions that still go wrong
- [ ] Calculator checks: the last 7 validation misses (diff, total, compare, weekday, clock)

## Multimodal: AnuLM hears pronunciation

- [x] Plan written: docs/PLAN_AUDIO_PRONUNCIATION.md
- [x] Step 1: word pronunciation score from AnuLM itself (pron_score.py), test on clear speech
- [x] Step 1 on the OPPO: 'say it again' marks and pauses in the English section
- [x] speechocean762 downloaded (CC BY 4.0, eval only, data/speech_eval/); Svarah left for now (gated on Hugging Face)
- [ ] Step 2: phoneme task LoRA (AnuLM writes the sounds it heard), overnight GPU run

## Hindi accuracy

- [x] Baseline on the OPPO, FLEURS hi dev: Hindi ear 28.2%, model's ear 41.9% WER
- [x] Hindi reasoning: order questions fixed (96 -> 98% on validation)
- [ ] Lower Hindi speech errors (fine-tune or a better Hindi ear), measured on FLEURS dev
- [ ] Hindi answers and Hindi tool calls checked on the phone

## English सीखो (spoken English)

- [x] Section on the OPPO: listen and say, Hindi to English, 8 role-plays
- [ ] Words with pictures and sound; more sentences (Class 9-10 level)
- [x] Pronunciation marks from AnuLM (multimodal step 1)

## App and UI

- [x] Bright look, Today's lesson hero card, lettered answer cards, coloured Ask screen
- [ ] Redesign the remaining screens: subject, chapter, settings, onboarding
- [ ] Screen open times on the OPPO; speed up the slow ones
- [ ] Several child profiles; works on a 1 GB RAM phone
- [ ] OCR text preview and fix before the copy check
- [x] To-do lists on the phone (this list)

## Search, memory and agent loop

- [x] Near passage instead of the right one ('plants need sunlight'): measured; today's rule accepts 18 and 13 of 30 near misses (docs/RESULTS.md).
- [ ] Near passage: fix it without losing covered questions (stricter rule only marks "Not sure", or the model checks the passage); near_miss_bench.py.
- [ ] Vector search, memory and agent loop: measure before and after each change

## Release by 31 Dec

- [ ] Release plan: model, app build, phone checks, licences manifest, notes
- [ ] Full phone check and study run on the release build
