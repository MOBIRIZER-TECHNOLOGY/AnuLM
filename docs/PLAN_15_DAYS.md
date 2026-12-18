# AnuLM: 15-day plan, 17 Dec – 31 Dec 2026

Pawan, 17 Dec: AnuLM is the top priority for 15 days. Targets: **90% reasoning, 90% tool calling, and the
app runs fully on the phone.** Local only: no push, no paid runs, no cloud.

## Where we start (numbers as of 17 Dec)

| Score | Set | Now | Target |
|---|---|---|---|
| Reasoning, calculator steps | `experiments/reasoning/reasoning_set.jsonl` (144) | v14 77.1%, v11 (phone) 66.0% | **90%** (130/144) |
| Tool call, model alone | `mobile/eval/model_tools.jsonl` (65 hard commands) | v11 81.5%, v14 80.0% (0 malformed) | **90%** (59/65) |
| Tool call, app planner | same 65 | v11 98.5%, v14 100% | keep ≥ 95% |
| Multi-step | `multistep_test` (705) / `fresh_s41` (837) | 93.5 / 95.3 (v14) | keep ≥ 93 |
| Multi-query full | main 591 / fresh 72 | v11 96 / 93 | keep ≥ 93 |
| Class 6 tutor, model alone | private eval (130) | 7.7%, 2 real hits | not a 15-day target; the app answers from the bank and the book |

Rules for the whole plan:
- Choose between models on **validation** sets. The test sets above are scored once per candidate, at the end.
- 144 reasoning questions means one question is 0.7 points. Report counts, not just percentages.
- One GPU job at a time (`TRAINING.lock`).

## Days

**Day 1 (17–18 Dec): DPO v1 and where the misses are**
- Train DPO v1 on v11's own mistakes (2,573 reviewed pairs, `experiments/dpo/REVIEW_dpo_v1.md`), then score it
  on every set (`experiments/dpo/score_dpo.sh`).
- Sort every reasoning miss for v11, v14 and DPO by kind (money, days, ordering, multiply, units, Hindi vs English,
  wrong step vs right step and wrong copy).
- Sort every model-alone tool-call miss by pattern.

**Days 2–4: Reasoning to 90%**
- Make new calculator-step training rows for the kinds that miss: new wordings, numbers and names, built by
  `build_calc_train.py` with its test-overlap guard.
- When the step is right but the final number is wrong, decode so the final number is copied from the step,
  in the app and on the PC alike (`calc_steps.py`, `CalcSteps.kt`). This is a decoding rule, not training.
- DPO v2 from the new adapter's own mistakes on training questions.
- Measure the phone's own word-problem path (`CalcSteps`) on the same 144. The kid sees that path, not the
  bare model.

**Days 4–6: Tool calling, model alone, to 90%**
- The misses are wrong tools, not format: "count down N", questions marked `unsupported`, `show_notes` vs
  `add_note`, `send_email` with an address, `answer` vs tool.
- Write fresh training rows for these patterns, never taken from the eval set. Use the patterns already listed
  in `NEXT_TRAINING_ROUND.md`: volume up/down, "what time is it", "tell X".
- Add tool-choice DPO pairs: the right tool chosen, the model's wrong tool rejected.

**Day 7: v15 training**
- v15 = the best of v11/v14/DPO + the new reasoning rows + the tool rows + `live_v1` at a low weight.
- Score on everything. Keep it only if multi-step and multi-query do not drop.

**Days 8–10: The app runs fully on the phone (OPPO)**
- Export v15 to `.pte` and run the parity check. Install it, keeping `anulm.v<N>.pte` as the previous model.
- Run the phone checks: `check_all.py --only plans,agent,answers,model_tools,speech,photos`.
- Each day, walk through the full kid flow in Hindi and English: Learn, practice, chat, voice, page scan, copy
  check, memory, settings. Also go offline, kill and reopen the app, and run a 15-minute session.
- Record per-screen latency and the local crash log, and fix what breaks.
- Open app gaps: Hindi questions about English chats; 5 of 24 rewordings missed by the answer bank; repeated
  questions in memory.

**Days 11–12: SDK step 5**
- `AnuLM.create(context)` and a sample app that uses only the SDK (`FULL_STACK_PLAN.md` step 5).

**Days 13–14: Second round where still under 90**
- Train another round on whichever target is still short.
- Final scoring on the fresh sets. Freeze the model.

**Day 15 (31 Dec): Release candidate**
- Release APK (R8) on the OPPO and the production checklist (`PRODUCTION_READINESS.md`).
- One report with every number, its set and its date. Push only if Pawan says yes, and only to the backup branch.

## Log

- **17 Dec, DPO v1** (v11 + all 2,573 pairs, whole answers, 400 steps):
  - Reasoning test fell 66.0 → **54.9%**. It lost the "=" in calculator steps (`<<6 * 4>> कुल 4`).
  - The model alone picked the right tool more often: 53 → 55/65. The app planner went 64 → 63/65.
  - Rejected. The rest of its scoring was stopped.
- **17 Dec, DPO v2** (v14 + reasoning pairs only, scored from the first differing token, 4,000 calculator rows
  replayed, nll 1.0, 300 steps):
  - Validation 73.2%, the same as v14. No gain; not kept.
- **17 Dec, copy rule** (`calc_steps.copy_final` / `CalcSteps.copyFinal`, commit c056ddb):
  - The answer after the last step states the calculator's result. Chosen on the validation set,
    `data/reasoning/calc_v12/val_eval.jsonl`: 557 questions converted from `validation.jsonl`, and the grader
    accepts every reference answer.
  - Validation: v11 74.3%, v14 73.2 → **79.9%**, DPO v2 73.2 → 79.9%. 0 right answers broken (one lucky v14
    answer, right number from a wrong step, now reads the step's number).
  - **Test, applied once** (144): v11 66.0 → **70.1%**, v14 77.1 → **79.9%** (115/144). 90% needs 130.
  - Validation by kind (v14 + rule): **order 46%**, clock 76%, weekday 81%, total 86%, money 90%, diff 89%,
    multiply 100%, share 100%. Next: the order kind.
- **17 Dec evening, calculator checks** (commits 9744c3f, bfbc72e; `calc_steps.check_step` / `CalcSteps.checkStep`).
  Before the calculator runs a step, it is checked against the question:
  - order: misspelt names put back to the question's names; the end (first/last) set by the question's word
    against the facts' one trait word;
  - weekday: a start day the question never names, or a misspelt Hinglish day, put back to the day it names;
  - clock and weekday: a made-up number put back to the one question number left unused;
  - first step of a sum: a miscopied number (1123 for 1255) put back to the unused question number of the
    same length it differs from least.
  - Validation order (112), v14: 46% → **79.5%**. Validation (557) with the order and day checks: 79.9% → **87.1%**.
  - **Test, once, with the order and day checks** (144), v14: 79.9% → **88.9%** (128/144). money 75, multiply 96,
    clock 88, weekday 88, order 96, compare 92; Hinglish 81%.
  - App: word problems now go to the calculator before page and pack passages (the phone sent "Mohan is taller
    than Gita…" and Hindi money/multiply questions to unrelated passages). Forcing the answer to open with "<<"
    was tried and reverted: it broke tokenisation (14 × 25 became 14 / 25).
- **17 Dec, phone check** (OPPO, v11 on the phone, `--es study words,demo,chats`): no crash; chat, page scan, copy
  check and voice ran for every subject in en and hi; memory and past chats work. Word problems 5/8: English money
  stopped after one subtraction, both order questions had no step (v11; v14 always writes one).
- **Validation (557 + 88 compare) with every check, v14**: **93.0%** (600/645; 518/557 without compare). clock 92, compare 93,
  diff 98, money 98, multiply 100, order 79, share 100, total 98, weekday 91; en 97, hi 89, hl 92.
- **17 Dec, UI** (a8c6769): the four tools on the first home screen; a repeated question shown once on the memory screen.
- **Night 17–18 Dec**: v15 = v14 + calc_v15 data (REVIEW_calc_v15.md), trained and scored by
  `experiments/reasoning/run_v15_night.sh`. Tool-choice misses of v14 (model alone, 13 of 65) for Days 4–6:
  set_timer taken as calculator (3) or reminder (2), datetime and answer taken as unsupported (2 each).
- **18 Dec, export** (3c20d5e): ExecuTorch export venv `C:/Users/mobirizer/.venvs/et151` (Python 3.14, torch 2.14 CPU,
  executorch 1.5.1, tokenizers 0.22.2). Smart App Control blocks a Python 3.11 torch, tokenizers 1.0, the ExecuTorch
  runtime DLLs and flatc.exe; the export needs none of them. v14 exported (508 MB) with parity 100% (g=0 and g=1).
- **18 Dec, tool choice** (4e85f4b): `build_toolchoice_v16.py` (REVIEW_toolchoice_v16.md): 1,104 train / 346
  validation rows for set_timer, datetime and answer with contrasts; held-out templates; leak check incl. containment
  (26 of 132 templates dropped). Model alone on its validation (CPU, `score_toolchoice.py`): v14 58.7%, v11 59.8%.
  Training mode `v16` = v15 + these rows (not started).
- **18 Dec, calculator checks** (b9bb78b): order chains solved from the question's facts; unreadable weekday and
  clock steps rebuilt from the question. On v14's saved validation replies: +33, 0 lost (estimate; real run
  `logs/dpo/val_v14_checks4.jsonl` on CPU). The night chain's v15 validation and v14 test pick these up.
- **18 Dec, validation (real, CPU) v14 with the order/weekday/clock checks: 98.1%** (633/645, 0 lost; clock 100,
  weekday 100, order 98, compare 93; en 100, hi 98, hl 97). snap_compare (yes/no compares follow the question's
  numbers and word) fixes 6 of the 12 left on the saved replies, 0 lost: about 99.1% (estimate).
- **18 Dec, v14 vs v15 (validation only)**: reasoning val_all (645, every check, GPU): **v14 99.1%**, v15 97.7%
  (v15 lower on order 96, money 96, weekday 97, clock 98). Tool choice (toolchoice_v16_validation, 346, model alone):
  v15 61.0%, v14 58.7%. Picked **v14** (reasoning is the main target; already exported, parity 100%).
  Test sets, reported after the pick: v14 reasoning test 97.2% (every check); v15 multi-step test 94.5, fresh 95.0.
- **18 Dec, OPPO install**: v11 kept as `anulm.v11.pte/json`; v14 + the app with every calculator check installed.
  check_all: plans 342/342, agent 342/342 (live path 336/342), answers 15/15, model_tools 63/65 (v11 build: 62/65),
  speech WER en 12.9 / hi 43.1, photos 23/23; no crash. Study run (words, demo, chats): two word problems wrong
  first ("6 * 6" for 6 rows of 8; "450 - 120" stopping before the 75); fixed in e1f7e05 (validation 99.1% before and
  after, 0 lost); after the fix words 8/8, demo 35 items all answered, chats memory right.
  Left open: with no book open, "What is a magnet?" goes to the model's free answer (made up); with the book open it
  is answered from the book. Next: send study questions to book search when no book is open.
- **18 Dec, routing and app**: free chat searches every pack (demo packs too) unless the child asks for writing
  (deb38b1); Hindi ear (indic-lekhan) for the mic and in check_all: Hindi WER 23.9% vs the model's ear 43.1%
  (3bd6678). UI: read-aloud setting, "आज का पाठ" card, copy-check hint and rewrite prompt; then a redesign pass
  (80f8347, faa5125): bright look by default (the OPPO is set to dark), Today's lesson as a gradient hero card,
  lettered answer cards in practice, coloured Ask suggestions. Screenshots in docs/ui_shots/v14_before, v14_after.
- **18 Dec, v16 (v14 recipe + tool-choice rows, 2800 steps)**, validation only: reasoning val_all **98.3%**
  (634/645; v14 99.1%: 6 lost — 2 garbled Hindi order chains, a weekday, a clock, a diff, a compare — 1 won);
  tool choice (toolchoice_v16_validation, 346, model alone) **87.0%** (v14 58.7%, v15 61.0%).
  Picked **v16**: both targets over 90% only with v16; +28 points on tool choice for -0.8 on reasoning.
  v14 is kept on the phone as `anulm.v14.pte/json`. Reasoning test, reported after the pick: v16 97.9% (v14 97.2%).
- **18 Dec, OPPO with v16** (export parity 100%; v14 kept as `anulm.v14.pte/json`; app at faa5125): check_all
  plans 342/342, agent 342/342 (live 336/342), answers 15/15, **model_tools 64/65** (v14 63/65; median 965 ms,
  max 13.9 s), speech WER en 12.9 / hi 43.1 (Hindi ear 23.9), photos 23/23; no crash. Study run: words 8/8, demo all
  answered, copy checks with hints, chats memory right. Seen: "Why do plants need sunlight?" with no book open gets
  a book passage on living things (search picks a near passage, not about sunlight) — next for vector search.
- **18 Dec, Hindi and English**: order steps rebuilt from the facts when garbled: v16 validation **98.9%** (638/645,
  +4, 0 lost; Hindi 96 -> 98). Hindi speech on the OPPO, FLEURS hi dev 120 clips (validation): Hindi ear WER 28.2%
  (folded 26.6), model's ear 41.9% — the baseline for Hindi speech work. New "English सीखो" section (244f8a8):
  listen and say, Hindi to English, 8 voice role-plays; on the OPPO the mic opens after the phone speaks; Hindi
  heard is told apart, and the mic stops opening by itself after two misses. Plan for AnuLM judging pronunciation:
  docs/PLAN_AUDIO_PRONUNCIATION.md.
- **18 Dec, to-do lists on the phone**: new "मेरे काम" screen (home card): today's lesson steps with their ticks,
  the child's own tasks (add, tick, remove; kept in files/todo.json, offline). Team builds have a second tab
  "AnuLM टीम" with the work plan (26 tasks, 7 done), seeded from assets/todo_team_v1.json and kept in step with
  docs/TODO.md — the to-do list used from now on. Tested on the OPPO; 298 JVM tests pass.
- **18 Dec, pronunciation step 1 (no training)**: AnuLM scores each word of the sentence the child was asked to say
  (teacher-forced log-probability), plus pauses. Chosen on speechocean762's train half only (feature lp, threshold -6.2,
  logs/pron/choice.json), then the 2,500 test sentences scored once: bad-word AUC **0.856** (the app's old
  hear-then-match check 0.795); at 10% of good words flagged it catches **51%** of bad words; at the app's own flag
  rate it catches 87.6% (app 87.3%). Sentence accuracy r 0.44; fluency vs pauses r 0.55. On the OPPO: phone and PC
  word scores r 0.992, +0.67 s per sentence; the English section now says "🔈 और साफ़ बोलो: …" for words heard right
  but said unclearly. Sound-level slips (sank/thank) are left for step 2.
- **18 Dec, code review and retrain notes**: docs/DATA_REGISTRY.md (every dataset of the retrain chain, generated by
  experiments/chain_datasets.py: 156 GB, 5 folders still in the other checkout), docs/DEPLOY.md, docs/RETRAIN_TIME.md
  (adapter 4-5 h, post-training about 1 day, 400M from scratch about 8-10 days, 1B about 3-4 weeks). 7 training sets
  added to datasets/registry.json (0 test leaks). Planner calculator no longer hangs on "9^9^9" (safe evaluator).
  v17 (Hinglish tool choice) training started.
