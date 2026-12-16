# Overnight log, 2026-12-15

Running log of the agent work on the GPU PC. Local commits only, nothing pushed, the phone untouched.

## Where it starts

| model | chat, 109 clean questions vs released | 292 test commands | fresh unseen commands (target 70%) |
|---|---|---|---|
| released Omni | 0 | n/a | n/a |
| phone today (omni_tools) = one-file, adapter off | +1.28% (95% 1.00 to 1.55; limit 1.42) | 40.8% (phone planner) | 36.9% |
| v3 = one-file, adapter on | +1.53% | 79.1% | 74.6% |
| v4 (not kept) | +1.51% | 72.9% | 69.5% |

The one-file model (301d4cd, `mobile/out/anulm_omni_onefile.pte`, 508 MB) runs chat with the adapter
off and tool calls with it on, so the chat gate holds by construction and the adapter is free to train
for tool calls alone. Goal set for the agent: above 85% on fresh commands.

## Log

- 05:40 v5 started: `run_agent_multistep.sh v5`, adapter-only (no chat limit), tool tasks 0.55 of the
  mix, learning rate 2e-4, 1,500 steps; then the test and fresh sets (`logs/agent_multistep/v5_chain.log`).
- 05:45 Miss analysis of v3 (`logs/agent_distill/v6_miss_analysis.md`): misses split about evenly between
  "calculate and write it down" commands (no Hindi or Hinglish note traces in training at all) and
  two-action commands (second action first, wrong tool, Hindi "unsupported" for the torch). In 21 of
  80 logged misses the model alone was right but the route took the phone rules' worse arguments.
- 05:45 v6 data: v3 + 5,134 traces from reviewed wording only (`data/omni/multistep_train_v6.jsonl`,
  uncommitted until the owner's review), decontaminated against test and fresh sets (0 matches).
  v6 training queued to start when v5 ends. A route fix (take the model's plan when its tools match
  the phone plan's) is being built test-first in both ports; estimated +2.5 to +3 points.
- Only new wording (needs the owner's review) can teach Hindi/Hinglish "note the answer" and Hindi
  "फ्लैशलाइट": proposals in the analysis, not generated.
- 05:48 Route fix committed (93e3e87): on the phone route the model's loop plan is taken when its tools
  equal the phone plan's, every step parses and no value is empty; both ports, 44 Python and 75 Android
  tests pass. The evaluator now logs every miss and every trace; `rescore_route.py` gives the old-rule
  and new-rule scores from one run, so v5 and v6 are reported both ways.
- 07:11 **v5 done (1,500 steps, 92 min).** Phone route, new rule: test **91.8%** (v3 79.1%), fresh
  **90.3%** (v3 74.6%). Old rule: 88.0% / 85.7%. Model alone: 83.9% / 84.9%. Fresh by language
  (new rule): English 96.4%, Hindi 87.3%, Hinglish 83.7%; two-action commands are the weak kind (83.3%).
  The route fix gains 14 and loses 3 traces on test, 16 and 3 on fresh. Chat is unaffected by design
  (adapter off = the tools model). The script's exit 127 came from editing it while it ran; training
  had finished with all nine tasks loaded.
- 07:30 v6 started on the GPU. The one-file export with v5's adapter is running on the CPU.
- 07:30 The OPPO is being unplugged (owner, voice). Adapter tests move to the installed emulator
  `anulm_test` (Android 15 x86_64, which runs the arm64 app). It booted in 21 s; the rebuilt app (route
  fix included) is installed there. Every adb call sets ANDROID_SERIAL=emulator-5554, so the phone is untouched.
- 07:35 One-file export with v5's adapter (`mobile/out/anulm_omni_onefile_v5.pte`, 508 MB): adapter off
  is bit-identical to today's tools model; the exported graph matches eager exactly for both gate values;
  adapter on vs v5 fp32 differs by mean 0.55 logits, argmax 92.7% (quantisation noise, as for v3).
- 08:23 Emulator, v5 one-file model, app with the route fix:
  - model_tools: 62/65 right tool (the phone had 65/65 on the tools model). Misses: "add new email address
    and send email" -> unsupported; a Hindi calendar sentence -> answer; "sum of four and six" ->
    calculator twice.
  - answers: content right on all 15; 8 "fail" only on the time limit (emulator: calc 12-14 s, reading
    50-200 s). The emulator translates the arm64 app on the PC CPU, so speed and memory numbers there say
    nothing about the phone.
  - agent: timed out at 900 s; re-running with a 10x limit.
- 09:44 **v6 done** (v5's settings on v3 + 5,134 traces from reviewed wording; 1,500 steps, 102 min).
  Phone route, new rule: test **91.8%**, fresh **91.8%** (v5 90.3%). Model alone 86.0% / 88.5% (v5
  83.9% / 84.9%). Fresh: English 96.4%, Hindi 89.8%, Hinglish 85.7%; two-action 85.6%, answer-copy
  97.3%. v6 is the candidate. Caveat: its extra data (`compose_extra_v6.py`) is uncommitted until the
  owner reviews it, as the dataset rule requires. One-file export of v6 running.
- 10:45 **The owner chose v6 for the demo** (relayed: "v6 चुनो"). Plan row added. The v6 one-file export
  passes the same checks as v5 (adapter off bit-identical; graph equals eager; adapter on argmax 95.6%
  vs fp32). The v5 agent suite on the emulator was stuck at its first command after 2 h and was stopped;
  v6 is now on the emulator (model_tools, then agent, 12x time limits). v6's extra-data script stays
  uncommitted: choosing the model is not the data review.
- 10:45 v7 started on the GPU: v6's data and settings trained to 2,500 steps.
- 11:30 The owner delegated the dataset review to me (typed in this session). v6 agent data reviewed
  (f4e93be, `mobile/agent/distill/REVIEW_v6.md`): stricter near-duplicate rule (catches 50/50 test
  messages with "please" added, was 15/50) found 35 extra and 59 v3 traces too close to test messages;
  fixed ungrammatical joins (`could you 40 plus 2400`); 7 T_EXTRA templates that reword held-out ones
  dropped; 313 traces whose day-part contradicts the hour; frames capped at 150. Extra 5,134 -> 3,823.
  The v6 model was trained on the data before this review.
- 11:30 v7 (pre-review data) stopped at step ~250; the GPU waits for the final clean data (v3 part also
  being cleaned, `a_time` and the "one and a half hours" timer parser being fixed in both ports).
- 11:30 Memory audit (read-only): the model is single-turn; notes, chats and reminders are saved as files
  but never fed back to it; no user facts, contacts or saved routines. Reasoning-dataset shortlist in
  `docs/REASONING_DATASETS.md` (6585f19): ~1.2B tokens, 7.6 GB, nothing downloaded.
- 12:40 Agent data review pass 2 (8bbab2b): v3 part cleaned too (59 near-duplicates of test messages,
  295 time flaws, 627 repeated requests); `find_seconds` ("one and a half hours" was 30 min) and
  `a_time` fixed in both ports, test-first; final v6 data 10,749 traces. Math review (df1c17c): Orca
  English 80,000 -> 6,712 (gold-verified only), Hindi math 84,083 -> 16,504, worked 35,567 -> 21,593;
  0 eval overlaps; strict FineMath loop filter kept.
- 12:40 **v8 started on the GPU**: v6's settings on the reviewed data (v3/v5/v6 scores were slightly
  inflated by the 59 near-duplicates; v8 gives the honest number).
- 12:40 Multi-query (84edf6b, c1138e3, `docs/MULTI_QUERY.md`): definition, 591-message eval; full plan
  right: phone rules 41%, with v6 63%. Weak: conditionals (v6 21%), knowledge questions dropped, same
  tool twice, 3 parts. 4,393 training traces from reviewed wording. Planner fixes P1/P3/P5/P7/P8/P10
  being made test-first in both ports.
- 13:20 Planner fixes (167e7ce), both ports, test-first: same tool twice with different arguments,
  "that/this" no longer a false reference, Hinglish answer references, conditionals -> no action,
  per-part calculator values, "guna", new joining words, knowledge-question parts kept. Multi-query
  eval without a model 41% -> 47% (conditionals 50 -> 100, Hinglish 54 -> 64), none worse; multistep
  rules-only 30.1% -> 46.9%. Python 391 pass (6 old torch-compile failures unchanged), Android 87/87.
- 13:20 v9 data = reviewed v6 + 4,466 multi-query traces (15,215 traces, merge_train leak checks: 0
  dropped). v9 (1,800 steps) queued after v8; both then scored on the multi-query eval on the GPU.

## v6 on the emulator (one-file .pte, adapter on)
- model_tools: 61/65 right tool (v5 got 62/65). Misses: m12 Hindi "add sugar to the to-do list" -> answer; m15, m33, m45 as with v5.
- suite_agent: no result. It timed out after 3 h, because the emulator translates arm code and runs 10–30x slower than the phone. Timing numbers from the emulator are not meaningful.
- v8 (reviewed data): step 1200/1500, eval score 0.9084 at step 1100.

## v8 (reviewed data) vs v6, 15:10
| model | test | fresh | fresh "calc then save" (answer-copy) |
|---|---|---|---|
| v6, re-scored with today's planner code | 91.8% | 92.1% | 98.0% |
| v8 | 88.7% | 87.1% | 87.1% |
- v8 is worse. On 16 fresh "calculate, then write it down / नोट कर लो" commands, v6 saves a note but v8 opens an SMS after the calculator.
- Cause: after a calculator step the data opens an SMS about 7x as often as it saves a note (2,249 vs 326 after review, 2,789 vs 435 before). Every note example uses only the words "note" or "save". None says "write it down", and none uses a Hindi phrase. The review did not cause this; the gap was already in the templates.
- Decision: v6 stays the demo model. Fresh wordings are NOT copied into training. The fix belongs in new reviewed templates (several natural ways to say "save it", in all 3 languages), checked against the near-dup rule.
- v9 (v6 reviewed data + multi-request data) has been training since 15:07.

## v10 data: calc -> note in all three languages (15:40)
- Root cause of v8's note misses: compose_traces.REF has one add_note template per language, but the Hindi and Hinglish ones (REF 7, 10) and English "note it down" (REF 4) are test-only. So training showed "save the answer as a note" only in English, with one wording.
- compose_note_v10.py adds 9 new train-only templates, 3 per language (e.g. "and add the result to my notes", "और नतीजा मेरे नोट्स में सेव कर दो", "aur result mere notes mein save kar do"). None uses held-out or fresh wordings; a phrase check found 0 hits.
- Kept 802 traces: en 275, hi 179, hinglish 348. All the v6 checks ran: the phone's parsers, the decoder, exact and near-duplicate checks against test, fresh and multi-query eval (0 near hits), flaw, same-request (486 dropped) and the frame cap. An independent recompute of all 802 numbers found 0 wrong.
- multistep_train_v10.jsonl = v9 + these = 16,017 traces / 48,555 rows. v10 (1,800 steps) is queued after v9 and its scoring; it will be scored on test, fresh and multi-query.

## v9 failed, v10 running (15:50)
- v9 crashed with CUDA out of memory at about step 60 (15:29). Cause: I ran the v6 re-score on the same GPU while v9 was training. Rule from now on: no GPU evals while training runs; use CPU or wait.
- v9 is not re-run. v10 = v9's data + the 802 note traces, so v10 answers the same question. v10 started 15:49 (1,800 steps, about 2 h 40 min with scoring).
- Multi-query, model alone (591 messages): v8 66% full plan vs v6 63%. chain 95 vs 92, three parts 75 vs 61, independent 97 vs 92. Still weak: chain_plus 0% for both (calc -> send/note -> third action), conditional 29 vs 21, two_questions 34 vs 36.

## Pawan's three tasks (typed, 17:00) and safeguards (17:55)
- Reasoning set: downloading (fetch_reasoning.py; 81 files, 7.61 GB, pinned revisions, sha256 in data/reasoning/raw/DOWNLOADS.json). OpenMathInstruct-2 left out. Not yet filtered or used.
- Notes search (memory item 1): b120f03. "find my note about X", Hindi and Hinglish forms; Latin and Devanagari spellings match. Golden plans unchanged (342/342). Python 405 pass, Android 91/91.
- v6 on the OPPO: new app build (current code) plus anulm_omni_onefile_v6.pte, sha256 checked; the old model is kept as anulm.before_v6.pte. Phone: answers 15/15, model_tools 59/65; agent suite running.
- compare_to_baseline.py: every new model against v6 on the fixed sets; FAIL on a drop. It catches v8. Run it on v10 when it is scored.
- gpu_guard.py + TRAINING.lock: GPU evals refuse to start beside a training run.

## Memory, phone results (18:40)
- Contacts and past-chat memory (Pawan: "हाँ, शुरू करो", relayed with his words), 9cd451f, phone only:
  - save_contact keeps a name and number in people.json, and it can be undone.
  - "remember that X" is saved as a note.
  - search_chats finds past questions, with their date.
  - A call or SMS to a name without a number finds the number when tapped: saved people first, then the phone's contacts. The contacts permission is read-only and is asked on first need; the app has no INTERNET permission.
- OPPO with v6 (17:30):
  - answers 15/15; speech: English WER 12.9%, Hindi 43.1%; photos 23/23.
  - model_tools 59/65.
  - The agent suite timed out at 900 s (265/342 done); it is re-running with a 1 h limit.
- The 2 new model_tools misses came from the 167e7ce multi-query fixes, not v6: m19 (the "ask …" part after an email) and m10 (a list split into two notes). Fixed in both ports (5512db2). Golden plans and the rules-only scores are unchanged.
- v10: step 1225/1800 at 18:40. My CPU work slowed it; scores expected about 20:00.

## New app on the OPPO, v6 (Pawan: "हाँ, OPPO पर install", relayed with his words)
- Installed 9f43a05 + 5512db2 build; v6 .pte unchanged (0421143324f2bddb), notes and chats kept.
- model_tools 61/65 (was 59/65): m10 and m19 fixed; left m12, m15, m33, m45 (as on the emulator).
- answers 15/15. agent: plans 342/342 match the PC, model tool-call path 336/342 (first full run; the hang on e07 is fixed).
  Live misses: c33, c47, h24, wr-06, v05, pg15 — model-path choices, to look at with v10.

## v10 results (vs v6 on the same planner code)
- multistep test 91.1 (v6 91.8), fresh 91.4 (92.1); answer-copy fresh 98.0 = v6 (v8's drop fixed).
- multi-query model full 81.4 vs v6 re-scored now 65.1 (+16.2): chain_plus 96.7 vs 1.7, three_parts 94.7 vs 69.3, same_tool 87.4 vs 68.0.
- Gate FAILS on two_questions 30.4 vs 35.7 (-3 of 56: calc + date/time). Hindi two-actions -2.5 on both sets.
- Not exported; waiting for Pawan's call. Report: logs/agent_distill/compare_v10_vs_v6_now.md

## 2026-12-15 — multi-request rules, fresh check, reasoning with calculator steps

- Multi-request commands (v10, same model answers, app path): main set (591) **94% fully right, 97% right
  tools** (was 81.4% / -). Rules alone (no model): 59% full, 66% tools. Hand-written fresh set, 72 commands
  never used for tuning (tools-only gold): **96% right tools** (71% before today's general rules).
  Two-question commands: right tools 100% (the gate's 30.4% was the old split rule).
  Rules (both ports, 072b67f): commas, one reminder/list item about two things, "bolo/tell" after a call,
  two timers in one unit, "when I reach…" conditionals.
- Reasoning: AnuLM 7.6% on the 144-item set. New: calculator steps (<<expr=result>>), the model picks
  numbers and operation, a calculator does the sum (calc_steps.py / CalcSteps.kt). Data
  build_calc_train.py: 10,229 rows, 9 kinds x 3 languages, test set kept out, reviewed
  (REVIEW_calc_train.md). v11 = v10 agent data + this, training now; then reasoning --calc,
  multistep and multi-query are scored by logs/agent_multistep/runcopy/z/chain_v11.sh.
- Python 419 pass; Android 106/106; plans 342/342. Nothing pushed.

## 2026-12-15 night — study tutor basics (Pawan's typed request), v11 training

AnuLM is now an offline, free study tutor for CBSE / Bihar Board class 9-10 maths and science.
All five basics are in the app as first versions (commits 10baa00..33ccb02, backup branch
backup/edtech-2026-12-15):
1. Hands-free voice: VAD loop, barge-in, echo canceller (Vad.kt, LiveVoice.kt).
2. Page scan: ML Kit Devanagari OCR, page as reading context, never saved (PageText.kt, Ocr.kt).
3. Copy check: line-by-line maths check by putting in the right answer, first mistake, marks in code (CopyCheck.kt).
4. Read-aloud: word alignment, words per minute, pauses (ReadAloud.kt).
5. Animation: JSON scene + JS canvas engine, 8 templates (assets/anim/engine.html, Anim.kt).
Licences: edtech/licences.json + anulm/data/licences.py; private eval (50 items) in data/edtech/eval_private,
hashes only in git. Not yet tried on the OPPO: install after v11.

## 2026-12-16 01:55 — v11 scored, exported, on the OPPO

- v11 = v10 agent data + calculator-step reasoning (2,000 steps, best held score 0.8244).
- Reasoning (144 items, calculator on): **66.0%** (v10 7.6%). money 75, multiply 83, clock 92, weekday 50,
  order 29, compare 67; en 62, hi 77, hl 58. Training data covers the same 9 kinds (script-made, test
  questions/numbers/wordings kept out), so part of this is the kinds, not general reasoning.
- Multi-step test 93.2 (v10 91.1), fresh 95.0 (91.4). Multi-query main: model full 94, tools 97 (= v10);
  fresh 72: tools 96 (= v10). No drop.
- Export mobile/out/anulm_omni_onefile_v11.pte: exported graph = one-file model (100% argmax, max diff 0).
- OPPO: v11 active (anulm.pte), v10 kept as anulm.v10.pte, v6 backup kept. App build with the five study
  features installed; starts, no crash.
- check_all on OPPO: plans 342/342, agent 342/342 (live 334/342), answers 15/15, speech WER en 12.9 /
  hi 43.1, photos 23/23. model_tools 62/65 (v10 61/65) = FAIL on the 63/65 bar from 2026-12-10.
  Misses: m15 "add new email address and send email" -> unsupported; m32 Hindi "notification for a game"
  -> unsupported; m45 "sum of the two numbers four and six" -> two calculator calls.
- Report: mobile/eval/out/check_20261216_015052.md

## 2026-12-16 day — Offline mode from Hugging Face, study features on the emulator, learning-first app

- OPPO: latest build installed with v11, opens without a crash (07:32).
- Hugging Face: v11 phone files uploaded to toonist/AnuLM-Omni-400M/phone (commit 740024a, Pawan's
  yes, public repo he chose). Offline mode points there; emulator download over the internet: pause,
  resume, sha256, load all fine (~1.5 MB/s).
- Emulator study check (`--es study all`, mobile/eval/study): fixed the blank animation (negative frame
  time), copy check misreads (question line, low-confidence lines), page questions (Hindi vowel-sign
  OCR, danda for I, page before the action planner), wrong sums (trig, current, zeroes now in code).
  Read-aloud 22/23 words; hands-free turns heard, answered and read aloud.
- Learning-first app: study home, study mode, StudyPack + Class 10 maths pack (own content), "पक्का
  नहीं" guard, early speech. Knowledge cards: 12 outdated facts fixed (data audit). make_chat_v7 for
  the retrain. Status and next steps: docs/LEARNING_APP_PLAN.md.
- Emulator voice timings are not meaningful (recognition 10 s for 2.5 s of audio while v12 trains);
  measure on the OPPO.

### v12 (calculator-step reasoning adapter), scored 10:28

| check | v11 | v12 |
|---|---|---|
| reasoning, all | 66.0% | **77.1%** |
| money / multiply / clock | 75 / 83 / 92 | 79 / 88 / 92 |
| weekday / order / compare | 50 / 29 / 67 | 67 / 46 / 92 |
| multi-step test | 93.2 | 91.8 |
| multi-step fresh_s41 | 95.0 | 93.9 |
| multi-query main (full / tools) | 94 / 97 | 94 / 97 (same) |
| multi-query fresh (tools) | 96 | 94 |

Word problems up 11 points; phone commands down 1-2 points. Not exported (rule: export only if
nothing drops). Pawan to decide; v13 (toolkit data, experiments/toolkit) is the planned fix for the commands.
