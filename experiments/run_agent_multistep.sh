#!/bin/bash
{  # bash reads this whole block before running it, so editing the file during a run cannot break that run
# Multi-step agent, Phase 4 of mobile/AGENT_DISTILL_PLAN.md: LoRA on ckpt_omni_tools.pt (the phone's model).
#
# Why this recipe:
# - LoRA (--lora-r), attention only, base and projectors frozen: rounds 2 and 3 of full tool training
#   both failed the chat gate (<= 3.30; the kept model is at 3.2915). docs/RESULTS.md 29: LoRA learns
#   about half what a full fine-tune does here; that is the trade wanted, chat has 0.26% of headroom.
# - The new task (multistep, 2,922 rows from 974 reviewed rewordings) next to every task the gates
#   measure, as replay: chat, reading, intent, both speech tasks, captions, VQA, single-step toolcall.
# - --max-ratio: a checkpoint is kept only while chat held-out stays within 0.2% of its start (the
#   gate allows 0.26%), and the others within the margins their gates leave.
# - Smoke 1 (lr 2e-4, no distillation; logs/agent_multistep/smoke.log): multistep held-out loss
#   0.841 -> 0.115 in 60 steps, but chat +0.56% (limit 0.2%) and single-step toolcall +6.5%. So
#   chat and toolcall are distilled toward the starting model (--distill: KL to the frozen
#   ckpt_omni_tools.pt on their answers), and the learning rate is halved to 1e-4.
# - Probe 1 (120 steps, no limits): 57.9% of test traces fully right (phone today 40.8%), answer-copy
#   66.2%, but two-action 49.3% (phone 70.8%); chat held-out by the gate's own measure 3.3066 (gate
#   3.30). Putting the original router bias back gave 3.3034: under LoRA the router bias is now kept
#   (omni_train.balance_router). For the rest, chat's share of the mix goes 0.25 -> 0.40 (distilled,
#   so every chat batch pulls toward the original), and the run is longer for two-action commands.
# - Probe 2 (240 steps): chat gate passes (3.2978), but 58.2% of test traces (59.6% after the
#   decoder and parser fixes), flat from step 120: too little two-action data (~600 traces) for the
#   held-out phrasings. The full run trains on data/omni/multistep_train_v2.jsonl (merge_train.py):
#   reviewed rewordings + composed originals + compose --extra 23 and its rewordings. With ~4x the
#   data, 1,200 steps and multistep's share 0.22 -> 0.30 (chat 0.40 -> 0.36, still the largest).
# - The multi-step test traces are NOT the held-out set here: they decide the gate in Phase 5, so
#   checkpoint choice must not see them. multistep holds out 2% of its training rows instead.
#
#   bash experiments/run_agent_multistep.sh smoke    # 60 steps: does it learn, does chat hold
#   bash experiments/run_agent_multistep.sh probe    # 120 steps, no --max-ratio: a measurement only,
#                                                    # never released (how much chat moves per unit learned)
#   bash experiments/run_agent_multistep.sh          # the run
#   bash experiments/run_agent_multistep.sh v3       # round 2 (below)
#
# Round 2 (v3), after the full run's step-200 checkpoint (the only one inside --max-ratio):
# - English ASR failed its gate (WER 9.5 > 9.0; phone model 8.6): asr_en drifted +0.6% in held-out
#   loss and nothing limited it. Now --max-ratio asr_en=1.003 and asr_en's share 0.05 -> 0.08
#   (from multistep 0.30 -> 0.27).
# - On single commands the model wrote the same call twice (16% of 600 single-step validation
#   commands taken over by the loop; logs/agent_distill/single_split_noguard.json): it never saw a
#   one-step trace. v3 = v2 + 2,500 one-step traces (compose_traces.py --one-step: a reviewed
#   single-step row, its result, `done`). The app also refuses a loop plan that repeats a tool.
# - 600 steps, eval every 50: the full run's last usable point was step 200 of 1,200.
export PATH="/usr/bin:/bin:$PATH"   # before dirname: a detached Git Bash has no MSYS tools on PATH
cd "$(dirname "$0")/.." || exit 1
# The GPU is training: GPU evals refuse to start until this run ends (mobile/agent/distill/gpu_guard.py;
# v9 crashed out of memory on 2026-12-15 when two evals ran beside it). Holds the Windows pid of this shell.
LOCK=logs/agent_multistep/TRAINING.lock
mkdir -p logs/agent_multistep && { cat /proc/$$/winpid 2>/dev/null || echo $$; } > $LOCK
trap 'rm -f $LOCK' EXIT
P=${ANULM_PY:-/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}   # ANULM_PY overrides the training interpreter
MODE=${1:-full}
MULTI=data/omni/multistep_train_v2.jsonl; MW=0.30; CW=0.36; AW=0.05; LR=1e-4
LIMITS="--max-ratio chat=1.002 --max-ratio vqa=1.01 --max-ratio read=1.02 --max-ratio intent=1.05"
if [ "$MODE" = smoke ]; then
  OUT=ckpt_agent_multistep_smoke2.pt; STEPS=600; EXTRA="--stop-after 60 --eval-every 30 --log-every 10"
elif [ "$MODE" = probe ]; then
  MULTI=data/omni/multistep_reworded_train.jsonl; MW=0.22; CW=0.40     # probe 2 as it ran
  OUT=ckpt_agent_multistep_probe2.pt; STEPS=600; EXTRA="--stop-after 240 --eval-every 60 --log-every 20"; LIMITS=""
elif [ "$MODE" = v3 ]; then
  MULTI=data/omni/multistep_train_v3.jsonl; MW=0.27; AW=0.08
  LIMITS="$LIMITS --max-ratio asr_en=1.003"
  OUT=ckpt_agent_multistep_v3.pt; STEPS=600; EXTRA="--eval-every 50 --log-every 25 --resume"
elif [ "$MODE" = v5 ]; then
  # One-file design (301d4cd): the adapter runs only for tool calls and multi-step steps; chat,
  # reading, speech and photos run with it off, i.e. on ckpt_omni_tools exactly. So chat no longer
  # limits the adapter: no --max-ratio, chat replay only as a light regulariser, twice v3's
  # learning rate, more steps, tool tasks dominant. Judged by tool scores alone.
  MULTI=data/omni/multistep_train_v3.jsonl; MW=0.55; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  OUT=ckpt_agent_multistep_v5.pt; STEPS=1500; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v6 ]; then
  # v5's adapter-only settings on v6 data: v3 + 5,134 traces composed from reviewed wording only
  # (mobile/agent/distill/compose_extra_v6.py, logs/agent_distill/v6_data.md), aimed at v3's misses.
  MULTI=data/omni/multistep_train_v6.jsonl; MW=0.55; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  OUT=ckpt_agent_multistep_v6.pt; STEPS=1500; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v7 ]; then
  # v6 trained longer: does the adapter still gain past 1,500 steps? Same data and settings.
  MULTI=data/omni/multistep_train_v6.jsonl; MW=0.55; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  OUT=ckpt_agent_multistep_v7.pt; STEPS=2500; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v8 ]; then
  # v6's settings on the reviewed v6 data (8bbab2b: 10,749 traces, v3 part cleaned too, no
  # near-duplicates of test/fresh messages, no time/timer flaws). v6 itself was trained before the review.
  MULTI=data/omni/multistep_train_v6.jsonl; MW=0.55; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  OUT=ckpt_agent_multistep_v8.pt; STEPS=1500; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v9 ]; then
  # v8 + multi-query traces (compose_multiquery.py s71, 4,466 traces: same tool twice, three parts,
  # chain + action) after the planner fixes of 167e7ce; merged with merge_train's leak checks.
  MULTI=data/omni/multistep_train_v9.jsonl; MW=0.55; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  OUT=ckpt_agent_multistep_v9.pt; STEPS=1800; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v10 ]; then
  # v9 + 802 "calculate, then save as a note" traces in all three languages (compose_note_v10.py):
  # v8 lost 16 fresh calc->note commands to send_sms; training had add_note after a sum only in English.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.55; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  OUT=ckpt_agent_multistep_v10.pt; STEPS=1800; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v11 ]; then
  # v10's agent data + reasoning with calculator steps (experiments/reasoning/build_calc_train.py:
  # 10,229 rows, 9 kinds x 3 languages, made and computed by code, checked against the 144-item test
  # set). The adapter also answers word problems on the phone: the model writes "<<710 - 40 - 80=",
  # the calculator the result (anulm/inference/calc_steps.py). A fresh adapter on ckpt_omni_tools.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.47; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc/train.jsonl:0.12:8 --held reasoning=data/reasoning/calc/validation.jsonl"
  OUT=ckpt_agent_multistep_v11.pt; STEPS=2000; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v12 ]; then
  # v11 + v12 reasoning data (experiments/reasoning/build_calc_train.py --version v12, REVIEW_calc_v12.md):
  # order now as first()/last() steps the calculator ends, more weekday/compare/money rows and wordings.
  # Reasoning weight 0.12 -> 0.18 and 20% more steps, so the agent tasks keep at least v11's batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.47; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl"
  OUT=ckpt_agent_multistep_v12.pt; STEPS=2400; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v13 ]; then
  # v12 + toolkit data (experiments/toolkit/build_toolkit_v13.py, REVIEW_toolkit_v13.md): email, reminder and
  # calculator commands in en/hi/Hinglish with contrast rows, aimed at v12's 1-2 point drop on phone commands.
  # Agent weight 0.47 -> 0.44 to make room for toolkit 0.03; everything else as v12.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.44; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8"
  OUT=ckpt_agent_multistep_v13.pt; STEPS=2400; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v14 ]; then
  # v13 + Class 6 tutor data (experiments/tutor/build_tutor_v14.py, REVIEW_tutor_v14.md): 5,616 of our own
  # Class 6 Q&A rows (CBSE + Cambridge-only topics, half Hindi half English, MCQ options shuffled).
  # Tutor weight 0.08; agent weight 0.44 -> 0.40 with 2700 steps, so the agent tasks keep v13's batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v14.pt; STEPS=2700; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v15 ]; then
  # v14 + calculator-step data v15 (build_calc_train.py --version v15, REVIEW_calc_v15.md): order chains of 3-5
  # people with facts out of order, more money/total/weekday rows, aimed at what v14 still got wrong on
  # validation once the calculator checks were in (order chains, copied digits). Reasoning gets a second task
  # (0.10) next to v12's (0.18); 3000 steps (v14: 2700) so the other tasks keep v14's batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task reasoning15=text:data/reasoning/calc_v15/train.jsonl:0.10:8 --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v15.pt; STEPS=3000; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v16 ]; then
  # v14 + tool-choice rows (experiments/toolkit/build_toolchoice_v16.py, REVIEW_toolchoice_v16.md): set_timer,
  # datetime and answer, each with a contrast (calculator about minutes, weather / another city, apps that need
  # the internet). v14 alone on its validation set: 58.7% (timer -> set_reminder, answer/datetime -> unsupported).
  # Weight 0.04 (1,104 rows); 2800 steps (v14: 2700) so the other tasks keep v14's batches. Built on v14, not v15:
  # v15's calc_v15 rows lowered reasoning validation (val_all 97.7% vs v14 99.1%, 18 Dec).
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v16_train.jsonl:0.04:8 --held toolchoice=data/omni/toolchoice_v16_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v16.pt; STEPS=2800; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v17 ]; then
  # v16 + new tool-choice wordings (experiments/toolkit/build_toolchoice_v17.py, REVIEW_toolchoice_v17.md):
  # v16 was 87.0% on its tool-choice validation but 71.6% in Hinglish, 31 of 46 misses on two held-out wordings
  # (countdown -> set_reminder, "ke baare me batao" -> unsupported). 775 new rows (mostly Hinglish) on top of
  # v16's 1,104. Training-time held set: v16's validation; the pick scores both v16 and v17 validation sets.
  # Weight 0.05 (v16: 0.04) for 1,879 rows; 2900 steps so the other tasks keep their batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v17_train.jsonl:0.05:8 --held toolchoice=data/omni/toolchoice_v16_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v17.pt; STEPS=2900; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v18 ]; then
  # v17 + countdown wordings and alarm / reminder contrasts (experiments/toolkit/build_toolchoice_v18.py,
  # REVIEW_toolchoice_v18.md): v17 was 93.6% on v16's tool-choice validation but 66.5% on its own (held-out
  # countdown wordings taken as set_reminder / set_alarm / answer). 538 new rows on top of v17's 1,879.
  # Training-time held set: v17's validation; the pick scores v16, v17 and v18 validation sets.
  # Weight 0.06 (v17: 0.05) for 2,417 rows; 3000 steps so the other tasks keep their batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v18_train.jsonl:0.06:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v18.pt; STEPS=3000; EXTRA="--eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = wp_check ]; then
  # Short check (not a release) of wordproblems_v1: v18's mix plus school word problems, 1,200 steps from the phone base.
  # Scored on wordgate_v1/dev and v18's validation sets; the data goes into the one combined run if dev rises.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:data/reasoning/wordproblems_v1/train.jsonl:0.20:8 --held words=data/reasoning/wordproblems_v1/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v18_train.jsonl:0.06:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_wp_check.pt; STEPS=1200; EXTRA="--eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v19 ]; then
  # v18 + school word problems v2 (wp_check raised wordgate_v1/dev from 40.0% to 71.1%; v2 adds "more came" / "how many at first").
  # The words task adds 0.20 to v18's total weight, so 3,600 steps (v18: 3,000) give every other task the same number of batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:data/reasoning/wordproblems_v2/train.jsonl:0.20:8 --held words=data/reasoning/wordproblems_v2/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v18_train.jsonl:0.06:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v19.pt; STEPS=3600; EXTRA="--eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v20 ]; then
  # v19 + stories built from events (wordproblems_v3: v19 is 77.8% on wordgate_v1/dev, 2 of 15 on "sold some, then bought some")
  # + tool choice v20 (ring in 20 minutes / at 5 / at 5 for the medicine). v19 tool choice: 93.6 / 81.4 / 76.6% on the v16 / v17 / v18 sets.
  # words3 adds 0.15 and tool choice 0.02 to v19's total weight of 1.42, so 4,000 steps keep the other tasks' batches.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:data/reasoning/wordproblems_v2/train.jsonl:0.20:8 --held words=data/reasoning/wordproblems_v2/validation.jsonl --task words3=text:data/reasoning/wordproblems_v3/train.jsonl:0.15:8 --held words3=data/reasoning/wordproblems_v3/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v20_train.jsonl:0.08:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v20.pt; STEPS=4000; EXTRA="--eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = wp4_all ] || [ "$MODE" = wp4_why ]; then
  # Two short checks (not releases) on the same word-problem rows (v2 + v3 + v4), 1,200 steps from the phone base each:
  # wp4_all answers with the sum, wp4_why first says what went and what came. Scored on validation sets only; the better one goes into v21.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_${MODE#wp4_}
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.50:8 --held words=$W4/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v20_train.jsonl:0.08:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_$MODE.pt; STEPS=1200; EXTRA="--eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v21 ]; then
  # Starts from v20's adapter on the same phone base (--lora-from), so it still exports as base + one adapter. Word problems v2 + v3 + v4
  # with what went and what came said first (wp4_why beat wp4_all on new verbs and reasoning, level on dev) + tool choice v21 (study questions).
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.50:8 --held words=$W4/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v21_train.jsonl:0.10:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v21.pt; STEPS=4000; EXTRA="--lora-from ckpt_agent_multistep_v20.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = wp5 ]; then
  # Short check (not a release) of wordproblems_v5: own stories that each have their own wording. v21 gets 97% of the stories it trained on and
  # about half of v5's held-out ones. 1,200 steps from v21's adapter, half of the word problems now v5. Scored on validation sets only.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.30:8 --held words5=$W5/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v21_train.jsonl:0.10:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_wp5.pt; STEPS=1200; EXTRA="--lora-from ckpt_agent_multistep_v21.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v22 ]; then
  # v21's adapter trained on with the stories that each have their own wording (wordproblems_v5 and v6). The short check wp5 raised v5's held-out
  # stories from 52.3% to 67.3% although the kept checkpoint was only step 400: small noisy tasks chose it. So the checkpoint is now chosen on
  # word problems and reasoning (--best-on) and the last step is kept as well (--save-final); both are scored.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.20:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.25:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.20:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v21_train.jsonl:0.10:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v22.pt; STEPS=4000; EXTRA="--lora-from ckpt_agent_multistep_v21.pt --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v22_final.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v23 ]; then
  # Repair of v22: it passed the word-problem gate (91.7%) but sent "set a countdown 3 minutes" to a reminder or an alarm (tool choice v17 set
  # 95.0 -> 70.6%): word problems had grown to 0.65 of the mix against 0.10 for tool choice. Same data, short, half the learning rate, tool choice
  # 0.30, and tool choice counts when the checkpoint is chosen.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.20:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.15:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v21_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v23.pt; STEPS=1200; EXTRA="--lora-from ckpt_agent_multistep_v22.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v23_final.pt --eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v24 ]; then
  # v23 (same data, more tool choice) brought the v17 set back only to 80.5%: plain countdowns ("start a 20 minute countdown") are rare in training. From v23's
  # adapter with tool choice v22: countdowns, alarms and reminders asked for with the same verbs. Otherwise as v23.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.20:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.15:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl"
  OUT=ckpt_agent_multistep_v24.pt; STEPS=1200; EXTRA="--lora-from ckpt_agent_multistep_v23.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v24_final.pt --eval-every 100 --log-every 25 --resume"
elif [ "$MODE" = v25 ]; then
  # v24 plus every reviewed school set not trained on yet (10,897 numericals and 2,915 other rows), as much maths and tool choice as before so that
  # neither is forgotten (v22 lost timers that way). A long run for the unattended queue (tools/train_queue.py).
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.20:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.15:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task numericals=text:data/edtech/numericals_v18/train.jsonl:0.15:8 --held numericals=data/edtech/numericals_v18/validation.jsonl --task class1_9_qa_v1=text:data/edtech/class1_9_qa_v1/train.jsonl:0.05:8 --held class1_9_qa_v1=data/edtech/class1_9_qa_v1/validation.jsonl --task class10_12_qa_v1=text:data/edtech/class10_12_qa_v1/train.jsonl:0.05:8 --held class10_12_qa_v1=data/edtech/class10_12_qa_v1/validation.jsonl --task primary_maths_v1=text:data/edtech/primary_maths_v1/train.jsonl:0.05:8 --held primary_maths_v1=data/edtech/primary_maths_v1/validation.jsonl --task hindi_grammar_v1=text:data/edtech/hindi_grammar_v1/train.jsonl:0.03:8 --held hindi_grammar_v1=data/edtech/hindi_grammar_v1/validation.jsonl --task language_v1=text:data/edtech/language_v1/train.jsonl:0.02:8 --held language_v1=data/edtech/language_v1/validation.jsonl --task english_own_v1=text:data/edtech/english_own_v1/train.jsonl:0.02:8 --held english_own_v1=data/edtech/english_own_v1/validation.jsonl --task hindi_reading_v1=text:data/edtech/hindi_reading_v1/train.jsonl:0.01:8 --held hindi_reading_v1=data/edtech/hindi_reading_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v25.pt; STEPS=8000; EXTRA="--lora-from ckpt_agent_multistep_v24.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v25_final.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v26 ]; then
  # v25 trained on at half the learning rate, with more of the harder stories (words5, words6), the weakest maths tests of v22-v24. Same data as v25.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=5e-5; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.30:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.30:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task numericals=text:data/edtech/numericals_v18/train.jsonl:0.15:8 --held numericals=data/edtech/numericals_v18/validation.jsonl --task class1_9_qa_v1=text:data/edtech/class1_9_qa_v1/train.jsonl:0.05:8 --held class1_9_qa_v1=data/edtech/class1_9_qa_v1/validation.jsonl --task class10_12_qa_v1=text:data/edtech/class10_12_qa_v1/train.jsonl:0.05:8 --held class10_12_qa_v1=data/edtech/class10_12_qa_v1/validation.jsonl --task primary_maths_v1=text:data/edtech/primary_maths_v1/train.jsonl:0.05:8 --held primary_maths_v1=data/edtech/primary_maths_v1/validation.jsonl --task hindi_grammar_v1=text:data/edtech/hindi_grammar_v1/train.jsonl:0.03:8 --held hindi_grammar_v1=data/edtech/hindi_grammar_v1/validation.jsonl --task language_v1=text:data/edtech/language_v1/train.jsonl:0.02:8 --held language_v1=data/edtech/language_v1/validation.jsonl --task english_own_v1=text:data/edtech/english_own_v1/train.jsonl:0.02:8 --held english_own_v1=data/edtech/english_own_v1/validation.jsonl --task hindi_reading_v1=text:data/edtech/hindi_reading_v1/train.jsonl:0.01:8 --held hindi_reading_v1=data/edtech/hindi_reading_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v26.pt; STEPS=8000; EXTRA="--lora-from ckpt_agent_multistep_v25.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v26_final.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v27 ]; then
  # One clean run from the base model on all the data of v25, without the chain v21 > v22 > v23 > v24 > v25: shows whether the chain is needed.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.20:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.15:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task numericals=text:data/edtech/numericals_v18/train.jsonl:0.15:8 --held numericals=data/edtech/numericals_v18/validation.jsonl --task class1_9_qa_v1=text:data/edtech/class1_9_qa_v1/train.jsonl:0.05:8 --held class1_9_qa_v1=data/edtech/class1_9_qa_v1/validation.jsonl --task class10_12_qa_v1=text:data/edtech/class10_12_qa_v1/train.jsonl:0.05:8 --held class10_12_qa_v1=data/edtech/class10_12_qa_v1/validation.jsonl --task primary_maths_v1=text:data/edtech/primary_maths_v1/train.jsonl:0.05:8 --held primary_maths_v1=data/edtech/primary_maths_v1/validation.jsonl --task hindi_grammar_v1=text:data/edtech/hindi_grammar_v1/train.jsonl:0.03:8 --held hindi_grammar_v1=data/edtech/hindi_grammar_v1/validation.jsonl --task language_v1=text:data/edtech/language_v1/train.jsonl:0.02:8 --held language_v1=data/edtech/language_v1/validation.jsonl --task english_own_v1=text:data/edtech/english_own_v1/train.jsonl:0.02:8 --held english_own_v1=data/edtech/english_own_v1/validation.jsonl --task hindi_reading_v1=text:data/edtech/hindi_reading_v1/train.jsonl:0.01:8 --held hindi_reading_v1=data/edtech/hindi_reading_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v27.pt; STEPS=32000; EXTRA="--best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v27_final.pt --eval-every 400 --log-every 25 --resume"
elif [ "$MODE" = v28s ]; then
  # Pawan, 22 Dec: as v28 below, but the older maths and tool choice keep v24's share of the mix (docs/SCHOOL_DATA_PLAN.md, mix rule):
  # multistep 0.68, words 0.42, words5 0.34, words6 0.25, reasoning 0.30, toolkit 0.05, toolchoice 0.51; the rest as v27. Writes v28's files.
  # Was: v27 trained on at half the learning rate, with more of the harder stories (words5, words6), the weakest maths tests of v22-v24. Same data as v27.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.68; CW=0.10; AW=0.02; LR=5e-5; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.30:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.42:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.34:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.25:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.05:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.51:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task numericals=text:data/edtech/numericals_v18/train.jsonl:0.15:8 --held numericals=data/edtech/numericals_v18/validation.jsonl --task class1_9_qa_v1=text:data/edtech/class1_9_qa_v1/train.jsonl:0.05:8 --held class1_9_qa_v1=data/edtech/class1_9_qa_v1/validation.jsonl --task class10_12_qa_v1=text:data/edtech/class10_12_qa_v1/train.jsonl:0.05:8 --held class10_12_qa_v1=data/edtech/class10_12_qa_v1/validation.jsonl --task primary_maths_v1=text:data/edtech/primary_maths_v1/train.jsonl:0.05:8 --held primary_maths_v1=data/edtech/primary_maths_v1/validation.jsonl --task hindi_grammar_v1=text:data/edtech/hindi_grammar_v1/train.jsonl:0.03:8 --held hindi_grammar_v1=data/edtech/hindi_grammar_v1/validation.jsonl --task language_v1=text:data/edtech/language_v1/train.jsonl:0.02:8 --held language_v1=data/edtech/language_v1/validation.jsonl --task english_own_v1=text:data/edtech/english_own_v1/train.jsonl:0.02:8 --held english_own_v1=data/edtech/english_own_v1/validation.jsonl --task hindi_reading_v1=text:data/edtech/hindi_reading_v1/train.jsonl:0.01:8 --held hindi_reading_v1=data/edtech/hindi_reading_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v28.pt; STEPS=16000; EXTRA="--lora-from ckpt_agent_multistep_v27.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v28_final.pt --eval-every 400 --log-every 25 --resume"
elif [ "$MODE" = v28 ]; then
  # v27 trained on at half the learning rate, with more of the harder stories (words5, words6), the weakest maths tests of v22-v24. Same data as v27.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=5e-5; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.30:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.30:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task numericals=text:data/edtech/numericals_v18/train.jsonl:0.15:8 --held numericals=data/edtech/numericals_v18/validation.jsonl --task class1_9_qa_v1=text:data/edtech/class1_9_qa_v1/train.jsonl:0.05:8 --held class1_9_qa_v1=data/edtech/class1_9_qa_v1/validation.jsonl --task class10_12_qa_v1=text:data/edtech/class10_12_qa_v1/train.jsonl:0.05:8 --held class10_12_qa_v1=data/edtech/class10_12_qa_v1/validation.jsonl --task primary_maths_v1=text:data/edtech/primary_maths_v1/train.jsonl:0.05:8 --held primary_maths_v1=data/edtech/primary_maths_v1/validation.jsonl --task hindi_grammar_v1=text:data/edtech/hindi_grammar_v1/train.jsonl:0.03:8 --held hindi_grammar_v1=data/edtech/hindi_grammar_v1/validation.jsonl --task language_v1=text:data/edtech/language_v1/train.jsonl:0.02:8 --held language_v1=data/edtech/language_v1/validation.jsonl --task english_own_v1=text:data/edtech/english_own_v1/train.jsonl:0.02:8 --held english_own_v1=data/edtech/english_own_v1/validation.jsonl --task hindi_reading_v1=text:data/edtech/hindi_reading_v1/train.jsonl:0.01:8 --held hindi_reading_v1=data/edtech/hindi_reading_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v28.pt; STEPS=16000; EXTRA="--lora-from ckpt_agent_multistep_v27.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v28_final.pt --eval-every 400 --log-every 25 --resume"
elif [ "$MODE" = v29t ]; then
  # Pawan, 22 Dec (evening): v29s plus English<->Hindi sentence pairs (tatoeba_enhi_v1, CC BY 2.0 FR, 0.10); protected weights x 1.1333
  # again so their share stays at v24's (mix_shares.py). Writes v29's files.
  # v29s: as v29 below, with v24's protected weights times 1.36 so that readbook does not shrink their share. Writes v29's files.
  # Was: v24 (the last version to pass every mark; v25 and v26 missed v3val) plus readbook_v1: answer from the book passage, or say it is not there
  # (REVIEW_readbook_v1.md). Only that is new, so the book-reading test (rag_eval) shows what it does. Otherwise as v24.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.617; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.278:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.385:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.308:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.231:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.046:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.462:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task readbook=text:data/edtech/readbook_v1/train.jsonl:0.20:4 --held readbook=data/edtech/readbook_v1/validation.jsonl --task translate=text:data/edtech/tatoeba_enhi_v1/train.jsonl:0.10:8 --held translate=data/edtech/tatoeba_enhi_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v29.pt; STEPS=2400; EXTRA="--lora-from ckpt_agent_multistep_v24.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v29_final.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v29s ]; then
  # Pawan, 22 Dec: as v29 below, with v24's protected weights times 1.36 so that readbook does not shrink their share. Writes v29's files.
  # Was: v24 (the last version to pass every mark; v25 and v26 missed v3val) plus readbook_v1: answer from the book passage, or say it is not there
  # (REVIEW_readbook_v1.md). Only that is new, so the book-reading test (rag_eval) shows what it does. Otherwise as v24.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.544; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.245:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.34:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.272:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.204:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.041:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.408:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task readbook=text:data/edtech/readbook_v1/train.jsonl:0.20:4 --held readbook=data/edtech/readbook_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v29.pt; STEPS=2400; EXTRA="--lora-from ckpt_agent_multistep_v24.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v29_final.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v29 ]; then
  # v24 (the last version to pass every mark; v25 and v26 missed v3val) plus readbook_v1: answer from the book passage, or say it is not there
  # (REVIEW_readbook_v1.md). Only that is new, so the book-reading test (rag_eval) shows what it does. Otherwise as v24.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.40; CW=0.10; AW=0.02; LR=1e-4; LIMITS=""
  W4=data/reasoning/wordproblems_v4_why; W5=data/reasoning/wordproblems_v5; W6=data/reasoning/wordproblems_v6
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task words=text:$W4/train.jsonl:0.25:8 --held words=$W4/validation.jsonl --task words5=text:$W5/train.jsonl:0.20:8 --held words5=$W5/validation.jsonl --task words6=text:$W6/train.jsonl:0.15:8 --held words6=$W6/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8 --task toolchoice=text:data/omni/toolchoice_v22_train.jsonl:0.30:8 --held toolchoice=data/omni/toolchoice_v17_validation.jsonl --task tutor=text:data/edtech/tutor_v14/train.jsonl:0.08:8 --held tutor=data/edtech/tutor_v14/validation.jsonl --task readbook=text:data/edtech/readbook_v1/train.jsonl:0.20:4 --held readbook=data/edtech/readbook_v1/validation.jsonl"
  OUT=ckpt_agent_multistep_v29.pt; STEPS=2400; EXTRA="--lora-from ckpt_agent_multistep_v24.pt --best-on toolchoice --best-on words --best-on words5 --best-on words6 --best-on reasoning --save-final ckpt_agent_multistep_v29_final.pt --eval-every 200 --log-every 25 --resume"
elif [ "$MODE" = v4 ]; then
  # v3's data and limits, but chat held tighter: v3 drifted +0.6% on the training-time chat
  # measure and +1.51% on the clean held-out set (gate +1.42%). Half the learning rate, more chat
  # replay (0.40 of the mix), twice the steps so the adapter still gets v3's amount of movement.
  MULTI=data/omni/multistep_train_v3.jsonl; MW=0.27; CW=0.40; AW=0.07; LR=5e-5
  LIMITS="$LIMITS --max-ratio asr_en=1.003"
  OUT=ckpt_agent_multistep_v4.pt; STEPS=1200; EXTRA="--eval-every 50 --log-every 25 --resume"
elif [ "$MODE" = full ]; then
  OUT=ckpt_agent_multistep.pt; STEPS=1200; EXTRA="--eval-every 100 --log-every 25 --resume"
else
  echo "unknown mode: $MODE"; exit 2
fi
PYTHONIOENCODING=utf-8 $P -X utf8 -m anulm.multimodal.omni_train --ckpt ckpt_omni_tools.pt --out $OUT \
  --steps $STEPS --accum 8 --warmup 30 --lr $LR --eval-n 200 --grad-ckpt $EXTRA \
  --distill chat --distill toolcall \
  --lora-r 32 --lora-alpha 64 \
  $LIMITS \
  --audio-proj-from ckpt_omni_tools.pt --vision-proj-from ckpt_omni_tools.pt \
  --task multistep=text:$MULTI:$MW:8 \
  --task toolcall=text:data/omni/toolcall_train.jsonl:0.10:8 \
  --task chat=text:data/chat_train_v6.jsonl:$CW:8 \
  --task read=text:data/rc_train_v2.jsonl:0.06:4 \
  --task intent=text:data/omni/intent_train.jsonl:0.06:8 \
  --task asr_en=asr:data/speech_ls460:$AW:4 \
  --task asr_hi=asr:data/omni/hindi_train:0.07:4 \
  --task caption=image:data/omni/caption_train_v2.jsonl:0.02:8 \
  --task vqa=image:data/omni/vqa_train_v2.jsonl:0.04:8 \
  --held chat=data/chat_heldout.jsonl --held read=data/rc_heldout.jsonl \
  --held toolcall=data/omni/toolcall_validation.jsonl $REASON
exit $?
}
