#!/bin/bash
# Reasoning, item 3 of the demo plan in docs/TODO.md: a LoRA on the phone's current model
# (ckpt_agent_multistep_v3.pt, round 2 of mobile/AGENT_DISTILL_PLAN.md) with replay.
#
# Why this recipe:
# - Baseline: 7.6% on experiments/reasoning (144 items, script and local judge agree); a local
#   qwen3:30b-a3b gets 100%, so the items are fair. AnuLM fails even two-step sums.
# - New task: data/omni/reasoning_train.jsonl (2,140 rows, experiments/reasoning/build_train.py):
#   worked steps then the answer, in English, Hindi and Hinglish, phrased unlike the test set and
#   checked against it. Its own held-out set is reasoning_validation.jsonl (112 rows); the 144 test
#   items never choose a checkpoint.
# - Same guard as v3: LoRA r32 on attention, base frozen; chat, single-step toolcall and multi-step
#   distilled toward the starting model; --max-ratio on everything the release gates measure.
#   v3's chat gate sits at the edge (3.2993, limit 3.30), so chat is limited to +0.02%.
#
# - Smoke 1 (lr 1e-4, reasoning 0.22, chat 0.32; logs/reasoning/smoke.log): reasoning held-out
#   4.12 -> 2.22 in 60 steps, but chat +0.66%, multistep 0.064 -> 0.089, intent +12%, asr_en +1.4%.
#   So: lr 5e-5, chat 0.40, reasoning 0.16, and read and intent distilled too.
#
#   bash experiments/run_reasoning_lora.sh smoke    # 60 steps: does it learn, does chat hold
# - Smoke 2 (logs/reasoning/smoke2.log): reasoning 4.12 -> 2.14 in 120 steps; chat still +0.59%
#   (3.3826), asr_en +0.7%, intent +11%; only step 30 inside the limits.
#
# - Probe (240 steps, no limits; logs/reasoning/probe.log, probe_eval.log): reasoning held-out
#   4.12 -> 1.25, chat +0.88% (3.3923), intent +17%. Test set 7.6% (v3) -> 13.2%, all of it from
#   yes/no and order; money and multiply stay 0%: the model learned the format ("710 - 40 = 40",
#   "8 x 11 = 122") but cannot do the arithmetic. Not worth the chat it costs: the full run is not
#   started. Arithmetic needs pretraining (one token per digit, math anneal) or the calculator tool.
#
#   bash experiments/run_reasoning_lora.sh smoke2   # 120 steps with the changes above
#   bash experiments/run_reasoning_lora.sh probe    # 240 steps, no --max-ratio: a measurement only,
#                                                   # never released (test accuracy per unit of chat drift)
#   bash experiments/run_reasoning_lora.sh          # the run
export PATH="/usr/bin:/bin:$PATH"   # before dirname: a detached Git Bash has no MSYS tools on PATH
cd "$(dirname "$0")/../.." || exit 1
P=${ANULM_PY:-/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}   # has ctranslate2; Smart App Control sometimes blocks its torch DLLs: rerun
MODE=${1:-full}
BASE=ckpt_agent_multistep_v3.pt
LR=5e-5; RW=0.16; CW=0.40; DIST="--distill chat --distill toolcall --distill multistep --distill read --distill intent"
LIMITS="--max-ratio chat=1.0002 --max-ratio vqa=1.01 --max-ratio read=1.02 --max-ratio intent=1.05 --max-ratio asr_en=1.003"
if [ "$MODE" = smoke ]; then      # smoke 1 as it ran
  LR=1e-4; RW=0.22; CW=0.32; DIST="--distill chat --distill toolcall --distill multistep"
  OUT=ckpt_reasoning_smoke.pt; STEPS=600; EXTRA="--stop-after 60 --eval-every 30 --log-every 10"
elif [ "$MODE" = smoke2 ]; then
  OUT=ckpt_reasoning_smoke2.pt; STEPS=600; EXTRA="--stop-after 120 --eval-every 30 --log-every 10"
elif [ "$MODE" = probe ]; then
  OUT=ckpt_reasoning_probe.pt; STEPS=600; EXTRA="--stop-after 240 --eval-every 60 --log-every 20"; LIMITS=""
else
  OUT=ckpt_reasoning.pt; STEPS=600; EXTRA="--eval-every 50 --log-every 25 --resume"
fi
PYTHONIOENCODING=utf-8 $P -X utf8 -m anulm.multimodal.omni_train --ckpt $BASE --out $OUT \
  --steps $STEPS --accum 8 --warmup 30 --lr $LR --eval-n 200 --grad-ckpt $EXTRA \
  $DIST \
  --lora-r 32 --lora-alpha 64 \
  $LIMITS \
  --audio-proj-from $BASE --vision-proj-from $BASE \
  --task reasoning=text:data/omni/reasoning_train.jsonl:$RW:8 \
  --task multistep=text:data/omni/multistep_train_v3.jsonl:0.12:8 \
  --task toolcall=text:data/omni/toolcall_train.jsonl:0.06:8 \
  --task chat=text:data/chat_train_v6.jsonl:$CW:8 \
  --task read=text:data/rc_train_v2.jsonl:0.05:4 \
  --task intent=text:data/omni/intent_train.jsonl:0.04:8 \
  --task asr_en=asr:data/speech_ls460:0.08:4 \
  --task asr_hi=asr:data/omni/hindi_train:0.05:4 \
  --task caption=image:data/omni/caption_train_v2.jsonl:0.02:8 \
  --task vqa=image:data/omni/vqa_train_v2.jsonl:0.04:8 \
  --held reasoning=data/omni/reasoning_validation.jsonl \
  --held chat=data/chat_heldout.jsonl --held read=data/rc_heldout.jsonl \
  --held toolcall=data/omni/toolcall_validation.jsonl
