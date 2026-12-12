#!/bin/bash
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
# - The multi-step test traces are NOT the held-out set here: they decide the gate in Phase 5, so
#   checkpoint choice must not see them. multistep holds out 2% of its training rows instead.
#
#   bash experiments/run_agent_multistep.sh smoke    # 60 steps: does it learn, does chat hold
#   bash experiments/run_agent_multistep.sh          # the run
cd /c/workspace/AnuLM-clean
P=/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe
MODE=${1:-full}
if [ "$MODE" = smoke ]; then
  OUT=ckpt_agent_multistep_smoke.pt; STEPS=600; EXTRA="--stop-after 60 --eval-every 30 --log-every 10"
else
  OUT=ckpt_agent_multistep.pt; STEPS=600; EXTRA="--eval-every 100 --log-every 25 --resume"
fi
PYTHONIOENCODING=utf-8 $P -X utf8 -m anulm.multimodal.omni_train --ckpt ckpt_omni_tools.pt --out $OUT \
  --steps $STEPS --accum 8 --warmup 30 --lr 2e-4 --eval-n 200 --grad-ckpt $EXTRA \
  --lora-r 32 --lora-alpha 64 \
  --max-ratio chat=1.002 --max-ratio vqa=1.01 --max-ratio read=1.02 --max-ratio intent=1.05 \
  --audio-proj-from ckpt_omni_tools.pt --vision-proj-from ckpt_omni_tools.pt \
  --task multistep=text:data/omni/multistep_reworded_train.jsonl:0.25:8 \
  --task toolcall=text:data/omni/toolcall_train.jsonl:0.12:8 \
  --task chat=text:data/chat_train_v6.jsonl:0.25:8 \
  --task read=text:data/rc_train_v2.jsonl:0.08:4 \
  --task intent=text:data/omni/intent_train.jsonl:0.07:8 \
  --task asr_en=asr:data/speech_ls460:0.06:4 \
  --task asr_hi=asr:data/omni/hindi_train:0.09:4 \
  --task caption=image:data/omni/caption_train_v2.jsonl:0.04:8 \
  --task vqa=image:data/omni/vqa_train_v2.jsonl:0.04:8 \
  --held chat=data/chat_heldout.jsonl --held read=data/rc_heldout.jsonl \
  --held toolcall=data/omni/toolcall_validation.jsonl
