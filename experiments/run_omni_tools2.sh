#!/bin/bash
# Omni + tool calls, round 2: ckpt_omni_tools_v1.pt (round 1) on the rebuilt data (count-down, Hinglish).
export PATH="/usr/bin:/bin:$PATH"   # before dirname: a detached Git Bash has no MSYS tools on PATH
cd "$(dirname "$0")/.." || exit 1
P=${ANULM_PY:-/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}   # ANULM_PY overrides the training interpreter
PYTHONIOENCODING=utf-8 $P -X utf8 -m anulm.multimodal.omni_train --ckpt ckpt_omni_tools_v1.pt --out ckpt_omni_tools2.pt \
  --steps 600 --accum 8 --warmup 30 --lr 1.5e-5 --proj-lr 1.5e-5 --eval-every 300 --eval-n 200 --log-every 50 \
  --resume --grad-ckpt --max-ratio chat=1.005 --max-ratio intent=1.15 \
  --audio-proj-from ckpt_omni_tools_v1.pt --vision-proj-from ckpt_omni_tools_v1.pt \
  --task chat=text:data/chat_train_v6.jsonl:0.28:8 \
  --task read=text:data/rc_train_v2.jsonl:0.12:4 \
  --task intent=text:data/omni/intent_train.jsonl:0.12:8 \
  --task asr_en=asr:data/speech_ls460:0.10:4 \
  --task asr_hi=asr:data/omni/hindi_train:0.22:4 \
  --task caption=image:data/omni/caption_train_v2.jsonl:0.06:8 \
  --task vqa=image:data/omni/vqa_train_v2.jsonl:0.06:8 \
  --task toolcall=text:data/omni/toolcall_train.jsonl:0.20:8 \
  --held chat=data/chat_heldout.jsonl --held read=data/rc_heldout.jsonl \
  --held toolcall=data/omni/toolcall_validation.jsonl
