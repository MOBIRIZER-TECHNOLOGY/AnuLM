#!/bin/bash
# After the 400M math pilot (run_pilot.sh): does the anneal reach the reasoning test?
# The same chat SFT on the pilot and on its starting point, then the 144-item reasoning test on
# both, scored by the script and the local judge, then the free-form GSM8K test (eval_gsm8k.py). Only the pilot differs, so the gap is the
# pilot's (digit tokenizer + math anneal). Both SFTs select on data/chat_heldout_clean.jsonl, the
# 109 held-out questions that are in no training set. Chat held-out loss is not comparable
# between the two tokenizers (different token counts), so it is not the measure here.
#
#   bash experiments/pilot_math/after_pilot.sh            # everything, resumable
#   bash experiments/pilot_math/after_pilot.sh eval       # skip the SFTs, only the tests
export PATH="/usr/bin:/bin:$PATH"
cd "$(dirname "$0")/../.." || exit 1
export PYTHONIOENCODING=utf-8
P=${ANULM_PY:-/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}
MODE=${1:-all}
SFT="-m anulm.training.finetune --qa data/chat_train_v6.jsonl --heldout data/chat_heldout_clean.jsonl \
  --epochs 2 --batch-size 4 --lr 5e-5 --grad-ckpt --eval-every 500 --log-every 100 --workers 12"
if [ "$MODE" != eval ]; then
  [ -s ckpt_pilot_math.pt ] || { echo "no ckpt_pilot_math.pt yet"; exit 1; }
  echo "=== chat SFT on the pilot ($(date '+%H:%M')) ==="
  $P -u $SFT --ckpt ckpt_pilot_math.pt --out ckpt_pilot_chat.pt --resume || exit 1
  echo "=== chat SFT on the control, ckpt_base_v2.pt ($(date '+%H:%M')) ==="
  $P -u $SFT --ckpt ckpt_base_v2.pt --out ckpt_base_v2_chat.pt --resume || exit 1
fi
E=experiments/reasoning/run_eval.py
for C in ckpt_pilot_chat.pt ckpt_base_v2_chat.pt; do
  echo "=== reasoning test: $C ($(date '+%H:%M')) ==="
  $P $E answer --model anulm:$C || exit 1
done
for C in ckpt_pilot_chat ckpt_base_v2_chat; do
  $P $E judge --answers experiments/reasoning/out/anulm_$C.jsonl --judge qwen3:30b-a3b || exit 1
done
$P $E report experiments/reasoning/out/anulm_ckpt_base_v2_chat.jsonl experiments/reasoning/out/anulm_ckpt_pilot_chat.jsonl
for C in ckpt_pilot_chat.pt ckpt_base_v2_chat.pt; do
  echo "=== GSM8K test: $C ($(date '+%H:%M')) ==="
  $P experiments/pilot_math/eval_gsm8k.py --ckpt $C || exit 1
done
echo "=== after_pilot done ($(date '+%H:%M')) ==="
