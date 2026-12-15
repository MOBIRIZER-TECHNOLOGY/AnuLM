#!/bin/bash
# The 400M math pilot (datasets/README.md, "What to try first, before a full retrain"):
# ckpt_base_v2.pt's weights, re-warmed and annealed on data/pilot_math (built by build_mix.py:
# ~0.3B tokens, ~30% math, the digit tokenizer data/multi32k_digits.json).
#
# Same architecture and losses as experiments/v2_train.sh. What differs:
#   * --init-from: weights only; a fresh AdamW, sampler and schedule
#   * 1,000-step re-warm to 2e-4 (a third of v2's peak; the weights ended at 6e-5), then a linear
#     decay to 6e-6 over the last 95%, the shape of a math anneal (Llama 3) rather than a new run
#   * 73,000 steps x 4 x 1,024 = 0.30B tokens, about 9 h on the RTX 5070 Ti
# Resumable: rerun the same command after any stop.
#
#   bash experiments/pilot_math/run_pilot.sh
export PATH="/usr/bin:/bin:$PATH"
cd "$(dirname "$0")/../.." || exit 1
export PYTHONIOENCODING=utf-8
P=${ANULM_PY:-/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}
OUT=ckpt_pilot_math.pt
COMMON="--preset 350m --device cuda --moe-impl grouped --data data/pilot_math/meta.json --out $OUT \
  --block-size 1024 --batch-size 4 --steps 73000 --lr 2e-4 --min-lr 6e-6 --warmup 1000 \
  --schedule wsd --decay-frac 0.95 --eval-every 5000 --eval-windows 400 --log-every 500 \
  --seed 2026 --seq-balance-alpha 1e-4 --router-z-alpha 1e-3 --init-from ckpt_base_v2.pt"
PRESET="num_experts=24 moe_intermediate_size=192 num_experts_per_tok=4 num_shared_experts=0 sliding_window=256 max_window_layers=10 bias_update_rate=3e-3"
RESUME=""; [ -s $OUT.last ] && RESUME="--resume"
echo "=== MATH PILOT: ${RESUME:-fresh start} ($(date '+%Y-%m-%d %H:%M')) ==="
$P -u -m anulm train $COMMON $RESUME --cfg $PRESET
