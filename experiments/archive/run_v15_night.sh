#!/bin/bash
# The night of 17 Dec: train v15 and score it, one after another on the one GPU.
#   1. wait for v14's validation run with every calculator check (logs/dpo/val_v14_checks3.jsonl, 645 rows)
#   2. train v15 (experiments/run_agent_multistep.sh v15, ~3.3 h; holds TRAINING.lock)
#   3. v15 on validation with every check (the selection set: calc_v12/val_all.jsonl)
#   4. v15 on every fixed set (experiments/dpo/score_dpo.sh: reasoning test, tool calls, multi-step,
#      multi-query, tutor)
#   5. v14 on the reasoning test with every check, once, so v14 and v15 are compared on equal terms
# Log: logs/agent_multistep/v15_night.log
export PATH="/usr/bin:/bin:$PATH"
cd /c/workspace/AnuLM-clean || exit 1
P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe
until [ "$(wc -l < logs/dpo/val_v14_checks3.jsonl 2>/dev/null)" -ge 645 ] 2>/dev/null; do sleep 30; done
sleep 20
echo "=== train v15 $(date +%F' '%H:%M) ==="
bash experiments/run_agent_multistep.sh v15 > logs/agent_multistep/v15.log 2>&1
tail -2 logs/agent_multistep/v15.log
[ -f ckpt_agent_multistep_v15.pt ] || { echo "no checkpoint"; exit 1; }
echo "=== validation v15 $(date +%H:%M) ==="
"$P" -X utf8 experiments/reasoning/run_eval.py answer --model anulm:ckpt_agent_multistep_v15.pt --calc \
  --set data/reasoning/calc_v12/val_all.jsonl --out logs/dpo/val_v15_checks.jsonl > logs/dpo/val_v15_checks.log 2>&1
bash experiments/dpo/score_dpo.sh multistep_v15
echo "=== test v14, every check $(date +%H:%M) ==="
"$P" -X utf8 experiments/reasoning/run_eval.py answer --model anulm:ckpt_agent_multistep_v14.pt --calc \
  --out logs/dpo/test_v14_checks3.jsonl > logs/dpo/test_v14_checks3.log 2>&1
"$P" -X utf8 experiments/reasoning/run_eval.py report logs/dpo/test_v14_checks3.jsonl 2>&1 | tail -16
echo "=== night done $(date +%H:%M) ==="
