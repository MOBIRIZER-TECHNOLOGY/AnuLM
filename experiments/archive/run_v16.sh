#!/usr/bin/env bash
# v16 (v14 + tool-choice rows): train, then score on validation only (selection sets):
#   reasoning val_all with every calculator check, and tool choice (toolchoice_v16_validation, model alone).
# Log: logs/agent_multistep/v16_run.log
set -u
cd "$(dirname "$0")/../.."
P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe
echo "=== train v16 $(date '+%F %H:%M') ==="
bash experiments/run_agent_multistep.sh v16 > logs/agent_multistep/v16.log 2>&1
tail -1 logs/agent_multistep/v16.log
[ -f ckpt_agent_multistep_v16.pt ] || { echo "no checkpoint"; exit 1; }
echo "=== validation v16 $(date +%H:%M) ==="
"$P" -X utf8 experiments/reasoning/run_eval.py answer --model anulm:ckpt_agent_multistep_v16.pt --calc \
  --set data/reasoning/calc_v12/val_all.jsonl --out logs/dpo/val_v16_checks.jsonl > logs/dpo/val_v16_checks.log 2>&1
"$P" -X utf8 experiments/reasoning/run_eval.py report logs/dpo/val_v16_checks.jsonl 2>&1 | tail -16
echo "=== tool choice v16 $(date +%H:%M) ==="
"$P" -X utf8 experiments/toolkit/score_toolchoice.py --ckpt ckpt_agent_multistep_v16.pt --device cuda \
  --out logs/toolchoice/v16.jsonl > logs/toolchoice/v16.log 2>&1
grep -m1 "^all" logs/toolchoice/v16.log
echo "=== v16 done $(date +%H:%M) ==="
