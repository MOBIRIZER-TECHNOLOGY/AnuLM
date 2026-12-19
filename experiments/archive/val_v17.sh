#!/usr/bin/env bash
# v17 on the validation sets v16 was picked on (selection only, no test sets):
#   reasoning val_all with calculator checks; tool choice on v16 and v17 validation (model alone).
set -u
cd "$(dirname "$0")/../.."
P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe
echo "=== reasoning v17 $(date +%H:%M) ==="
"$P" -X utf8 experiments/reasoning/run_eval.py answer --model anulm:ckpt_agent_multistep_v17.pt --calc \
  --set data/reasoning/calc_v12/val_all.jsonl --out logs/dpo/val_v17_checks.jsonl > logs/dpo/val_v17_checks.log 2>&1
"$P" -X utf8 experiments/reasoning/run_eval.py report logs/dpo/val_v17_checks.jsonl 2>&1 | tail -16
echo "=== tool choice v17 on v16 val $(date +%H:%M) ==="
"$P" -X utf8 experiments/toolkit/score_toolchoice.py --ckpt ckpt_agent_multistep_v17.pt --device cuda \
  --out logs/toolchoice/v17.jsonl > logs/toolchoice/v17.log 2>&1
grep -E "^(all|lang:)" logs/toolchoice/v17.log
echo "=== tool choice v17 on v17 val $(date +%H:%M) ==="
"$P" -X utf8 experiments/toolkit/score_toolchoice.py --ckpt ckpt_agent_multistep_v17.pt --device cuda \
  --set data/omni/toolchoice_v17_validation.jsonl --out logs/toolchoice/v17_on_v17val.jsonl > logs/toolchoice/v17_on_v17val.log 2>&1
grep -E "^(all|lang:)" logs/toolchoice/v17_on_v17val.log
echo "=== done $(date +%H:%M) ==="
