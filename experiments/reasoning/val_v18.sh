#!/usr/bin/env bash
# v18 against v17 on validation sets only (no test sets):
#   reasoning calc_v12 val_all with calculator checks; tool choice (model alone) on the v16, v17 and
#   v18 validation sets. v17 is also scored on v18's validation set, which it never saw.
set -u
cd "$(dirname "$0")/../.."
P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe
tc() {  # tc <tag> <ckpt> <set>
  "$P" -X utf8 experiments/toolkit/score_toolchoice.py --ckpt "$2" --device cuda --set "$3" \
    --out "logs/toolchoice/$1.jsonl" > "logs/toolchoice/$1.log" 2>&1
  echo "=== tool choice $1 $(date +%H:%M) ==="; grep -E "^(all|lang:)" "logs/toolchoice/$1.log"
}
echo "=== reasoning v18 $(date +%H:%M) ==="
"$P" -X utf8 experiments/reasoning/run_eval.py answer --model anulm:ckpt_agent_multistep_v18.pt --calc \
  --set data/reasoning/calc_v12/val_all.jsonl --out logs/dpo/val_v18_checks.jsonl > logs/dpo/val_v18_checks.log 2>&1
"$P" -X utf8 experiments/reasoning/run_eval.py report logs/dpo/val_v18_checks.jsonl 2>&1 | tail -16
tc v18 ckpt_agent_multistep_v18.pt data/omni/toolchoice_v16_validation.jsonl
tc v18_on_v17val ckpt_agent_multistep_v18.pt data/omni/toolchoice_v17_validation.jsonl
tc v18_on_v18val ckpt_agent_multistep_v18.pt data/omni/toolchoice_v18_validation.jsonl
tc v17_on_v18val ckpt_agent_multistep_v17.pt data/omni/toolchoice_v18_validation.jsonl
echo "=== done $(date +%H:%M) ==="
