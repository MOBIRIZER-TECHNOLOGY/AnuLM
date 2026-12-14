#!/usr/bin/env bash
# After an agent LoRA run (run_agent_multistep.sh <mode>) ends: everything the owner needs to decide
# on the checkpoint, written to logs, one GPU job at a time. Usage: bash experiments/after_agent_multistep.sh v4
# Waits for "LORA_EXIT" in $WAIT_LOG if that variable names a file (the launcher's log).
set -u
cd "$(dirname "$0")/.."
V=${1:-v4}
CK=ckpt_agent_multistep_$V.pt
P=${ANULM_PY:-/c/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}
GATE=${ANULM_GATE_SCRIPT:-C:/Users/mobirizer/AppData/Local/Temp/claude/s/855572127544/scratchpad/chat_gate_clean.py}
R=experiments/reasoning/run_eval.py
mkdir -p logs/agent_distill logs/agent_multistep
if [ -n "${WAIT_LOG:-}" ]; then
  until grep -q "LORA_EXIT" "$WAIT_LOG" 2>/dev/null; do sleep 60; done
  echo "launcher: $(grep LORA_EXIT "$WAIT_LOG")"
fi
[ -f "$CK" ] || { echo "no $CK"; exit 1; }
echo "=== after $V: $(date +%F' '%H:%M) ==="; nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "--- training summary"; grep -E "done in|<- saved" logs/agent_multistep/$V.log | tail -3 | cut -c1-200

echo "--- 1. chat gate, all 300 held-out and the 109 clean (released, v3, $V)"
[ -f logs/reasoning/chat_gate_clean.json ] && cp -n logs/reasoning/chat_gate_clean.json logs/reasoning/chat_gate_clean_before_$V.json
"$P" -P -X utf8 "$GATE" ckpt_omni.pt ckpt_agent_multistep_v3.pt "$CK" > logs/agent_multistep/${V}_chat_gate_clean.log 2>&1 || echo "GATE FAILED"
grep -E "^ckpt|clean" logs/agent_multistep/${V}_chat_gate_clean.log | tail -4

echo "--- 2. multi-step: 292 test traces, then the fresh seed-41 set (as the phone runs it)"
"$P" -X utf8 mobile/agent/distill/eval_multistep.py --ckpt "$CK" --out logs/agent_distill/test_$V.json > logs/agent_distill/test_$V.log 2>&1 || echo "TEST EVAL FAILED"
grep -iE "full|two-action|answer-copy|done" logs/agent_distill/test_$V.log | tail -8 | cut -c1-160
"$P" -X utf8 mobile/agent/distill/eval_multistep.py --ckpt "$CK" --test data/omni/multistep_reworded_fresh_s41.jsonl --out logs/agent_distill/fresh_s41_$V.json > logs/agent_distill/fresh_s41_$V.log 2>&1 || echo "FRESH EVAL FAILED"
grep -iE "full|two-action|answer-copy|done" logs/agent_distill/fresh_s41_$V.log | tail -8 | cut -c1-160

echo "--- 3. export for the phone (not installed; the owner decides)"
ANULM_EXPORT_SRC="$CK" "$P" -X utf8 mobile/speech/export_omni.py --out mobile/out/anulm_omni_agent_$V.pte > logs/agent_distill/export_agent_$V.log 2>&1 || echo "EXPORT FAILED"
ls -l mobile/out/anulm_omni_agent_$V.pte 2>/dev/null | awk '{print $5, $9}'

echo "--- 4. release gates (WER, chat, reading, intents, VQA)"
ANULM_GATES_CKPT="$CK" ANULM_GATES_DIR=agent_distill/$V "$P" -X utf8 experiments/omni_tools_gates.py > logs/agent_distill/gates_$V.log 2>&1 || echo "GATES FAILED"
[ -f logs/agent_distill/$V/gates/GATES.md ] && cat logs/agent_distill/$V/gates/GATES.md

echo "--- 5. reasoning judge for the decoding-guard rerun (local model, GPU free now)"
for C in ckpt_pilot_chat ckpt_base_v2_chat; do
  "$P" -X utf8 $R judge --answers experiments/reasoning/out/anulm_${C}_guard.jsonl --judge qwen3:30b-a3b > logs/reasoning/judge_${C}_guard.log 2>&1 || echo "JUDGE FAILED $C"
done
"$P" -X utf8 $R report experiments/reasoning/out/anulm_ckpt_base_v2_chat_guard.jsonl experiments/reasoning/out/anulm_ckpt_pilot_chat_guard.jsonl 2>/dev/null | grep -E "^## |^all:"
ollama stop qwen3:30b-a3b 2>/dev/null
echo "=== CHAIN_DONE $(date +%H:%M) ==="
