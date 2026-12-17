#!/bin/bash
# Score a DPO adapter on every fixed set, the same way score_v14.sh scored v14, plus the 65 hard tool commands.
# Waits for TRAINING.lock to go. Usage: bash experiments/dpo/score_dpo.sh dpo_v1  (checkpoint ckpt_agent_<name>.pt)
export PATH="/usr/bin:/bin:$PATH"
cd /c/workspace/AnuLM-clean || exit 1
P="C:/Users/mobirizer/.venvs/train/Scripts/python.exe"
S=${1:-dpo_v1}; C=ckpt_agent_$S.pt; L=logs/agent_distill
while [ -f logs/agent_multistep/TRAINING.lock ]; do sleep 30; done
[ -f $C ] || { echo "no $C"; exit 1; }
echo "=== score $S start $(date +%F' '%H:%M) ==="
"$P" -X utf8 experiments/reasoning/run_eval.py answer --model anulm:$C --calc --out experiments/reasoning/out/anulm_${S}_calc.jsonl > $L/reasoning_${S}_calc.log 2>&1
echo "## reasoning $S"; "$P" -X utf8 experiments/reasoning/run_eval.py report experiments/reasoning/out/anulm_${S}_calc.jsonl 2>&1 | tail -6
mkdir -p logs/toolcall_format
"$P" -X utf8 mobile/agent/eval_toolcall_format.py --ckpt $C --out logs/toolcall_format/${S}.json > logs/toolcall_format/${S}.log 2>&1
echo "## toolcall $S"; tail -8 logs/toolcall_format/${S}.log
for T in "" "--test data/omni/multistep_reworded_fresh_s41.jsonl"; do n=test; [ -n "$T" ] && n=fresh_s41
  "$P" -X utf8 mobile/agent/distill/eval_multistep.py --ckpt $C $T --out $L/${n}_$S.json > $L/${n}_$S.log 2>&1
  echo "## $n $S"; grep -oE '"mixed_loop_full": [0-9.]+' $L/${n}_$S.json | head -1; done
"$P" -X utf8 -P mobile/agent/distill/eval_multiquery.py --ckpt $C --cache $L/mq_cache_$S.json --out $L/multiquery_$S > $L/multiquery_$S.log 2>&1
"$P" -X utf8 -P mobile/agent/distill/eval_multiquery.py --ckpt $C --cache $L/mq_cache_$S.json --sets data/omni/multiquery_eval_fresh_1215.jsonl --out $L/multiquery_fresh1215_$S > $L/multiquery_fresh1215_$S.log 2>&1
grep -E "^\| all \|" $L/multiquery_$S.md $L/multiquery_fresh1215_$S.md
SETS="data/edtech/eval_private/tutor_eval_c6_v1.jsonl data/edtech/eval_private/tutor_eval_v1.jsonl"
"$P" -X utf8 experiments/tutor/score_tutor.py --ckpt $C --sets $SETS --calc --out $L/tutor_$S.json > $L/tutor_$S.log 2>&1
"$P" -X utf8 experiments/tutor/score_tutor.py --report $L/tutor_v11.json $L/tutor_v14.json $L/tutor_$S.json 2>&1 | tail -30
echo "=== $S done $(date +%H:%M) ==="
