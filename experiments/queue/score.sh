#!/usr/bin/env bash
# Score one adapter for the training queue: six tool-choice sets, word problems (dev and validation), reasoning; the gate test only if
# dev >= 90%, new verbs >= 85%, reasoning >= 90% and every tool-choice set >= 90%. Finished sets are kept, so a restart goes on.
#   bash experiments/queue/score.sh v25
cd "$(dirname "$0")/../.." || exit 1
m=$1; P=${ANULM_PY:-C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe}; E=experiments/reasoning/run_eval.py; D=logs/queue/$m.scores.txt
C=ckpt_agent_multistep_$m.pt; [ -f $C ] || { echo "$C is missing"; exit 1; }
ev() { $P -X utf8 $E answer --model anulm:$C --calc --set $2 --out logs/reasoning/${m}_$1.jsonl > logs/reasoning/${m}_$1.log 2>&1 || { tail -5 logs/reasoning/${m}_$1.log; exit 1; }; }
for v in v16 v17 v18 v20 v21 v22; do
  o=logs/toolchoice/${m}_on_${v}val; [ -f $o.ok ] && continue
  $P -X utf8 experiments/toolkit/score_toolchoice.py --ckpt $C --device cuda --set data/omni/toolchoice_${v}_validation.jsonl --out $o.jsonl > $o.log 2>&1 || { tail -5 $o.log; exit 1; }
  touch $o.ok
done
ev dev data/reasoning/wordgate_v1/dev.jsonl
for s in v3val v4val v5val v6val; do ev $s logs/reasoning/${s}_items.jsonl; done
ev reasoning data/reasoning/calc_v12/val_all.jsonl
table() { $P -X utf8 - "$m" "$1" <<'PY'
import json, sys
from pathlib import Path
m, last = sys.argv[1], sys.argv[2] == "last"
def s(f, k):
    r = [json.loads(x)[k] for x in open(f, encoding="utf-8")]
    return sum(r) / len(r), len(r)
res = {f"tool choice {v}": s(f"logs/toolchoice/{m}_on_{v}val.jsonl", "ok") for v in ("v16", "v17", "v18", "v20", "v21", "v22")}
res |= {n: s(f"logs/reasoning/{m}_{n}.jsonl", "script_ok") for n in ("dev", "v3val", "v4val", "v5val", "v6val", "reasoning")}
ok = res["dev"][0] >= .9 and res["v3val"][0] >= .85 and res["reasoning"][0] >= .9 and all(v[0] >= .9 for k, v in res.items() if k.startswith("tool"))
g = Path(f"logs/reasoning/{m}_gate_test.jsonl")
if last:
    if g.exists():
        res["gate test"] = s(g, "script_ok")
    Path(f"logs/queue/{m}.scores.txt").write_text("".join(f"{k:18s}{v:7.1%}  ({n})\n" for k, (v, n) in res.items())
        + ("" if ok else "a mark is missed: gate test not run\n") + "SCORES DONE\n", encoding="utf-8")
else:
    print(int(ok))
PY
}
OK=$(table check | tr -d '\r'); [ -n "$OK" ] || exit 1
[ "$OK" = 1 ] && ev gate_test data/reasoning/wordgate_v1/gate_test.jsonl
table last && cat $D
