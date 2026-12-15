"""Remove mlqa_tt_hi_val rows from data/next/rc_hi_extra.jsonl: that split is SQuAD dev
(all 10,253 ids are SQuAD validation ids), an eval set here."""
import json, sys
from pathlib import Path

p = Path(sys.argv[1]) / "data" / "next" / "rc_hi_extra.jsonl"
tmp = p.with_name(p.name + ".tmp")
kept = dropped = 0
with open(p, encoding="utf-8") as f, open(tmp, "w", encoding="utf-8", newline="\n") as g:
    for line in f:
        if json.loads(line)["source"] == "mlqa_tt_hi_val":
            dropped += 1
            continue
        g.write(line)
        kept += 1
tmp.replace(p)
s = p.with_suffix(".stats.json")
st = json.load(open(s, encoding="utf-8"))
st["kept"].pop("mlqa_tt_hi_val", None)
st["drops"]["mlqa_tt_hi_val: whole split removed, it is SQuAD dev (eval) translated"] = dropped
st["rows"] = kept
json.dump(st, open(s, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("kept", kept, "dropped", dropped)
