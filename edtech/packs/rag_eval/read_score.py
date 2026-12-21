"""The reader's answers on the 160 book questions (reader.py output): right when the fact asked for is in the answer, refused when it says
"not found". Writes logs/queue/<last name>.reader.txt.

    python -X utf8 edtech/packs/rag_eval/read_score.py <out name> [<out name> ...]
"""
import json
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
NF = ("not found", "अनुच्छेदों में")
must = {r["q"]: r.get("must") for r in map(json.loads, open(H / "questions.jsonl", encoding="utf-8"))}
lines = ["| reader | covered: right | covered: says not found | not covered: says not found |", "|---|---|---|---|"]
for name in sys.argv[1:]:
    rows = [json.loads(x) for x in open(H / f"out/{name}.jsonl", encoding="utf-8")]
    cov = [r for r in rows if r["gold"]]
    unc = [r for r in rows if not r["gold"]]
    nf = lambda r: r["answer"].strip().lower().startswith(NF)          # noqa: E731
    right = sum(bool(re.search(must[r["q"]], r["answer"].lower())) and not nf(r) for r in cov)
    lines.append(f"| {name} | {right} of {len(cov)} | {sum(map(nf, cov))} | {sum(map(nf, unc))} of {len(unc)} |")
text = "\n".join(lines) + "\nREADER DONE\n"
print(text)
(ROOT / f"logs/queue/{sys.argv[-1]}.reader.txt").write_text(text, encoding="utf-8")
