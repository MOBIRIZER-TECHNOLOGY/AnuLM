"""One table of every version the queue has scored, for a person to read: logs/queue/SUMMARY.md. Plain counting, no AI.

    python -X utf8 experiments/queue/summary.py v25
"""
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
VERSIONS = ["v17", "v23", "v24", "v25", "v26", "v27", "v28"]
PASS = {"dev": 90, "v3val": 85, "reasoning": 90, "gate test": 90} | {f"tool choice {v}": 90 for v in ("v16", "v17", "v18", "v20", "v21", "v22")}
rows = {}
for v in VERSIONS:
    f = R / f"logs/queue/{v}.scores.txt"
    for name, pct in re.findall(r"^(.+?)\s+([\d.]+)%\s+\(\d+\)", f.read_text(encoding="utf-8") if f.exists() else "", re.M):
        rows.setdefault(name, {})[v] = float(pct)
    for f in (R / f"logs/tutor/{v}_schoolbench.json", R / f"logs/tutor/{v}_schoolbench_6_10.json"):
        if f.exists():
            res = json.loads(f.read_text(encoding="utf-8"))
            for s, d in res["summary"]["by_set"].items() if "seconds" in res else ():      # "seconds" is written only at the end of a test
                rows.setdefault("school: " + s, {})[v] = d["acc"]
have = [v for v in VERSIONS if any(v in r for r in rows.values())]
out = ["# Scores of the training queue (per cent right)", "", "| test | pass mark | " + " | ".join(have) + " |", "|" + "---|" * (len(have) + 2)]
out += [f"| {n} | {PASS.get(n, '-')} | " + " | ".join(f"{r[v]:.1f}" if v in r else "-" for v in have) + " |" for n, r in rows.items()]
out += ["", "A version may be released only if it reaches every pass mark (a missing gate test means a mark was missed). What was published or kept: uploads.log."]
for v in have:
    got = {n: r[v] for n, r in rows.items() if n in PASS and v in r}
    if got:
        miss = [n for n in PASS if got.get(n, -1) < PASS[n]]
        out.append(f"- {v}: " + ("every mark reached" if not miss else "missed or not run: " + ", ".join(miss)))
(R / "logs/queue/SUMMARY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
if len(sys.argv) > 1:
    (R / f"logs/queue/{sys.argv[1]}.summary.txt").write_text("SUMMARY DONE\n", encoding="utf-8")
