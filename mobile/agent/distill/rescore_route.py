"""Re-score the app's route (mixed_loop_full) from an eval_multistep.py json, on the CPU, no model.

eval_multistep.py saves every trace's phone plan, closed-loop plan and their verdicts (`traces`).
multistep.choose decides from those alone, so a change to choose can be scored exactly without
decoding again: this prints mixed_loop_full as logged, under the rule before same_tools_loop (the
phone route always kept the phone's plan) and under multistep.choose as it is now, with the traces
that move, overall and per language and kind.

    python -X utf8 mobile/agent/distill/rescore_route.py logs/agent_distill/test_v6.json [more.json] [--show 10]

The v3 jsons (test_v3_guard.json, fresh_s41_v3_guard.json) predate `traces` (they hold only the
first 40 misses per path); this refuses them rather than guess.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import multistep as MS  # noqa: E402


def right(t: dict, which: str) -> bool:
    return t["loop_full"] if which == "loop" else t["phone_full"]


def before(t: dict) -> str:
    """The choice under the rule before same_tools_loop: the model route is unchanged."""
    return "phone" if MS.mixed_route(t["phone_plan"]) == "phone" else MS.choose(t["phone_plan"], lambda: t["loop"])[0]


def rescore(traces: list[dict]) -> dict:
    """{"n", "logged", "before", "now", "gain": [...], "lose": [...], "groups": {g: Counter}}."""
    out = {"n": len(traces), "logged": 0, "before": 0, "now": 0, "gain": [], "lose": [], "switched": 0}
    groups = defaultdict(Counter)
    for t in traces:
        now = MS.choose(t["phone_plan"], lambda: t["loop"])[0]
        old = before(t)
        r_now, r_old = right(t, now), right(t, old)
        out["logged"] += right(t, t["choice"])
        out["before"] += r_old
        out["now"] += r_now
        out["switched"] += now != old
        if r_now and not r_old:
            out["gain"].append(t["message"])
        if r_old and not r_now:
            out["lose"].append(t["message"])
        for g in (f"lang={t['lang']}", f"kind={t['kind']}"):
            groups[g].update(n=1, before=r_old, now=r_now)
    out["groups"] = dict(groups)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--show", type=int, default=10, help="traces that move, shown per direction")
    a = ap.parse_args()
    bad = 0
    for f in a.jsons:
        d = json.load(open(f, encoding="utf-8"))
        if "traces" not in d:
            print(f"{f}: no per-trace plans (`traces`): written before eval_multistep.py logged them; rerun it")
            bad += 1
            continue
        r = rescore(d["traces"])
        n = r["n"]
        pct = lambda k: round(100 * r[k] / n, 1)           # noqa: E731
        print(f"{f}: {n} traces; mixed_loop_full logged {pct('logged')}%  (json all: "
              f"{d['all'].get('mixed_loop_full')}%), before {pct('before')}%, now {pct('now')}%  "
              f"+{len(r['gain'])} -{len(r['lose'])}  ({r['switched']} choices changed)")
        for g, c in sorted(r["groups"].items()):
            print(f"  {g:22s} n={c['n']:4d} before {100 * c['before'] / c['n']:5.1f}%  now {100 * c['now'] / c['n']:5.1f}%")
        for name in ("gain", "lose"):
            for m in r[name][: a.show]:
                print(f"  {name}: {m}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
