"""Score a checkpoint on writing tool calls itself (Task A), against the held-out test set.

    python mobile/agent/eval_toolcall.py --ckpt ckpt_omni_tools.pt [--limit 1500] [--out ...json]

The model sees the training prompt ("फ़ोन टूल कॉल: <message>") and writes, greedily,
`tool {json}` or `answer` / `unsupported`. Reported:
  tool      the right tool (or answer/unsupported)
  exact     tool and every argument span exactly right
  args      among right-tool rows that take arguments, all arguments right
  json_ok   among tool rows, the arguments parse as JSON
  rules_then_model  the tool as the app picks it: a rule when one fires, else the model
  rules     the phone's rules alone (agent.rule_tool) on the same rows, for comparison: where
            no rule fires, the app asks the model, so this is a floor, not a competitor
Breakdowns by source (massive / gen), language and gold tool.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def split(ans: str):
    ans = ans.strip()
    name, _, rest = ans.partition(" ")
    if not rest:
        return name, None
    try:
        return name, json.loads(rest)
    except json.JSONDecodeError:
        return name, "BAD"


def sample(rows, limit, seed=0):
    """Every gold tool represented: up to limit rows, stratified by tool."""
    by = defaultdict(list)
    for r in rows:
        by[r["tool"]].append(r)
    rnd = random.Random(seed)
    for v in by.values():
        rnd.shuffle(v)
    out, i = [], 0
    while len(out) < limit and any(i < len(v) for v in by.values()):
        for v in by.values():
            if i < len(v) and len(out) < limit:
                out.append(v[i])
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", default=str(ROOT / "data/omni/toolcall_test.jsonl"))
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--constrained", action="store_true", help="decode inside the tool grammar (toolcall_decode.py)")
    a = ap.parse_args()

    import torch  # noqa: F401
    from anulm.data.make_qa import PROMPT, PROMPTS
    from anulm.multimodal.omni_eval import greedy, load
    import agent as P

    rows = sample([json.loads(l) for l in open(a.test, encoding="utf-8")], a.limit)
    m, tok, tv = load(a.ckpt, a.device)
    t0 = time.time()
    tot = Counter()
    groups = defaultdict(Counter)
    misses = []
    for r in rows:
        p = tok.encode(PROMPTS.get(r["lang"], PROMPT).format(q=r["question"]))
        if a.constrained:
            from anulm.inference.toolcall_decode import constrained_call
            hyp = constrained_call(m, tok, p, r["message"], tv, device=a.device)
        else:
            hyp = greedy(m, tok, p, tv, max_new=48, device=a.device)
        gn, ga = split(r["answer"])
        hn, ha = split(hyp)
        rule = P.rule_tool(r["message"])
        both = rule or hn                       # the app: a rule if one fires, else the model
        c = Counter(n=1, tool=hn == gn, exact=(hn == gn and ha == ga),
                    rules=(rule or "answer") == gn if gn != "unsupported" else rule is None,
                    combined=both == gn)
        if ga:
            c["tool_rows"] += 1
            c["json_ok"] += ha not in (None, "BAD")
            if hn == gn:
                c["args_n"] += 1
                c["args"] += ha == ga
        tot.update(c)
        src = "massive" if r["src"].startswith("massive") else "gen"
        for g in (f"src={src}", f"lang={r['lang']}", f"tool={gn}"):
            groups[g].update(c)
        if not c["exact"] and len(misses) < 60:
            misses.append({"message": r["message"], "gold": r["answer"], "hyp": hyp})

    def pct(c, k, n="n"):
        return round(100 * c[k] / c[n], 1) if c[n] else None

    def row(c):
        return {"n": c["n"], "tool": pct(c, "tool"), "exact": pct(c, "exact"), "args": pct(c, "args", "args_n"),
                "json_ok": pct(c, "json_ok", "tool_rows"), "rules": pct(c, "rules"),
                "rules_then_model": pct(c, "combined")}

    res = {"ckpt": a.ckpt, "constrained": a.constrained, "all": row(tot), "groups": {g: row(c) for g, c in sorted(groups.items())},
           "seconds": round(time.time() - t0), "misses": misses}
    print(json.dumps({k: res[k] for k in ("ckpt", "all", "seconds")}, ensure_ascii=False))
    for g, v in res["groups"].items():
        print(f"  {g:24s} {v}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
