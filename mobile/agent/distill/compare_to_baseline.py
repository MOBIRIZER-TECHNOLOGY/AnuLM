"""Compare a new agent model with the demo baseline (v6) on the fixed sets, and fail on a drop.

v8 scored 3-5 points under v6 and it was found by hand (OVERNIGHT_LOG.md, 15:10). This makes the check
automatic: every new version is scored on the same frozen sets as v6 and compared message by message.

The fixed sets (their sha256 goes in the report, so a changed file is seen):
  data/omni/multistep_test.jsonl ............ "test"  (eval_multistep.py, default --test)
  data/omni/multistep_reworded_fresh_s41.jsonl "fresh" (eval_multistep.py --test …)
  data/omni/multiquery_eval_*.jsonl .......... "multi" (eval_multiquery.py, model alone)

Inputs are the eval outputs, never a model run (the GPU stays with training):
  logs/agent_distill/test_<tag>.json, fresh_s41_<tag>.json, multiquery_<tag>.json

    python -X utf8 mobile/agent/distill/compare_to_baseline.py v10 [--base v6_now] [--mq-base v6_cpu]
        -> logs/agent_distill/compare_<tag>_vs_<base>.md; exit 1 on FAIL

FAIL when, against the baseline: a set's whole score drops by more than ALL_DROP points, or a group
(kind or language, n >= MIN_N) by more than GROUP_DROP. The report lists every message the baseline got
right and the new model got wrong, grouped by kind, so a pattern (v8: calculate-then-note -> SMS) shows.
tests/test_compare_to_baseline.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "logs" / "agent_distill"
DATA = ROOT / "data" / "omni"
ALL_DROP, GROUP_DROP, MIN_N = 1.0, 5.0, 20
FIXED = ["multistep_test.jsonl", "multistep_reworded_fresh_s41.jsonl"]


def truth(x) -> bool:
    return x is True or x == "True" or x == 1


def multistep_rows(d: dict) -> dict[str, dict]:
    """message -> {kind, lang, ok}: right by the route the planner takes (the loop's plan or the phone's)."""
    out = {}
    for t in d["traces"]:
        ok = truth(t["loop_full"]) if t.get("choice") == "loop" else truth(t["phone_full"])
        out[t["message"]] = {"kind": t["kind"], "lang": t["lang"], "ok": ok}
    return out


def multiquery_rows(rows: list[dict]) -> dict[str, dict]:
    """message -> {kind, lang, ok}: the model's own full plan (what training changes)."""
    return {r["message"]: {"kind": r["kind"], "lang": r["lang"], "ok": truth(r["model"]["full"])} for r in rows}


def pct(rows) -> float:
    rows = list(rows)
    return 100.0 * sum(r["ok"] for r in rows) / len(rows) if rows else 0.0


def compare(new: dict[str, dict], base: dict[str, dict], name: str) -> tuple[list[str], list[str], list[tuple]]:
    """(report lines, failures, regressions) for one set, on the messages both runs scored."""
    common = sorted(set(new) & set(base))
    lines, fails = [], []
    if len(common) < len(base):
        fails.append(f"{name}: only {len(common)} of the baseline's {len(base)} messages scored")
    a, b = pct(new[m] for m in common), pct(base[m] for m in common)
    lines.append(f"| {name} | all | {len(common)} | {b:.1f} | {a:.1f} | {a - b:+.1f} |")
    if b - a > ALL_DROP:
        fails.append(f"{name}: {a:.1f}% vs {b:.1f}% ({a - b:+.1f} points)")
    for field in ("kind", "lang"):
        groups = sorted({base[m][field] for m in common})
        for g in groups:
            ms = [m for m in common if base[m][field] == g]
            a, b = pct(new[m] for m in ms), pct(base[m] for m in ms)
            lines.append(f"| {name} | {field}={g} | {len(ms)} | {b:.1f} | {a:.1f} | {a - b:+.1f} |")
            if len(ms) >= MIN_N and b - a > GROUP_DROP:
                fails.append(f"{name} {field}={g}: {a:.1f}% vs {b:.1f}% ({a - b:+.1f} points, n={len(ms)})")
    regress = [(name, base[m]["kind"], base[m]["lang"], m) for m in common if base[m]["ok"] and not new[m]["ok"]]
    return lines, fails, regress


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="the new model's tag, as in logs/agent_distill/test_<tag>.json")
    ap.add_argument("--base", default="v6_now", help="baseline tag for test/fresh (v6 scored with today's planner)")
    ap.add_argument("--mq-base", default="v6_cpu", help="baseline tag for multiquery_<tag>.json")
    a = ap.parse_args(argv)
    lines = [f"# {a.tag} vs {a.base} on the fixed sets", "",
             "Fixed sets (sha256, first 16): " + ", ".join(f"`{n}` {sha(DATA / n)}" for n in FIXED)
             + ", multi-query " + ", ".join(f"`{p.name}` {sha(p)}" for p in sorted(DATA.glob("multiquery_eval_*.jsonl"))), "",
             "| set | group | n | base % | new % | change |", "|---|---|---|---|---|---|"]
    fails, regress = [], []
    for name, stem in (("test", "test"), ("fresh", "fresh_s41")):
        pn, pb = LOGS / f"{stem}_{a.tag}.json", LOGS / f"{stem}_{a.base}.json"
        if not pn.exists() or not pb.exists():
            fails.append(f"{name}: missing {pn.name if not pn.exists() else pb.name}")
            continue
        l, f, r = compare(multistep_rows(json.load(open(pn, encoding="utf-8"))),
                          multistep_rows(json.load(open(pb, encoding="utf-8"))), name)
        lines += l; fails += f; regress += r
    pn, pb = LOGS / f"multiquery_{a.tag}.json", LOGS / f"multiquery_{a.mq_base}.json"
    if pn.exists() and pb.exists():
        l, f, r = compare(multiquery_rows(json.load(open(pn, encoding="utf-8"))),
                          multiquery_rows(json.load(open(pb, encoding="utf-8"))), "multi (model)")
        lines += l; fails += f; regress += r
    else:
        lines.append(f"| multi (model) | not scored | | | | ({pn.name if not pn.exists() else pb.name} missing) |")
    verdict = "FAIL" if fails else "PASS"
    lines = [f"**{verdict}**" + ("" if not fails else ": " + "; ".join(fails)), ""] + lines
    by = defaultdict(list)
    for name, kind, lang, m in regress:
        by[(name, kind)].append((lang, m))
    lines += ["", f"## Right with {a.base}, wrong with {a.tag}: {len(regress)}", ""]
    for (name, kind), ms in sorted(by.items(), key=lambda x: -len(x[1])):
        lines.append(f"- {name} / {kind}: {len(ms)} ({dict(Counter(l for l, _ in ms))})")
        lines += [f"  - [{l}] {m}" for l, m in ms[:8]]
    out = LOGS / f"compare_{a.tag}_vs_{a.base}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:2]))
    print(f"report: {out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
