"""Merge the multi-step training sources into one file for omni_train.py (AGENT_DISTILL_PLAN.md, Phase 4).

Probe 2 plateaued at ~58% of test traces on ~600 two-action training traces, so training takes every
clean source: the reviewed rewordings, the composed originals (right by construction, and unused
until probe 2), and the extra composed traces of `compose_traces.py --extra` with their rewordings.
Whole traces only, each message once, and none that is in the test file (original or reworded).
tests/test_merge_train.py.

    python -X utf8 mobile/agent/distill/merge_train.py --out data/omni/multistep_train_v2.jsonl \
        multistep_reworded_train multistep_train multistep_reworded_train_extra_s23 multistep_train_extra_s23
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data" / "omni"


def merge(sources: list[list[dict]], test_messages: set[str]) -> tuple[list[dict], Counter]:
    out, seen, stats = [], set(), Counter()
    for rows in sources:
        by = defaultdict(list)
        for r in rows:
            by[r["message"]].append(r)
        for msg, steps in by.items():
            steps.sort(key=lambda r: r["step"])
            if [r["step"] for r in steps] != list(range(1, len(steps) + 1)) or steps[-1]["answer"] != "done":
                stats["skip broken trace"] += 1
                continue
            if msg in test_messages:
                stats["skip in test"] += 1
                continue
            if msg in seen:
                stats["skip duplicate"] += 1
                continue
            seen.add(msg)
            out.extend(steps)
            stats["traces"] += 1
    return out, stats


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl", encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("sources", nargs="+", help="file stems under data/omni")
    a = ap.parse_args()
    # the fixed test set and every fresh check set (compose_traces.py --fresh) stay out of training
    names = ["multistep_test", "multistep_reworded_test"] + sorted(p.stem for p in DATA.glob("multistep*fresh*.jsonl")
                                                               if not p.stem.endswith(".log"))
    names += sorted(p.stem for p in DATA.glob("multiquery_eval_*.jsonl"))   # eval only (eval_multiquery.py)
    test ={r["message"] for name in names for r in read(name)}
    rows, stats = merge([read(s) for s in a.sources], test)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = Counter(("one" if r["src"].startswith("onestep") else "copy" if r["src"].startswith("ref") else "two")
                    for r in rows if r["step"] == 1)
    print(dict(stats), dict(kinds), f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
