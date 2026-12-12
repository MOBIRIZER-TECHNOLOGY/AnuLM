"""A review sheet for the reworded traces: what a person reads before any training (Phase 2b).

Picks kept rewordings (mostly Hindi and Hinglish, where the teacher is weakest) and writes a
checklist next to this script. Tick a box when the rewording means the same as the original,
and write what is wrong otherwise.

    python -X utf8 mobile/agent/distill/review_sample.py [--n 100] [--split train]
    python -X utf8 mobile/agent/distill/review_sample.py --round 2   # fresh rows, none from earlier sheets
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parents[2] / "data" / "omni"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="train")
    ap.add_argument("--round", type=int, default=1,
                    help="above 1: write REVIEW_<split>_round<N>.md, skipping rows already on earlier sheets")
    args = ap.parse_args()
    log = [json.loads(line) for line in open(OUT_DIR / f"multistep_reworded_{args.split}.log.jsonl", encoding="utf-8")]
    kept = [d for d in log if not d["problems"]]
    reviewed = set()
    for f in HERE.glob(f"REVIEW_{args.split}*.md"):
        for line in open(f, encoding="utf-8"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 5 and cells[0].isdigit():
                reviewed.add(cells[4])
    pool_all = [d for d in kept if d["now"] not in reviewed] if args.round > 1 else kept
    drops = Counter("calculator result changed" if p.startswith("calculator") else p.split(" '")[0] for d in log for p in d["problems"])
    rnd = random.Random(7 * args.round)
    share = {"hi": 0.45, "hi-latn": 0.35, "en": 0.20}
    pick = []
    for lang, s in share.items():
        pool = [d for d in pool_all if d["lang"] == lang]
        rnd.shuffle(pool)
        pick += pool[: round(args.n * s)]
    title = f"({args.split})" if args.round == 1 else f"({args.split}, round {args.round}: rows not on earlier sheets)"
    lines = [f"# Review: reworded two-step commands {title}", "",
             f"Kept {len(kept)} of {len(log)} rewordings. Tick a box when the new wording asks for exactly "
             "the same two actions, in the same order, with the same details. Otherwise write what is wrong "
             "after it. Language shares: 45% Hindi, 35% Hinglish, 20% English.", "",
             "Why rewordings were dropped:", ""]
    lines += [f"- {k}: {v}" for k, v in drops.most_common()]
    lines += ["", "| # | ok | language | original | reworded |", "|---|---|---|---|---|"]
    for i, d in enumerate(pick, 1):
        lines.append(f"| {i} | [ ] | {d['lang']} | {d['was']} | {d['now']} |")
    out = HERE / (f"REVIEW_{args.split}.md" if args.round == 1 else f"REVIEW_{args.split}_round{args.round}.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(pick)} rows -> {out}")


if __name__ == "__main__":
    main()
