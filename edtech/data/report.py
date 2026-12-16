"""Print the review tables for data/edtech/open/chunks.jsonl (Markdown), for REVIEW_open_sources.md.

    python -X utf8 edtech/data/report.py [--samples 10] [--seed 2026]
"""
from __future__ import annotations

import argparse
import collections
import json
import random

from common import OPEN, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rows = list(read_jsonl(OPEN / "chunks.jsonl"))
    by = collections.defaultdict(lambda: [0, 0, set()])
    for r in rows:
        k = (r["src"], r["lang"])
        by[k][0] += 1
        by[k][1] += r["words"]
        by[k][2].add(r["doc_id"])
    print("| source | lang | documents | chunks | words |\n|---|---|---|---|---|")
    for (s, l), (c, w, d) in sorted(by.items()):
        print(f"| {s} | {l} | {len(d):,} | {c:,} | {w:,} |")
    print(f"| **total** | | {len({r['doc_id'] for r in rows}):,} | {len(rows):,} | {sum(r['words'] for r in rows):,} |\n")
    sub = collections.defaultdict(collections.Counter)
    for r in rows:
        sub[r["subject"]][r["lang"]] += 1
    print("| subject | en chunks | hi chunks |\n|---|---|---|")
    for s in sorted(sub):
        print(f"| {s} | {sub[s]['en']:,} | {sub[s]['hi']:,} |")
    print()
    tp = collections.Counter((r["subject"], r["topic"]) for r in rows)
    print("Top topics:", "; ".join(f"{s}/{t} {n}" for (s, t), n in tp.most_common(25)))
    print("Untagged (topic 'other'):", sum(n for (s, t), n in tp.items() if t == "other"))
    w = sorted(r["words"] for r in rows)
    print(f"Chunk words: min {w[0]}, median {w[len(w) // 2]}, max {w[-1]}\n")
    rng = random.Random(args.seed)
    srcs = sorted({r["src"] for r in rows})
    picks = []
    for i in range(args.samples):   # spread the samples over sources and languages
        s = srcs[i % len(srcs)]
        pool = [r for r in rows if r["src"] == s and (r["lang"] == "hi") == (i % 2 == 1)] or \
               [r for r in rows if r["src"] == s]
        picks.append(rng.choice(pool))
    for r in picks:
        t = r["text"].replace("\n", " / ")
        print(f"- `{r['id']}` ({r['src']}, {r['lang']}, {r['subject']} / {r['topic']}, class {r['class_hint']}, "
              f"{r['words']} words): {t[:420]}{'…' if len(t) > 420 else ''}")
        print(f"  - attribution: {r['attribution'][:200]}")


if __name__ == "__main__":
    main()
