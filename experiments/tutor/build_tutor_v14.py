"""Builds the v14 tutor training set from our own Class 6 Q&A (edtech/qa/class6/*.jsonl, src anulm_written).

    python -X utf8 experiments/tutor/build_tutor_v14.py      -> data/edtech/tutor_v14/{train,validation}.jsonl

- MCQ rows get their options in the question, shuffled with a seed from the row id (the sources often put the
  right option first; no answer names an option by its letter, checked here), labelled (a)(b)(c)(d) in English
  and (क)(ख)(ग)(घ) in Hindi. Rows whose question already lists the options are left as written.
- validation = rows whose id hashes into 1 of 25 buckets (~4%), used only with --held; never an eval set.
- Keeps question/answer/lang/src plus subject, kind, topic_id, board, id for review.
"""
from __future__ import annotations

import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "edtech" / "tutor_v14"
LETTER = re.compile(r"\(\s*[a-dA-Dक-घ]\s*\)|\boption [a-d]\b|विकल्प\s*\(?[a-dक-घ]\b", re.I)
LAB = {"en": "abcd", "hi": "कखगघ"}


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:12], 16)


def main() -> int:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "edtech/qa/class6/*.jsonl"))):
        rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    out, pos = [], Counter()
    for r in rows:
        assert r["src"] == "anulm_written", r["id"]
        q = r["question"].strip()
        if r["kind"] == "mcq" and r.get("options") and not all(o in q for o in r["options"]):
            if LETTER.search(r["answer"]):
                sys.exit(f"{r['id']}: answer names an option letter; can't shuffle")
            opts = list(r["options"])
            random.Random(h(r["id"])).shuffle(opts)
            right = sorted((i for i, o in enumerate(opts) if r["answer"].strip().startswith(o.strip())), key=lambda i: -len(opts[i]))
            if not right: sys.exit(f"{r['id']}: answer does not start with an option")
            pos[right[0]] += 1
            lab = LAB["hi" if r["lang"] == "hi" else "en"]
            q += "\n" + "  ".join(f"({lab[i]}) {o}" for i, o in enumerate(opts))
        out.append({"question": q, "answer": r["answer"].strip(), "lang": r["lang"], "src": r["src"],
                    "subject": r["subject"], "kind": r["kind"], "topic_id": r["topic_id"], "board": r["board"], "id": r["id"]})
    OUT.mkdir(parents=True, exist_ok=True)
    val = [x for x in out if h("val:" + x["id"]) % 25 == 0]
    tr = [x for x in out if h("val:" + x["id"]) % 25 != 0]
    for name, rs in (("train", tr), ("validation", val)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for x in rs: fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"rows {len(out)}  train {len(tr)}  validation {len(val)}")
    print("lang", dict(Counter(x["lang"] for x in out)), "subject", dict(Counter(x["subject"] for x in out)))
    print("right option position after shuffle (QA_SPEC: the answer starts with the right option):", dict(sorted(pos.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
