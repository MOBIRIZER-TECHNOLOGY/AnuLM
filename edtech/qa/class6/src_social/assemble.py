"""Assemble the hand-written social science rows (chNN.py in this folder) into edtech/qa/class6/social.jsonl.

Each chNN.py calls T(topic_id) then en(kind, difficulty, question, answer, opts=...) / hi(...).
Ids are given in order per topic and language. MCQ options are shuffled by a fixed per-row seed. Board is 'cbse': no Cambridge Stage 7 framework covers
social science, so no Cambridge topic maps to these topics.

    python -X utf8 edtech/qa/class6/src_social/assemble.py [ch01 ch02 ...]   # default: all chNN.py
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[3]

ROWS = []
STATE = {"tid": None}
COUNT = {}


def T(tid):
    STATE["tid"] = tid


def _add(lang, kind, d, q, a, opts=None, steps=None):
    tid = STATE["tid"]
    _, ch, tn = tid.split(".")
    n = COUNT[(tid, lang)] = COUNT.get((tid, lang), 0) + 1
    r = {"id": f"sst6_{lang}_{ch}_{tn}_{n:02d}", "subject": "social", "class": 6, "chapter_no": int(ch),
         "topic_id": tid, "lang": lang, "kind": kind, "difficulty": d, "board": "cbse",
         "question": q, "answer": a}
    if opts is not None:
        # the hand-written lists mostly put the right option second; shuffle by row id (repeatable) so the
        # position of the right answer gives nothing away
        opts = list(opts)
        random.Random(r["id"]).shuffle(opts)
        r["options"] = opts
    if steps is not None:
        r["steps"] = steps
    r["src"] = "anulm_written"
    ROWS.append(r)


def en(kind, d, q, a, opts=None, steps=None):
    _add("en", kind, d, q, a, opts, steps)


def hi(kind, d, q, a, opts=None, steps=None):
    _add("hi", kind, d, q, a, opts, steps)


def main(argv):
    files = sorted(HERE.glob("ch*.py"))
    if argv:
        files = [f for f in files if f.stem in argv]
    g = {"T": T, "en": en, "hi": hi}
    for f in files:
        exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), dict(g))
    out = ROOT / "edtech/qa/class6/social.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for r in ROWS:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(ROWS)} rows from {len(files)} files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
