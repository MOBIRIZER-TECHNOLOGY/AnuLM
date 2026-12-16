"""Assemble the hand-written Class 6 Hindi rows (chNNN.py in this folder) into edtech/qa/class6/hindi.jsonl.

Each chNNN.py calls T(topic_id) then en(kind, difficulty, question, answer, opts=..., steps=...) / hi(...).
Ids are given in order per topic and language. Every Hindi topic is CBSE only, so board is 'cbse'.

    python -X utf8 assemble.py                      # all files -> edtech/qa/class6/hindi.jsonl
    python -X utf8 assemble.py --only ch004 ch005 --out <scratch.jsonl>   # a few files, for checking while writing
"""
import argparse
import json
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
    r = {"id": f"hin6_{lang}_{ch}_{tn}_{n:02d}", "subject": "hindi", "class": 6, "chapter_no": int(ch),
         "topic_id": tid, "lang": lang, "kind": kind, "difficulty": d, "board": "cbse",
         "question": q, "answer": a}
    if opts is not None:
        r["options"] = opts
    if steps is not None:
        r["steps"] = steps
    r["src"] = "anulm_written"
    ROWS.append(r)


def en(kind, d, q, a, opts=None, steps=None):
    _add("en", kind, d, q, a, opts, steps)


def hi(kind, d, q, a, opts=None, steps=None):
    _add("hi", kind, d, q, a, opts, steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="file stems, e.g. ch004 ch101")
    ap.add_argument("--out", default=str(ROOT / "edtech/qa/class6/hindi.jsonl"))
    a = ap.parse_args()
    files = sorted(HERE.glob("ch*.py"))
    if a.only:
        files = [f for f in files if f.stem in set(a.only)]
    g = {"T": T, "en": en, "hi": hi}
    for f in files:
        exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), dict(g))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for r in ROWS:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(ROWS)} rows from {len(files)} files -> {out}")


if __name__ == "__main__":
    main()
