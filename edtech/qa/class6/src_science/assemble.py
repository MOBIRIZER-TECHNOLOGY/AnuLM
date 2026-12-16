"""Assemble the hand-written science rows (chNN.py in this folder) into edtech/qa/class6/science.jsonl.

Each chNN.py calls T(topic_id) then en(kind, difficulty, question, answer, opts=..., steps=...) / hi(...).
Ids are given in order per topic and language; board is 'both' when a Cambridge Stage 7 topic maps to the topic.
MCQ options are written with the right one anywhere; here the right option is moved to a position picked from a
hash of the row id, so the key is spread over all positions (the answer starts with the option text, not a letter).
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path("C:/workspace/AnuLM-clean")
cam = json.loads((ROOT / "edtech/syllabus/cambridge_stage7.json").read_text(encoding="utf-8"))
MAPPED = {i for s in cam["subjects"] for t in s["topics"] if t["cbse"] != "extra" for i in t["cbse"]}

ROWS = []
STATE = {"tid": None}
COUNT = {}


def T(tid):
    STATE["tid"] = tid


def _add(lang, kind, d, q, a, opts=None, steps=None):
    tid = STATE["tid"]
    _, ch, tn = tid.split(".")
    n = COUNT[(tid, lang)] = COUNT.get((tid, lang), 0) + 1
    r = {"id": f"sci6_{lang}_{ch}_{tn}_{n:02d}", "subject": "science", "class": 6, "chapter_no": int(ch),
         "topic_id": tid, "lang": lang, "kind": kind, "difficulty": d,
         "board": "both" if tid in MAPPED else "cbse", "question": q, "answer": a}
    if opts is not None:
        right = [o for o in opts if a.startswith(o)]
        if len(right) == 1:
            rest = [o for o in opts if o != right[0]]
            k = int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % len(opts)
            opts = rest[:k] + right + rest[k:]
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
    files = sorted(HERE.glob("ch*.py"))
    g = {"T": T, "en": en, "hi": hi}
    for f in files:
        exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), dict(g))
    out = ROOT / "edtech/qa/class6/science.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for r in ROWS:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(ROWS)} rows from {len(files)} files -> {out}")


if __name__ == "__main__":
    main()
