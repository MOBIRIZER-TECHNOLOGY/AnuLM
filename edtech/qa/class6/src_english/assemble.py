"""Assemble the hand-written English rows (chNNN.py in this folder) into edtech/qa/class6/english.jsonl.

Each chNNN.py calls T(topic_id) then en(kind, difficulty, question, answer, opts=...) / hi(...).
Ids are given in order per topic and language; board is 'both' when a Cambridge Stage 7 topic maps to the topic,
else 'cbse'.

    python -X utf8 assemble.py                       # all chapters -> edtech/qa/class6/english.jsonl
    python -X utf8 assemble.py --only ch001,ch002 --out <scratch.jsonl>   # some chapters, for checking
"""
import argparse
import json
import zlib
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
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
    r = {"id": f"eng6_{lang}_{ch}_{tn}_{n:02d}", "subject": "english", "class": 6, "chapter_no": int(ch),
         "topic_id": tid, "lang": lang, "kind": kind, "difficulty": d,
         "board": "both" if tid in MAPPED else "cbse", "question": q, "answer": a}
    if opts is not None:
        r["options"] = _place(r["id"], a, list(opts))
    if steps is not None:
        r["steps"] = steps
    r["src"] = "anulm_written"
    ROWS.append(r)


def _place(rid, answer, opts):
    """The writers list the right option first; move it to a fixed position picked from the row id (crc32), so the
    key is not always option one. The other options keep their order."""
    right = [o for o in opts if answer.startswith(o) and (len(answer) == len(o) or not answer[len(o)].isalnum())]
    if len(right) != 1:
        return opts
    rest = [o for o in opts if o != right[0]]
    k = zlib.crc32(rid.encode("utf-8")) % len(opts)
    return rest[:k] + right + rest[k:]


def en(kind, d, q, a, opts=None, steps=None):
    _add("en", kind, d, q, a, opts, steps)


def hi(kind, d, q, a, opts=None, steps=None):
    _add("hi", kind, d, q, a, opts, steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list of file stems, e.g. ch001,ch101")
    ap.add_argument("--out", default=str(ROOT / "edtech/qa/class6/english.jsonl"))
    a = ap.parse_args()
    files = sorted(HERE.glob("ch*.py"))
    if a.only:
        keep = set(a.only.split(","))
        files = [f for f in files if f.stem in keep]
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
