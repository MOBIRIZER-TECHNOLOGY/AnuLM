"""Assemble the hand-written Cambridge-only rows (cam_*.py in this folder) into
edtech/qa/class6/cambridge_extra.jsonl.

These are the Cambridge Lower Secondary Stage 7 topics marked cbse "extra" in
edtech/syllabus/cambridge_stage7.json (taught at Stage 7, not in CBSE Class 6). Rows use the cam7 topic id,
chapter_no 0 and board "cambridge"; ids look like mat6_en_cam_n2_01 (QA_SPEC.md).

Each cam_*.py calls T(topic_id) then en(kind, difficulty, question, answer, opts=..., steps=...) / hi(...).
Topic names come from the syllabus file; every sentence is our own writing.

check_qa.py --full only counts CBSE topics, so this script checks the coverage of the Cambridge topics itself:
8+ rows per topic and language, a real_life and a misconception row (maths also worked and numeric), and
difficulties 1, 2 and 3.

MCQ options are written with the right one wherever it fell; here the right option is moved so that the key
positions are spread evenly (the n-th MCQ row puts its key at position n mod number-of-options), because a key
that mostly sits in one place teaches the model a position bias. The answer names the option, not its place.
"""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
cam = json.loads((ROOT / "edtech/syllabus/cambridge_stage7.json").read_text(encoding="utf-8"))
EXTRA = {t["id"]: s["subject"] for s in cam["subjects"] for t in s["topics"] if t["cbse"] == "extra"}
CODES = {"maths": "mat", "science": "sci", "english": "eng"}

ROWS = []
STATE = {"tid": None, "mcq": 0}
COUNT = {}


def T(tid):
    if tid not in EXTRA:
        raise SystemExit(f"{tid} is not a Cambridge 'extra' topic")
    STATE["tid"] = tid


def _add(lang, kind, d, q, a, opts=None, steps=None):
    tid = STATE["tid"]
    subj = EXTRA[tid]
    n = COUNT[(tid, lang)] = COUNT.get((tid, lang), 0) + 1
    r = {"id": f"{CODES[subj]}6_{lang}_cam_{tid.split('.')[-1]}_{n:02d}", "subject": subj, "class": 6,
         "chapter_no": 0, "topic_id": tid, "lang": lang, "kind": kind, "difficulty": d,
         "board": "cambridge", "question": q, "answer": a}
    if opts is not None:
        key = [o for o in opts if a.startswith(o)]
        if len(key) == 1:
            rest = [o for o in opts if o != key[0]]
            pos = STATE["mcq"] % len(opts)
            opts = rest[:pos] + key + rest[pos:]
        STATE["mcq"] += 1
        r["options"] = opts
    if steps is not None:
        r["steps"] = steps
    r["src"] = "anulm_written"
    ROWS.append(r)


def en(kind, d, q, a, opts=None, steps=None):
    _add("en", kind, d, q, a, opts, steps)


def hi(kind, d, q, a, opts=None, steps=None):
    _add("hi", kind, d, q, a, opts, steps)


def coverage(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["topic_id"], r["lang"])].append(r)
    probs = []
    done = sorted({r["topic_id"] for r in rows})
    for tid in done:
        for lang in ("hi", "en"):
            rs = by.get((tid, lang), [])
            kinds = {r["kind"] for r in rs}
            need = {"real_life", "misconception"} | ({"worked", "numeric"} if EXTRA[tid] == "maths" else set())
            if len(rs) < 8:
                probs.append(f"{tid} {lang}: {len(rs)} rows")
            if need - kinds:
                probs.append(f"{tid} {lang}: no {sorted(need - kinds)}")
            if {r["difficulty"] for r in rs} != {1, 2, 3}:
                probs.append(f"{tid} {lang}: difficulties {sorted({r['difficulty'] for r in rs})}")
    return done, probs


def main():
    files = sorted(HERE.glob("cam_*.py"))
    g = {"T": T, "en": en, "hi": hi}
    for f in files:
        exec(compile(f.read_text(encoding="utf-8"), str(f), "exec"), dict(g))
    out = ROOT / "edtech/qa/class6/cambridge_extra.jsonl"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for r in ROWS:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    done, probs = coverage(ROWS)
    print(f"{len(ROWS)} rows from {len(files)} files -> {out}")
    print(f"topics done: {len(done)} of {len(EXTRA)}; missing: {sorted(set(EXTRA) - set(done))}")
    for p in probs:
        print("coverage:", p)
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
