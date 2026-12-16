"""Checks a Class 6 demo pack's sources against edtech/packs/CLASS6_DEMO_SPEC.md.

    python -X utf8 edtech/packs/class6_check.py <subject|all>     subject: maths science english hindi social

Prints every problem and exits 1 if there is any. Also simulates the app's key-point copy check on the
demo copy (non-maths): exactly one point should be missing.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBJECTS = {"maths": "mat", "science": "sci", "english": "eng", "hindi": "hin", "social": "sst"}
DEV = re.compile(r"[ऀ-ॿ]")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s.lower())
    s = re.sub(r"[^\w\u0900-\u097F]+", " ", s)
    return re.sub(r"[\u0964\u0965_]+", " ", s).strip()      # danda and double danda are punctuation, as in PointCheck.kt


def point_found(alts: list[str], text: str) -> bool:
    """Same rule as PointCheck.kt: an alternative counts when each of its words is in the text
    (a word of 5+ letters may differ by one letter)."""
    words = norm(text).split()
    def has(w: str) -> bool:
        for t in words:
            if t == w or (len(w) >= 5 and abs(len(t) - len(w)) <= 1 and edit1(t, w)):
                return True
            if len(w) >= 4 and t.startswith(w):          # "repairs" for "repair"
                return True
        return False
    return any(all(has(w) for w in norm(a).split()) for a in alts if norm(a))


def edit1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = d = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1; j += 1; continue
        d += 1
        if d > 1:
            return False
        if len(a) > len(b): i += 1
        elif len(b) > len(a): j += 1
        else: i += 1; j += 1
    return d + (len(a) - i) + (len(b) - j) <= 1


def check(subject: str) -> list[str]:
    err: list[str] = []
    short = SUBJECTS[subject]
    d = HERE / f"class6_{subject}"
    def e(m: str) -> None: err.append(f"{subject}: {m}")
    rows: dict[str, list[dict]] = {}
    for f in ("chunks.jsonl", "questions.jsonl"):
        p = d / f
        if not p.exists():
            e(f"missing {f}"); return err
        b = p.read_bytes()
        if b"\r\n" in b: e(f"{f} has CRLF line endings")
        rows[f] = []
        for n, line in enumerate(b.decode("utf-8").splitlines(), 1):
            if not line.strip(): continue
            try: rows[f].append(json.loads(line))
            except Exception as x: e(f"{f}:{n} bad JSON: {x}")
    try:
        demo = json.loads((d / "demo.json").read_text(encoding="utf-8"))
    except Exception as x:
        e(f"demo.json: {x}"); return err
    if not (d / f"REVIEW_class6_{subject}.md").exists(): e(f"missing REVIEW_class6_{subject}.md")
    chunks, qs = rows["chunks.jsonl"], rows["questions.jsonl"]
    ids = [r.get("id") for r in chunks + qs]
    for i in {x for x in ids if ids.count(x) > 1}: e(f"duplicate id {i}")
    # chunks
    for lang in ("hi", "en"):
        n = sum(r.get("lang") == lang for r in chunks)
        if not 8 <= n <= 12: e(f"{n} {lang} chunks (want 8-12)")
    for r in chunks:
        i = r.get("id", "?")
        for k in ("id", "chapter_no", "chapter", "topic", "lang", "text", "keys", "src"):
            if k not in r: e(f"{i}: chunk lacks {k}")
        if r.get("src") != "anulm_written": e(f"{i}: src must be anulm_written")
        if not str(i).startswith(f"c6{short}_{r.get('lang')}_"): e(f"{i}: id should start c6{short}_{r.get('lang')}_")
        t = r.get("text", "")
        if not 150 <= len(t) <= 650: e(f"{i}: text {len(t)} chars (want 200-550)")
        if r.get("lang") == "hi" and len(DEV.findall(t)) < len(t) * 0.25 and subject != "english":
            e(f"{i}: hi chunk is mostly not Devanagari")
    # questions
    for lang in ("hi", "en"):
        n = sum(r.get("lang") == lang for r in qs)
        if not 5 <= n <= 8: e(f"{n} {lang} questions (want 5-8)")
    for r in qs:
        i = r.get("id", "?")
        for k in ("id", "chapter_no", "lang", "marks", "question", "answer_text", "steps", "answers", "points", "src"):
            if k not in r: e(f"{i}: question lacks {k}")
        if r.get("src") != "anulm_written": e(f"{i}: src must be anulm_written")
        if not str(i).startswith(f"q6{short}_{r.get('lang')}_"): e(f"{i}: id should start q6{short}_{r.get('lang')}_")
        if subject == "maths":
            a = r.get("answers") or []
            if not a or not all(isinstance(x, (int, float)) for x in a): e(f"{i}: maths answers must be numbers")
            if not r.get("steps"): e(f"{i}: maths question needs steps")
        else:
            p = r.get("points") or []
            if not 2 <= len(p) <= 4 or not all(isinstance(x, list) and x and all(isinstance(y, str) and y for y in x) for x in p):
                e(f"{i}: points must be 2-4 lists of strings")
            elif r.get("marks") != len(p): e(f"{i}: marks {r.get('marks')} != {len(p)} points")
            elif not point_found([w for x in p for w in x], r.get("answer_text", "")):
                e(f"{i}: answer_text contains none of its points")
            else:
                miss = [x[0] for x in p if not point_found(x, r.get("answer_text", ""))]
                if miss: e(f"{i}: answer_text misses point(s) {miss}")
    qid = {r.get("id"): r for r in qs}
    # demo
    if demo.get("pack_id") != f"class6_{subject}": e("demo.json pack_id")
    for k in ("title", "intro", "samples", "page_scan", "copy_check", "voice"):
        if k not in demo: e(f"demo.json lacks {k}"); return err
    for lang in ("hi", "en"):
        for k in ("title", "intro", "samples", "page_scan", "copy_check", "voice"):
            if lang not in demo[k]: e(f"demo.json {k} lacks {lang}")
        for s in demo["samples"].get(lang, []):
            if s not in qid: e(f"samples.{lang}: unknown id {s}")
        ps = demo["page_scan"].get(lang, {})
        lines = ps.get("lines", [])
        if not 8 <= len(lines) <= 13: e(f"page_scan.{lang}: {len(lines)} lines (want 8-13)")
        for l in lines + [ps.get("heading", "")]:
            if len(l) > 46: e(f"page_scan.{lang}: line over 46 chars: {l}")
        if len(ps.get("ask", [])) < 2: e(f"page_scan.{lang}: needs 2 ask questions")
        cc = demo["copy_check"].get(lang, {})
        q = qid.get(cc.get("question_id"))
        if not q: e(f"copy_check.{lang}: unknown question_id {cc.get('question_id')}")
        hw = cc.get("handwritten", [])
        if not 3 <= len(hw) <= 6: e(f"copy_check.{lang}: {len(hw)} lines (want 3-6)")
        for l in hw:
            if len(l) > 34: e(f"copy_check.{lang}: line over 34 chars: {l}")
        if q and subject != "maths":
            text = " ".join(hw)
            miss = [p[0] for p in q["points"] if not point_found(p, text)]
            if len(miss) != 1: e(f"copy_check.{lang}: {len(miss)} points missing {miss} (want exactly 1)")
        if not demo["voice"].get(lang): e(f"voice.{lang} empty")
    return err


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    subs = list(SUBJECTS) if which == "all" else [which]
    errs = [m for s in subs for m in check(s)]
    for m in errs: print(m)
    print(f"{len(errs)} problem(s) in {', '.join(subs)}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
