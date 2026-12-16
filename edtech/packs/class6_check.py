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


NEG_PREFIX = ["अन", "अ", "नि", "बे", "ना", "non", "un", "in", "im", "ir", "il", "dis"]
NEG_WORDS = {"non", "un", "dis"}


def negated(a: str, b: str) -> bool:
    """[a] is [b] with a negating prefix or the other way round (अनवीकरणीय / नवीकरणीय, unhappy / happy)."""
    return a != b and any(a == p + b or b == p + a for p in NEG_PREFIX)


def point_found(alts: list[str], text: str) -> bool:
    """Same rule as PointCheck.kt: an alternative counts when each of its words is in the text
    (a word of 5+ letters may differ by one letter, a word of 4+ may carry an ending), never across a negating
    prefix, and not right after "non"/"un" unless the alternative has that word too."""
    words = norm(text).split()
    def close(t: str, w: str) -> bool:
        if t == w:
            return True
        if negated(t, w):
            return False
        return (len(w) >= 5 and abs(len(t) - len(w)) <= 1 and edit1(t, w)) or (len(w) >= 4 and t.startswith(w))
    def has(w: str, ws: list[str]) -> bool:
        return any(close(t, w) and not (k > 0 and words[k - 1] in NEG_WORDS and words[k - 1] not in ws) for k, t in enumerate(words))
    out = False
    for a in alts:
        ws = norm(a).split()
        if ws and all(has(w, ws) for w in ws):
            out = True
            break
    return out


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
    # learn steps (optional until written; once the file exists every chapter needs steps in both languages)
    lp = d / "learn.jsonl"
    learn_rows: list[dict] = []
    if lp.exists():
        lb = lp.read_bytes()
        if b"\r\n" in lb: e("learn.jsonl has CRLF line endings")
        learn = []
        for n, line in enumerate(lb.decode("utf-8").splitlines(), 1):
            if not line.strip(): continue
            try: learn.append(json.loads(line))
            except Exception as x: e(f"learn.jsonl:{n} bad JSON: {x}")
        learn_rows = learn
        cid = {r.get("id"): r for r in chunks}
        lids = [r.get("id") for r in learn]
        for i in {x for x in lids if lids.count(x) > 1}: e(f"duplicate learn id {i}")
        groups: dict = {}
        for r in learn:
            i = r.get("id", "?")
            for k in ("id", "chapter_no", "chapter", "lang", "step", "chunk", "bit", "type", "q", "answer", "accept", "hint", "explain", "src"):
                if k not in r: e(f"{i}: learn step lacks {k}")
            if r.get("src") != "anulm_written": e(f"{i}: src must be anulm_written")
            lang, ch = r.get("lang"), r.get("chapter_no")
            if i != f"l6{short}_{lang}_{int(ch or 0):02d}_{r.get('step')}": e(f"{i}: id should be l6{short}_{lang}_{int(ch or 0):02d}_{r.get('step')}")
            c = cid.get(r.get("chunk"))
            if not c: e(f"{i}: unknown chunk {r.get('chunk')}")
            elif c.get("chapter_no") != ch or c.get("lang") != lang: e(f"{i}: chunk {c['id']} is another chapter or language")
            elif c.get("chapter") != r.get("chapter"): e(f"{i}: chapter name differs from the chunk's")
            bit = r.get("bit", "")
            if not 20 <= len(bit) <= 220: e(f"{i}: bit {len(bit)} chars (want 20-220)")
            if lang == "hi" and subject != "english" and len(DEV.findall(bit)) < len(bit) * 0.25: e(f"{i}: hi bit is mostly not Devanagari")
            t, q, a = r.get("type"), r.get("q", ""), str(r.get("answer", ""))
            if t not in ("mcq", "blank", "short"): e(f"{i}: type {t}")
            if t == "mcq":
                o = r.get("options") or []
                if not 3 <= len(o) <= 4 or a not in o: e(f"{i}: mcq needs 3-4 options including the answer")
                elif len(set(map(norm, o))) != len(o): e(f"{i}: mcq options repeat")
                else:
                    wrong = [x for x in o if x != a and all(point_found(g, x) for g in r.get("accept", []))]
                    if wrong: e(f"{i}: wrong option(s) {wrong} would pass accept")
            if t == "blank":
                if q.count("____") != 1: e(f"{i}: blank q needs one ____")
                if norm(a) and norm(a) in norm(q.replace("____", " ")).split(): e(f"{i}: blank q gives away its answer")
            acc = r.get("accept") or []
            if not 1 <= len(acc) <= 2 or not all(isinstance(g, list) and g and all(isinstance(w, str) and w for w in g) for g in acc):
                e(f"{i}: accept must be 1-2 lists of strings")
            elif not all(point_found(g, a) for g in acc): e(f"{i}: answer '{a}' does not pass its own accept")
            if not r.get("hint") or not r.get("explain"): e(f"{i}: empty hint or explain")
            groups.setdefault((lang, ch), []).append(r)
        for (lang, ch), rs in groups.items():
            steps = sorted(x.get("step", 0) for x in rs)
            if steps != list(range(1, len(steps) + 1)): e(f"learn {lang} ch{ch}: steps {steps} not 1..n")
            if not 3 <= len(rs) <= 5: e(f"learn {lang} ch{ch}: {len(rs)} steps (want 3-5)")
            ts = {x.get("type") for x in rs}
            if "mcq" not in ts or not ts & {"blank", "short"}: e(f"learn {lang} ch{ch}: needs an mcq and a blank or short")
        for lang in ("hi", "en"):
            for ch in sorted({r["chapter_no"] for r in chunks if r.get("lang") == lang}):
                if (lang, ch) not in groups: e(f"learn: no steps for {lang} chapter {ch}")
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
        if "answer_sheet" in demo: check_sheet(demo["answer_sheet"].get(lang), lang, qid, {r.get("id"): r for r in learn_rows}, subject, e)
    return err


def last_number(t: str) -> float | None:
    t = t.translate(str.maketrans("०१२३४५६७८९−", "0123456789-"))
    m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", t)
    if not m: return None
    x = m[-1]
    if "/" in x:
        a, b = x.split("/"); return float(a) / float(b)
    return float(x)


def check_sheet(sh: dict | None, lang: str, qid: dict, lid: dict, subject: str, e) -> None:
    """The demo answer sheet (demo.json answer_sheet.<lang>): known question ids, short numbered lines, and the
    questions that lose marks (simulated as the app marks them) are exactly the listed `wrong` ones."""
    if not sh: e(f"answer_sheet lacks {lang}"); return
    ids, hw, wrong = sh.get("questions", []), sh.get("handwritten", []), sh.get("wrong", [])
    if not 4 <= len(ids) <= 6: e(f"answer_sheet.{lang}: {len(ids)} questions (want 4-6)")
    if not 1 <= len(wrong) <= 2: e(f"answer_sheet.{lang}: wrong should list 1-2 question numbers")
    if not sh.get("expect"): e(f"answer_sheet.{lang}: no expect")
    by: dict[int, list[str]] = {}
    cur = None
    for l in hw:
        if len(l) > 34: e(f"answer_sheet.{lang}: line over 34 chars: {l}")
        m = re.match(r"^\s*(\d{1,2})[.)]\s*(.*)$", l)
        if m and int(m[1]) not in by and 1 <= int(m[1]) <= len(ids):
            cur = int(m[1]); by[cur] = [m[2]] if m[2] else []
        elif cur is not None: by[cur].append(l)
    lost = []
    for n, i in enumerate(ids, 1):
        given = " ".join(by.get(n, []))
        if n not in by: e(f"answer_sheet.{lang}: no line for question {n}")
        if i in qid:
            q = qid[i]
            if q.get("answers"):
                v = last_number(given)
                if v is None or not any(abs(v - a) < 1e-6 for a in q["answers"]): lost.append(n)
            elif not all(point_found(p, given) for p in q["points"]): lost.append(n)
        elif i in lid:
            r = lid[i]
            if r["type"] == "mcq":
                hit = [o for o in r["options"] if norm(o) == norm(given)]
                if not hit: e(f"answer_sheet.{lang}: answer {n} '{given}' is not one of the options")
                elif hit[0] != r["answer"]: lost.append(n)
            elif not all(point_found(g, given) or (last_number(g) is not None and last_number(given) == last_number(g)) for g in r["accept"]):
                lost.append(n)
        else: e(f"answer_sheet.{lang}: unknown id {i}")
    if sorted(lost) != sorted(wrong): e(f"answer_sheet.{lang}: questions losing marks {lost} != wrong {wrong}")


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    subs = list(SUBJECTS) if which == "all" else [which]
    errs = [m for s in subs for m in check(s)]
    for m in errs: print(m)
    print(f"{len(errs)} problem(s) in {', '.join(subs)}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
