"""Checks the class 10 maths (Hindi) content pack before it is built.

    python -X utf8 edtech/packs/class10_maths_hi/check_pack.py

1. schema: every row has the fields the app reads; src is anulm_written; ids are unique.
2. chunks: text 250-600 characters, Devanagari, keys present, every chapter 6-10 chunks.
3. answers: every question's answers are recomputed from answer_checks.json (fractions / math, no model).
4. steps: every step line with "=" is read the way the app's copy checker reads it (CopyCheck.kt, ported below):
   a line it can read must hold at the right answer (stricter than the app: 0.1 % instead of 0.5 %), and the
   copy checker's final-answer reader must find one of the answers in the steps.
5. the app's own equation solver (CopyCheck.solve) must not disagree with the answers (warning only).
6. duplicates: exact and near-duplicate questions inside the pack (character 3-gram Jaccard), and against the
   app's practice set and the repo's eval sets that may be read (8-word runs, near duplicates). The private
   tutor eval is never opened: the licence check compares hashes only.
7. licence: `python -m anulm licences check` on both files (manifest + private-eval hashes).
Exit code 1 on any failure.
"""
from __future__ import annotations

import glob
import json
import math
import re
import subprocess
import sys
import unicodedata
from fractions import Fraction
from itertools import product
from math import gcd, lcm, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY = sys.executable
CHAPTERS = range(1, 15)
fails: list[str] = []
warns: list[str] = []


def fail(m): fails.append(m)
def warn(m): warns.append(m)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- helpers for answer_checks.json
F22_7 = Fraction(22, 7)


def roots(a, b, c):
    """Real roots of ax²+bx+c (exact when the discriminant is a perfect square), repeated root twice."""
    d = b * b - 4 * a * c
    if d < 0:
        return []
    r = math.isqrt(d) if isinstance(d, int) else None
    if r is not None and r * r == d:
        return sorted([Fraction(-b + r, 2 * a), Fraction(-b - r, 2 * a)])
    return sorted([(-b + math.sqrt(d)) / (2 * a), (-b - math.sqrt(d)) / (2 * a)])


def solve2(a1, b1, c1, a2, b2, c2):
    """a1x + b1y = c1, a2x + b2y = c2 -> [x, y] (Cramer's rule, exact)."""
    det = Fraction(a1 * b2 - a2 * b1)
    return [(c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det]


def ap_term(a, d, n): return a + (n - 1) * d
def ap_sum(a, d, n): return Fraction(n, 2) * (2 * a + (n - 1) * d)


def dist(x1, y1, x2, y2):
    s = (x2 - x1) ** 2 + (y2 - y1) ** 2
    r = math.isqrt(s)
    return r if r * r == s else math.sqrt(s)


def section(x1, y1, x2, y2, m1, m2):
    return [Fraction(m1 * x2 + m2 * x1, m1 + m2), Fraction(m1 * y2 + m2 * y1, m1 + m2)]


def sind(a): return math.sin(math.radians(a))
def cosd(a): return math.cos(math.radians(a))
def tand(a): return math.tan(math.radians(a))
def isprime(n): return n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))


def grouped_mean(lows, h, f):
    return Fraction(sum(fi * (2 * l + h) for l, fi in zip(lows, f)), 2 * sum(f))


def grouped_mode(lows, h, f):
    i = f.index(max(f))
    f0 = f[i - 1] if i > 0 else 0
    f2 = f[i + 1] if i + 1 < len(f) else 0
    return lows[i] + Fraction(f[i] - f0, 2 * f[i] - f0 - f2) * h


def grouped_median(lows, h, f):
    n, cf = sum(f), 0
    for l, fi in zip(lows, f):
        if cf + fi > Fraction(n, 2):
            return l + (Fraction(n, 2) - cf) / fi * h
        cf += fi


ENV = {k: v for k, v in globals().items() if k in (
    "F22_7", "roots", "solve2", "ap_term", "ap_sum", "dist", "section", "sind", "cosd", "tand", "isprime",
    "grouped_mean", "grouped_mode", "grouped_median")}
ENV.update(Fraction=Fraction, gcd=gcd, lcm=lcm, sqrt=sqrt, product=product, abs=abs, all=all, sum=sum,
           range=range, int=int, max=max, round=round, list=list, len=len)


def close(a, b, rel=1e-3, ab=0.01):
    a, b = float(a), float(b)
    return abs(a - b) <= ab + rel * max(abs(a), abs(b))


# ---------------------------------------------------------------- port of CopyCheck.kt (the app's copy checker)
SUPERS = {"²": "^2", "³": "^3"}


def cc_normal(s0: str) -> str:
    s = "".join(chr(ord("0") + ord(c) - ord("०")) if "०" <= c <= "९" else c for c in s0)
    for k, v in SUPERS.items():
        s = s.replace(k, v)
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-").replace(":", "/")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=\d)[xX](?=\d)", "*", s)
    s = re.sub(r"(?<=[\d)])(?=[a-zA-Z(])", "*", s)
    s = re.sub(r"(?<=[a-zA-Z)])(?=\()", "*", s)
    return s


class _Parser:  # Calc.Parser in Assistant.kt
    def __init__(self, s): self.s, self.i = s, 0

    def parse(self):
        v = self.sum(); self.ws()
        if self.i != len(self.s): raise ValueError
        return v

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] == " ": self.i += 1

    def sum(self):
        v = self.prod()
        while True:
            self.ws()
            if self.i < len(self.s) and self.s[self.i] in "+-":
                op = self.s[self.i]; self.i += 1; r = self.prod(); v = v + r if op == "+" else v - r
            else:
                return v

    def prod(self):
        v = self.pow()
        while True:
            self.ws()
            if self.i < len(self.s) and self.s[self.i] in "*/":
                op = self.s[self.i]; self.i += 1; r = self.pow()
                if op == "*": v = v * r
                else: v = v / r if r != 0 else (math.inf if v != 0 else math.nan)
            else:
                return v

    def pow(self):
        b = self.atom(); self.ws()
        if self.i < len(self.s) and self.s[self.i] == "^":
            self.i += 1; return math.pow(b, self.pow())
        return b

    def atom(self):
        self.ws()
        if self.i < len(self.s) and self.s[self.i] == "(":
            self.i += 1; v = self.sum(); self.ws()
            if self.i >= len(self.s) or self.s[self.i] != ")": raise ValueError
            self.i += 1; return v
        if self.i < len(self.s) and self.s[self.i] == "-":
            self.i += 1; return -self.atom()
        st = self.i
        while self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] == "."): self.i += 1
        return float(self.s[st:self.i])


VAR = re.compile(r"[a-zA-Z]")


def cc_value(expr, x=None):
    e = cc_normal(expr)
    if not e:
        return None
    vs = {m.lower() for m in VAR.findall(e)}
    if vs:
        if x is None or len(vs) > 1:
            return None
        e = VAR.sub(f"({float(x)!r})", e)
    if not re.fullmatch(r"[\d.+\-*/^()]+", e):
        return None
    try:
        v = _Parser(e).parse()
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    return None if (math.isnan(v) or math.isinf(v)) else v


ANSWER = re.compile(r"(?:उत्तर|उ\.|ans(?:wer)?|अतः)\s*[:.\-]?\s*", re.I)
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def cc_same(a, b): return abs(a - b) <= 1e-6 + 0.01 * max(abs(a), abs(b)) * 0.5


def cc_check_line(line0, xs, strict=False):
    """RIGHT / WRONG / UNCHECKED as the app marks the line; strict=True uses a 0.1 % tolerance."""
    line = ANSWER.sub("", line0)
    sides = [s.strip() for s in line.split("=")]
    sides = [s for s in sides if s and (any(c.isdigit() for c in s) or VAR.search(s))]
    if len(sides) < 2:
        return "UNCHECKED"
    same = (lambda a, b: close(a, b, 1e-3, 1e-6)) if strict else cc_same
    for x in (xs or [None]):
        v = [cc_value(s, x) for s in sides]
        if any(t is None for t in v):
            continue
        if all(same(a, b) for a, b in zip(v, v[1:])):
            return "RIGHT"
        if not any(t is None for t in v):
            pass
    vals_ok = any(all(cc_value(s, x) is not None for s in sides) for x in (xs or [None]))
    return "WRONG" if vals_ok else "UNCHECKED"


def cc_final(lines):
    norm = ["".join(chr(ord("0") + ord(c) - ord("०")) if "०" <= c <= "९" else c for c in l).replace("−", "-") for l in lines]
    src = None
    for l in reversed(norm):
        m = ANSWER.search(l)
        if m:
            src = l[m.end():]; break
    if src is None:
        src = next((l for l in reversed(norm) if NUM.search(l)), None)
    if src is None:
        return None
    part = src.rsplit("=", 1)[-1] if "=" in src else src
    ns = NUM.findall(part)
    if not ns:
        return None
    n = ns[-1]
    if "/" in n:
        a, b = n.split("/"); return float(a) / float(b) if float(b) else None
    return float(n)


EQ = re.compile(r"[0-9a-zA-Z²³().+\-−×÷*/^\s]+=[0-9a-zA-Z²³().+\-−×÷*/^\s]+")


def cc_solve(question):
    """CopyCheck.solve: roots of the question's one-unknown equation, as the app would work them out."""
    eq = None
    for m in EQ.finditer(question):
        t = re.sub(r"\b[a-zA-Z]{2,}\b", " ", m.group()).strip()
        if len({c.lower() for c in VAR.findall(cc_normal(t))}) == 1:
            eq = t; break
    if eq is None:
        return []
    l, r = eq.split("=")[0], eq.split("=")[1]

    def f(x):
        a, b = cc_value(l, x), cc_value(r, x)
        return None if a is None or b is None else a - b
    if f(0.5) is None:
        return []
    out, x0, f0 = [], -1000.0, f(-1000.0)
    while x0 < 1000:
        x1 = x0 + 0.25; f1 = f(x1)
        if f1 is None:
            return []
        if f0 == 0:
            out.append(x0)
        elif f0 * f1 < 0:
            a, b, fa = x0, x1, f0
            for _ in range(60):
                m = (a + b) / 2; fm = f(m)
                if fa * fm <= 0: b = m
                else: a, fa = m, fm
            out.append((a + b) / 2)
        x0, f0 = x1, f1
    return sorted({round(v * 1e6) / 1e6 for v in out})


# ---------------------------------------------------------------- near duplicates
def norm_text(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum() or c == " ")


def grams(s, n=3):
    t = norm_text(s).replace(" ", "")
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jacc(a, b): return len(a & b) / max(1, len(a | b))


def runs8(s):
    w = norm_text(s).split()
    return {" ".join(w[i:i + 8]) for i in range(len(w) - 7)}


def external_questions():
    """Question texts the pack must not repeat: the app's practice set and the readable eval/test sets."""
    out = []
    pr = ROOT / "mobile/android/app/src/main/assets/practice_v1.json"
    if pr.exists():
        out += [("practice_v1", it["question"]) for it in json.loads(pr.read_text(encoding="utf-8"))["items"]]
    pats = ["data/omni/multistep_test.jsonl", "data/omni/multistep_reworded_test.jsonl",
            "data/omni/multistep_reworded_fresh_s41.jsonl", "data/omni/multiquery_eval_*.jsonl", "data/omni/*_test.jsonl",
            "experiments/reasoning/reasoning_set.jsonl", "mobile/eval/*.jsonl"]
    seen = set()
    for p in pats:
        for f in glob.glob(str(ROOT / p)):
            if f in seen or "eval_private" in f:
                continue
            seen.add(f)
            try:
                for l in open(f, encoding="utf-8"):
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    t = r.get("question") or r.get("q") or r.get("text") or r.get("prompt") or r.get("input") or ""
                    if isinstance(t, str) and t:
                        out.append((Path(f).name, t))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                warn(f"could not read {f}")
    return out


# ---------------------------------------------------------------- main
def main():
    chunks = load(HERE / "chunks.jsonl")
    qs = load(HERE / "questions.jsonl")
    checks = json.loads((HERE / "answer_checks.json").read_text(encoding="utf-8"))["checks"]

    # 1-2 schema and chunks
    ck = ["id", "chapter_no", "chapter", "topic", "lang", "text", "keys", "src"]
    ids = set()
    per_ch = {c: 0 for c in CHAPTERS}
    for r in chunks:
        if list(r) != ck: fail(f"{r.get('id')}: chunk fields {list(r)}")
        if r["id"] in ids: fail(f"{r['id']}: duplicate id")
        ids.add(r["id"])
        if r["src"] != "anulm_written": fail(f"{r['id']}: src {r['src']}")
        n = len(r["text"])
        if not 250 <= n <= 600: fail(f"{r['id']}: text length {n} (250-600)")
        letters = [c for c in r["text"] if c.isalpha()]
        if sum("ऀ" <= c <= "ॿ" for c in letters) < 0.45 * len(letters):
            fail(f"{r['id']}: under 45 % of the letters are Devanagari")
        k = r["keys"].split()
        if len(k) < 6 or not any(re.search(r"[a-zA-Z]", w) for w in k) or not any(re.search("[ऀ-ॿ]", w) for w in k):
            fail(f"{r['id']}: keys need Hindi and English words")
        per_ch[r["chapter_no"]] = per_ch.get(r["chapter_no"], 0) + 1
    for c, n in per_ch.items():
        if not 6 <= n <= 10: fail(f"chapter {c}: {n} chunks (want 6-10)")

    qk = ["id", "chapter_no", "lang", "marks", "question", "steps", "answers", "answer_text", "src"]
    q_ch = {c: 0 for c in CHAPTERS}
    n_lines = {"RIGHT": 0, "WRONG": 0, "UNCHECKED": 0}
    for r in qs:
        rid = r["id"]
        if list(r) != qk: fail(f"{rid}: question fields {list(r)}")
        if rid in ids: fail(f"{rid}: duplicate id")
        ids.add(rid)
        if r["src"] != "anulm_written": fail(f"{rid}: src")
        if r["marks"] not in (1, 2, 3, 5): fail(f"{rid}: marks {r['marks']}")
        if r["lang"] not in ("hi", "en"): fail(f"{rid}: lang")
        q_ch[r["chapter_no"]] += 1
        ans = r["answers"]
        # 3 answers
        expr = checks.get(rid, "MISSING")
        if expr == "MISSING":
            fail(f"{rid}: no entry in answer_checks.json")
        elif expr is None:
            if ans: fail(f"{rid}: numeric answers but no check")
        else:
            try:
                got = eval(expr, {"__builtins__": {}, **ENV})
            except Exception as e:  # noqa: BLE001
                fail(f"{rid}: check raised {e!r}"); got = None
            if ans:
                g = got if isinstance(got, list) else [got]
                if got is None or len(g) != len(ans) or not all(
                        close(a, b) for a, b in zip(sorted(map(float, g)), sorted(map(float, ans)))):
                    fail(f"{rid}: answers {ans} but the check gives {got}")
            elif not got:
                fail(f"{rid}: fact check is false ({expr})")
        # 4 steps, read like the copy checker
        for i, line in enumerate(r["steps"]):
            if "=" not in line:
                continue
            app = cc_check_line(line, [float(a) for a in ans])
            strict = cc_check_line(line, [float(a) for a in ans], strict=True)
            n_lines[app] += 1
            if app == "WRONG" or strict == "WRONG":
                fail(f"{rid}: step {i + 1} reads as false ({'app' if app == 'WRONG' else 'strict'}): {line}")
        if ans:
            fin = cc_final(r["steps"])
            if fin is None or not any(cc_same(fin, float(a)) for a in ans):
                fail(f"{rid}: the copy checker would read the final answer as {fin}, answers {ans}")
        # 5 the app's own solver
        sol = cc_solve(r["question"])
        if sol and ans and not all(any(close(s, a) for a in ans) for s in sol):
            warn(f"{rid}: CopyCheck.solve reads the question as having roots {sol[:6]}{" ..." if len(sol) > 6 else ""}, answers {ans}")
    for c, n in q_ch.items():
        if n < 8: fail(f"chapter {c}: only {n} questions")
    en = sum(r["lang"] == "en" for r in qs)

    # 6 duplicates
    g = [grams(r["question"]) for r in qs]
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            s = jacc(g[i], g[j])
            if s >= 0.8: fail(f"near-duplicate questions {qs[i]['id']} / {qs[j]['id']} ({s:.2f})")
            elif s >= 0.6: warn(f"similar questions {qs[i]['id']} / {qs[j]['id']} ({s:.2f})")
    cg = [grams(r["text"]) for r in chunks]
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            if jacc(cg[i], cg[j]) >= 0.6: fail(f"near-duplicate chunks {chunks[i]['id']} / {chunks[j]['id']}")
    ext = external_questions()
    ext_g = [(name, t, grams(t), runs8(t)) for name, t in ext]
    for r, gi in zip(qs, g):
        ri = runs8(r["question"])
        for name, t, gt, rt in ext_g:
            if jacc(gi, gt) >= 0.6 or (ri & rt):
                fail(f"{r['id']} is close to a question in {name}: {t[:80]}")

    # 7 licence check (manifest + private-eval hashes)
    lic = []
    for f in ("chunks.jsonl", "questions.jsonl"):
        p = subprocess.run([PY, "-X", "utf8", "-m", "anulm", "licences", "check", str(HERE / f)], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8")
        lic.append(f"{f}: {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr.strip()[-200:]}")
        if p.returncode != 0: fail(f"licence check failed on {f}: {p.stdout[-500:]}{p.stderr[-500:]}")

    print(f"chunks: {len(chunks)}  per chapter: {per_ch}")
    print(f"questions: {len(qs)}  per chapter: {q_ch}  english: {en} ({100 * en / len(qs):.0f}%)  "
          f"marks: { {m: sum(r['marks'] == m for r in qs) for m in (1, 2, 3, 5)} }")
    print(f"answers checked: {sum(1 for r in qs if checks.get(r['id']) is not None)} questions "
          f"({sum(1 for r in qs if r['answers'])} numeric, the rest fact checks); proofs without a check: "
          f"{sum(1 for r in qs if checks.get(r['id']) is None)}")
    print(f"step lines with '=': app marks right {n_lines['RIGHT']}, wrong {n_lines['WRONG']}, "
          f"not readable as maths {n_lines['UNCHECKED']}")
    print(f"compared against {len(ext)} questions from the practice set and readable eval sets")
    for l in lic: print("licence:", l)
    for w in warns: print("WARN", w)
    for f in fails: print("FAIL", f)
    print("OK" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
