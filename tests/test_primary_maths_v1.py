"""Class 1-5 maths templates: every equation in an answer is recomputed here, apart from the builder's own code."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tutor"))
import build_primary_maths_v1 as b  # noqa: E402

ROWS = b.build()
NUM = r"\d[\d,]*"
EQ = re.compile(rf"(?<![\d,])({NUM}(?:\s*[-+×÷]\s*{NUM})+)\s*=\s*({NUM})")


def num(s):
    return int(s.replace(",", "").strip())


def value(expr):
    parts = re.split(r"\s*([-+×÷])\s*", expr)
    v = num(parts[0])
    for op, x in zip(parts[1::2], parts[2::2]):
        x = num(x)
        v = v + x if op == "+" else v - x if op == "-" else v * x if op == "×" else v / x
    return v


def test_same_seed_same_rows():
    assert b.build() == ROWS and len({r["id"] for r in ROWS}) == len(ROWS)


def test_every_equation_is_right():
    n = 0
    for r in ROWS:
        for expr, ans in EQ.findall(r["answer"].replace("°", "")):
            n += 1
            assert value(expr) == num(ans.rstrip(",")), (r["question"], r["answer"])
    assert n > 300


def test_each_topic_has_both_languages():
    for tid in b.T:
        for lang in ("en", "hi"):
            assert sum(r["topic_id"] == tid and r["lang"] == lang for r in ROWS) >= 8, (tid, lang)


def test_facts_recomputed():
    for r in ROWS:
        q, a = r["question"], r["answer"]
        if m := re.match(r"Is (\d+) a prime number", q):
            n = int(m[1])
            assert a.endswith("yes") == all(n % k for k in range(2, n)), q
        elif m := re.match(r"Without dividing, tell whether (\d+) is divisible by (\d+)", q):
            assert a.endswith("yes") == (int(m[1]) % int(m[2]) == 0), q
        elif m := re.match(r"Is (\d+) odd or even", q):
            assert a.endswith("even") == (int(m[1]) % 2 == 0), q
        elif m := re.match(r"Is (\d+) a factor of (\d+)", q):
            assert ("yes" in a) == (int(m[2]) % int(m[1]) == 0), q
        elif m := re.match(r"Write all the factors of (\d+)", q):
            assert a.split("Answer: ")[1] == ", ".join(str(k) for k in range(1, int(m[1]) + 1) if int(m[1]) % k == 0)
        elif m := re.match(r"Arrange from (smallest|greatest) to \w+: (.+)", q):
            x = sorted(map(int, m[2].split(", ")), reverse=m[1] == "greatest")
            assert a.split("Answer: ")[1] == ", ".join(map(str, x)), q
