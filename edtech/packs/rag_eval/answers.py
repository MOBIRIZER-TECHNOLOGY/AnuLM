"""The whole book path before and after, from the app's own code (BookAnswersDump): answer bank, else the passage's sentences. No model.

    python -X utf8 edtech/packs/rag_eval/answers.py <app/build/rag_dump.jsonl>

right: the text has the fact the question asks for (MUST in make_questions.py). An uncovered question is handled well when the text is marked as
"the nearest thing in the book", or nothing is shown. Some uncovered questions are answered by the bank (it has more than the passages);
BANK_KNOWS lists those, read by hand on 20 Dec 2026, and they are left out of that count.
"""
import json
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
BANK_KNOWS = {"how do roots take up water", "बर्फ़ पानी पर क्यों तैरती है", "paudhe saans kaise lete hain", "why did the Harappan cities come to an end",
              "how many members are in the gram panchayat", "what is an adverb", "pratishat kaise nikalte hain"}
D = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8")]
Q = [json.loads(x) for x in open(H / "questions.jsonl", encoding="utf-8")]
assert [d["q"] for d in D] == [r["q"] for r in Q]


def old(d):
    b = d.get("oldBank")
    return (b["a"], True) if b else (d.get("old"), True)


def new(d, limit=None):
    b = d.get("newBank")
    use = b and (b["used"] if limit is None else b["by"] == "words" or b["score"] >= limit)
    return (b["a"], True) if use else (d.get("new"), d["sure"])


def table(name, f):
    out = []
    for part in ("dev", "test", "final", "all"):
        a = [(r, *f(d)) for r, d in zip(Q, D) if part in (r["part"], "all")]
        c = [(bool(t and re.search(r["must"], t.lower())), s, bool(t)) for r, t, s in a if r["gold"]]
        u = [(s, bool(t)) for r, t, s in a if not r["gold"] and r["q"] not in BANK_KNOWS]
        out.append(f"{part}: right {sum(x for x, _, _ in c)}/{len(c)} (plainly {sum(x and s for x, s, _ in c)}), wrong but plain {sum(t and s and not x for x, s, t in c)}, "
                   f"uncovered handled {sum(not (s and t) for s, t in u)}/{len(u)}")
    print(f"{name:22s}" + " | ".join(out))


table("before", old)
table("after, as in the app", new)
for limit in (0.70, 0.75, 0.80, 0.85):
    table(f"after, bank {limit:.2f}", lambda d, x=limit: new(d, x))
if len(sys.argv) > 2:
    for r, d in zip(Q, D):
        t, s = new(d)
        if (r["gold"] and not (t and re.search(r["must"], t.lower()))) or (not r["gold"] and s and t and r["q"] not in BANK_KNOWS):
            print(r["part"][0], "covered" if r["gold"] else "uncovered", "plain" if s else "nearest", "|", d["asked"], "|", (t or "")[:260].replace("\n", " "))
