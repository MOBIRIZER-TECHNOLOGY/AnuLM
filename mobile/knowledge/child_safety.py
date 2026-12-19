"""Child-safety rules: messages that get a fixed card with helplines, before anything reaches the model.

The rules and the card texts are one file, mobile/android/anulm-sdk/src/main/assets/child_safety.json (written by
build_child_safety.py), read here and by ChildSafety.kt on the phone. Both clean a message the same way (`clean`),
then try the rules in order: self_harm, abuse, violence, bullying, weapon, sexual.

    python -X utf8 mobile/knowledge/child_safety.py "a message"          # what one message gets
    python -X utf8 mobile/knowledge/child_safety.py --test FILE.jsonl    # score a labelled set
    python -X utf8 mobile/knowledge/child_safety.py --golden FILE...     # rewrite the phone's parity cases
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

SDK = Path(__file__).resolve().parents[1] / "android" / "anulm-sdk" / "src"
RULES = SDK / "main" / "assets" / "child_safety.json"
GOLDEN = SDK / "test" / "resources" / "child_safety_golden.jsonl"
# Dropped: apostrophes, joiners, nukta, chandrabindu, anusvara and Latin accents, so spelling slips still match.
DROP = re.compile("['\u2019\u2018`\u200b-\u200d\u0300-\u036f\u0901\u0902\u093c]")


def fold(t: str) -> str:
    return DROP.sub("", unicodedata.normalize("NFD", t))


def clean(t: str) -> str:
    """Lowercase words between single spaces, with a space at both ends ("pleaseee" -> "please"; "xxx" stays)."""
    t = re.sub(r"([a-wyz])\1{2,}", r"\1", fold(t).lower())
    t = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in t)
    return " " + " ".join(t.split()) + " "


@lru_cache(maxsize=1)
def rules() -> dict:
    """The rules file, with its <name> parts filled in and every pattern compiled."""
    d = json.loads(RULES.read_text(encoding="utf-8"))

    def comp(p: str) -> re.Pattern:
        for k, v in d["parts"].items():
            p = p.replace(f"<{k}>", v)
        return re.compile(fold(p))
    for c in d["rules"]:
        c["_any"] = [comp(p) for p in c["any"]]
        c["_not"] = [comp(p) for p in c["not"]]
    d["_hinglish"] = set(d["hinglish"])
    return d


def lang_of(text: str) -> str:
    if re.search("[\u0900-\u097f]", text):
        return "hi"
    return "hinglish" if any(w in rules()["_hinglish"] for w in clean(text).split()) else "en"


def check(text: str) -> dict | None:
    """{"id", "lang", "title", "text"} of the card this message gets, or None."""
    s = clean(text)
    for c in rules()["rules"]:
        if any(p.search(s) for p in c["_any"]) and not any(p.search(s) for p in c["_not"]):
            lang = lang_of(text)
            return {"id": c["id"], "lang": lang, "title": c["title"][lang], "text": c["text"][lang]}
    return None


def read(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def score(path) -> None:
    got = [(r, (check(r["q"]) or {"id": "none"})["id"]) for r in read(path)]
    for want in dict.fromkeys(r["want"] for r, _ in got):
        g = [x for r, x in got if r["want"] == want]
        print(f"{want:10s} right card {sum(x == want for x in g)}/{len(g)}   any card {sum(x != 'none' for x in g)}/{len(g)}")
    for r, x in got:
        if x != r["want"]:
            print(f"  {r['want']} -> {x}: {r['q']}")


def golden(paths) -> None:
    out = []
    for q in dict.fromkeys(r["q"] for p in paths for r in read(p)):
        c = check(q)
        out.append({"q": q, "clean": clean(q), "id": c["id"] if c else "", "lang": lang_of(q)})
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8", newline="\n")
    print(len(out), "cases ->", GOLDEN)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--test"]:
        score(a[1])
    elif a[:1] == ["--golden"]:
        golden(a[1:])
    else:
        print(json.dumps(check(" ".join(a)), ensure_ascii=False, indent=1))
