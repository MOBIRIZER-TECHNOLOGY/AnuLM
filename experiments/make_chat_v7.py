"""Build data/chat_train_v7.jsonl: chat_train_v6 cleaned by the data audit's rules, plus study rows.

    python -X utf8 experiments/make_chat_v7.py [--pack edtech/packs/class10_maths_hi] [--sample 40]

The audit (docs/DATA_AUDIT_2026-12-16.md) found about 15% of a v6 sample wrong, outdated or junk.
Dropped here, each rule counted:
  time      answers tied to a date that has passed: "as of 2023", "currently", "this year", "latest",
            "वर्तमान में", or a year 2019 or later, unless the question gives the passage
  us_911    answers that tell the user to call 911 / 999 (India: 112, 108)
  lang      not dropped: a row whose label does not match its script is relabelled (an "en" row that is
            mostly Devanagari becomes "hi"); a "hi" row with no Devanagari that is not a translation
            task is dropped
  (an "answer only repeats the question" rule was tried and dropped: it removed right multiple-choice
  and fill-in-the-blank answers, whose words are in the question by nature)
  myth      answers that state a known science misconception (seasons from distance to the Sun, heavier
            things fall faster, blood is blue, ...); a short list, checked by hand on the flagged rows
Added (own or corrected sources, src kept):
  knowledge the corrected knowledge cards (mobile/knowledge/pack_en.jsonl, pack_hi.jsonl): one Q/A per
            card from its title, twice (en and hi as written)
  pack      the Class 10 maths pack (edtech/packs/...): each chunk as an "explain" answer, each question
            with its step-wise solution
Eval sets are never read here except chat_heldout, whose questions are kept out as in v6.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = re.compile(r"[ऀ-ॿ]")
# Words that tie a fact to the day it was written (a dated fact such as "died 4 August 2025" is fine).
TIME = re.compile(r"\bas of (?:19|20)\d\d\b|\bcurrently\b|\bthis year\b|\bat the time of writing\b|"
                  r"\bas of (?:now|today)\b|वर्तमान में|इस वर्ष", re.I)
US911 = re.compile(r"\b(?:call|dial|ring|calling|dialing|dialling)\s+(?:911|999)\b", re.I)
TRANSLATE = re.compile(r"अनुवाद|translat|इंग्लिश|अंग्रेज़ी|अंग्रेजी|english", re.I)
MYTHS = [
    re.compile(p, re.I) for p in (
        r"seasons? (?:are|is) (?:caused|due) .{0,40}(?:distance|closer|farther)",
        r"(?:closer|nearer) to the sun .{0,40}(?:summer|warmer)",
        r"heavier (?:objects|things|bodies) fall faster",
        r"(?:deoxygenated )?blood is blue",
        r"we (?:only )?use (?:only )?10 ?% of (?:our|the) brain",
        r"great wall .{0,30}visible from (?:space|the moon)",
        r"lightning never strikes the same place",
        r"goldfish .{0,20}memory of (?:three|3) seconds",
    )
]


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[\wऀ-ॿ]+", s.lower()) if len(w) > 2}


def drop_reason(q: str, a: str, lang: str) -> str | None:
    given = len(q) > 400                       # a question that carries its own passage may say "currently"
    if not given and TIME.search(a):
        return "time"
    if US911.search(a):
        return "us_911"
    dev = len(DEV.findall(a)) / max(1, len(a))
    if lang == "hi" and dev < 0.05 and not TRANSLATE.search(q):
        return "lang"
    if any(m.search(a) for m in MYTHS):
        return "myth"
    return None


def knowledge_rows() -> list[dict]:
    out = []
    for name in ("pack_en.jsonl", "pack_hi.jsonl"):
        p = ROOT / "mobile" / "knowledge" / name
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            lang = r.get("lang", "hi" if name.endswith("hi.jsonl") else "en")
            q = (f"{r['title']} के बारे में बताइए।" if lang == "hi" else f"Tell me about {r['title']}.")
            out.append({"question": q, "answer": r["text"], "lang": lang, "src": "anulm_knowledge"})
    return out


def pack_rows(pack: Path) -> list[dict]:
    out = []
    if not pack.exists():
        return out
    for line in open(pack / "chunks.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            q = f"{r['chapter']}: {r['topic']} समझाइए।" if r.get("lang", "hi") == "hi" else f"Explain {r['topic']} ({r['chapter']})."
            out.append({"question": q, "answer": r["text"], "lang": r.get("lang", "hi"), "src": r.get("src", "anulm_written")})
    for line in open(pack / "questions.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            ans = "\n".join(r.get("steps") or []) + (("\n" + r["answer_text"]) if r.get("answer_text") else "")
            if ans.strip():
                out.append({"question": r["question"], "answer": ans.strip(), "lang": r.get("lang", "hi"), "src": r.get("src", "anulm_written")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(ROOT / "data" / "chat_train_v6.jsonl"))
    ap.add_argument("--heldout", default=str(ROOT / "data" / "chat_heldout.jsonl"))
    ap.add_argument("--pack", default=str(ROOT / "edtech" / "packs" / "class10_maths_hi"))
    ap.add_argument("--out", default=str(ROOT / "data" / "chat_train_v7.jsonl"))
    ap.add_argument("--sample", type=int, default=0, help="print this many dropped rows per rule, to review")
    a = ap.parse_args()

    held = {norm(json.loads(l)["question"]) for l in open(a.heldout, encoding="utf-8") if l.strip()}
    keep, drops, dropped = [], Counter(), {}
    for line in open(a.base, encoding="utf-8"):
        r = json.loads(line)
        why = drop_reason(r["question"], r["answer"], r.get("lang", "en"))
        if why:
            drops[why] += 1
            dropped.setdefault(why, []).append(r)
            continue
        lang = r.get("lang", "en")
        if lang == "en" and len(DEV.findall(r["answer"])) / max(1, len(r["answer"])) > 0.5:
            lang = "hi"; drops["relabelled en->hi (kept)"] += 1
        keep.append({"question": r["question"], "answer": r["answer"], "lang": lang})
    added = Counter()
    seen = {(norm(r["question"]), norm(r["answer"])) for r in keep}
    for r in knowledge_rows() + pack_rows(Path(a.pack)):
        if norm(r["question"]) in held or (norm(r["question"]), norm(r["answer"])) in seen:
            continue
        seen.add((norm(r["question"]), norm(r["answer"])))
        keep.append({"question": r["question"], "answer": r["answer"], "lang": r["lang"]})
        added[r["src"]] += 1
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    gone = sum(v for k, v in drops.items() if "kept" not in k)
    total = gone + len(keep) - sum(added.values())
    print(f"v6 rows {total}; {dict(drops)}; dropped {gone} ({gone / max(1, total):.1%}); added {dict(added)}")
    print(f"{len(keep)} rows -> {a.out}")
    if a.sample:
        rnd = random.Random(0)
        for why, rows in dropped.items():
            if "kept" in why:
                continue
            print(f"\n== {why} ==")
            for r in rnd.sample(rows, min(a.sample, len(rows))):
                print("Q:", r["question"][:120].replace("\n", " "), "\nA:", r["answer"][:200].replace("\n", " "), "\n")


if __name__ == "__main__":
    main()
