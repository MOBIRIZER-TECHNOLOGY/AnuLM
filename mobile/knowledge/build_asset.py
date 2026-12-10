"""Write the app's knowledge asset: passages, the retrieval settings from knowledge.py, and a
golden set (each question's plan and reader passages, plus grounded() cases) that the app's
self-test replays so Knowledge.kt cannot drift from knowledge.py.

    python mobile/knowledge/build_asset.py
"""

from __future__ import annotations

import json
from pathlib import Path

import knowledge as K

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "android" / "app" / "src" / "main" / "assets" / "knowledge.json"

TEMPLATES = {"rc-en": "Answer from the passages.\n\n{q}\nAnswer:",
             "rc-hi": "अनुच्छेदों से उत्तर दीजिए।\n\n{q}\nउत्तर:"}      # make_qa.PROMPTS
LABELS = {
    "en": {"card": "Checked answer (AnuLM knowledge pack)", "source": "Source",
           "free": "Not from the knowledge pack: this answer may be wrong. Please check it."},
    "hi": {"card": "जाँचा हुआ उत्तर (AnuLM ज्ञान पैक)", "source": "स्रोत",
           "free": "यह उत्तर ज्ञान पैक से नहीं है: यह गलत हो सकता है। कृपया जाँच लें।"},
}
GROUNDED_CASES = [  # (answer, passage id, lang, expected)
    ("New Delhi", "capital", "en", True), ("6000 rupees", "pm_kisan", "en", True),
    ("not found in the passages", "capital", "en", False), ("[Name]", "leave_letter", "en", False),
    ("Make sure you have a valid passport", "password", "en", False),
    ("नई दिल्ली", "capital", "hi", True), ("अनुच्छेदों में उत्तर नहीं मिला", "capital", "hi", False),
    ("एक ही खेत में हर बार एक ही फसल के बजाय बार बार एक ही फसल के बजाय बार बार", "crop_rotation", "hi", False),
]


def main():
    pack = K.Pack.load()
    passages = [{k: p[k] for k in ("id", "lang", "topic", "safety", "title", "keys", "text")}
                for p in pack.passages]
    by = {(p["lang"], p["id"]): p for p in pack.passages}
    golden = []
    for line in open(HERE / "retrieval_check.jsonl", encoding="utf-8"):
        q = json.loads(line)["q"]
        pl = pack.plan(q)
        g = {"q": q, "mode": pl["mode"], "hits": [p["id"] for _, p in pl["hits"]] if pl["mode"] != "free" else []}
        if pl["mode"] == "read":
            g["reader"] = [p["id"] for p in K.reader_passages(pack, pl)]
            g["reader_alt"] = [p["id"] for p in K.reader_passages(pack, pl, alt=True)]
        golden.append(g)
    gcases = [{"answer": a, "passage": pid, "lang": lang, "want": want}
              for a, pid, lang, want in GROUNDED_CASES]
    agree_cases = [("6000 rupees", "6000", True), ("the peacock", "the tiger", False),
                   ("Rabindranath Tagore", "Rabindranath tagore", True), ("", "New Delhi", False)]
    for a, b, want in agree_cases:
        assert K.agree(a, b) == want, (a, b)
    for c in gcases:
        got = K.grounded(c["answer"], by[(c["lang"], c["passage"])])
        assert got == c["want"], c
    asset = {
        "version": 1,
        "weights": {"keys": K.W_KEYS, "title": K.W_TITLE, "text": K.W_TEXT},
        "read_min": K.READ_MIN, "card_min": K.CARD_MIN, "cover_min": K.COVER_MIN,
        "strong_score": K.STRONG_SCORE, "creative": sorted(K.CREATIVE),
        "prefix_min": K.PREFIX_MIN, "punct": "".join(sorted(K.PUNCT)),
        "stop": sorted(K.STOP), "fillers": K.FILLERS, "templates": TEMPLATES, "labels": LABELS,
        "passages": passages, "golden_plans": golden, "golden_grounded": gcases,
        "golden_agree": [{"a": a, "b": b, "want": w} for a, b, w in agree_cases],
    }
    OUT.write_text(json.dumps(asset, ensure_ascii=False, indent=0), encoding="utf-8")
    modes = {m: sum(g["mode"] == m for g in golden) for m in ("card", "read", "free")}
    print(f"{OUT}: {len(passages)} passages, {len(golden)} golden plans {modes}, "
          f"{OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
