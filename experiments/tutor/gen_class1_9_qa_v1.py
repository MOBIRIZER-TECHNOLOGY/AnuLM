"""Study Q&A for Classes 1-9 (CBSE and Bihar Board), Hindi and English -> data/edtech/class1_9_qa_v1/.

Same pipeline as gen_class10_12_qa_v1.py (local qwen3:30b-a3b only, sympy checks, qwen3 judge, eval and copy
guards, licence check); this file only sets which jobs to run and the prompts for younger classes, through the
hooks that builder exposes. Class 6 is left out: it already has reviewed Q&A sets (edtech/qa/class6/, REVIEW_class6_*.md).

Jobs
  Classes 7, 8, 9 (maths, science, social science)
    own     maths, every topic, English and Hindi: worked questions with a sympy check (anulm_written)
    own     science topics with formulas (speed, pressure, sound, mole, work and energy ...): numericals only
    chunk   per topic up to 1 Hindi and 1 English open passage at the class's level -> Q&A in that language
            (DIKSHA teacher-training items left out with build_class_pack.TEACHER)
    xchunk  science / social topics with no Hindi passage: 1 English passage -> Hindi Q&A with the English evidence
            sentence (not maths: in the pilot, Hindi maths terms translated from English were often wrong, e.g.
            'अक्षय' for axiom; Hindi maths comes from own-written, sympy-checked rows)
  Classes 1-5 (own-written only: the open passages for these classes are teacher-facing or far above level)
    own     maths, every topic, English and Hindi: small numbers; kept only with a passing sympy 'value' check
    own     EVS (Classes 3-5), every topic, English only: simple facts, kept only if the judge marks them correct
            and clear (Hindi EVS was dropped after the pilot: wrong facts got past the judge)

Run:  gen [--classes 7,8,9] | judge | finish   (the same commands and options as gen_class10_12_qa_v1.py)
"""
from __future__ import annotations

import collections
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gen_class10_12_qa_v1 as base                     # noqa: E402

ROOT = base.ROOT
TEACHER = re.compile(r"d\.?\s*el\.?\s*ed|b\.?\s*ed\b|शिक्षक|अध्यापक|सिखाने|छात्रों को|बच्चों में|बच्चे को|छात्र को|शिक्षण|पढ़ाने|teacher|teaching|pedagog", re.I)
# (copied from edtech/packs/build_class_pack.py, which sets paths at import time)

CLASSES_UPPER = (7, 8, 9)
CLASSES_PRIMARY = (1, 2, 3, 4, 5)
NUMERIC_SCI = {"sci.07.03.01", "sci.08.03.01", "sci.08.03.03", "sci.09.01.02", "sci.09.01.03", "sci.09.03.01",
               "sci.09.03.02", "sci.09.03.03", "sci.09.03.04", "sci.09.03.05"}

base.OUT = ROOT / "data/edtech/class1_9_qa_v1"
base.SEED = 109
base.ID_PREFIX = "c0109_"
base.CHUNK_SUBJECTS = ({(c, s) for c in CLASSES_UPPER for s in ("maths", "science", "social")}
                       | {(c, "maths") for c in CLASSES_PRIMARY} | {(c, "evs") for c in (3, 4, 5)})
base.OWN_FACTS_VIA_JUDGE = lambda t: t["class"] <= 5        # EVS facts: judge; Classes 7-9 science: numericals only
# Classes 1-5 maths: only rows whose answer sympy recomputes (the Hindi pilot's unchecked rows had nonsense the judge
# let through: '15 pakoras in a field', a question asking 'what work' answered with a count)
base.REQUIRE_CHECK = lambda t: t["class"] <= 5 and t["subject"] == "maths"
# ... and the judge reads them too: sympy proves the sum, not the story (review of the first 302 rows: about 1 in 6
# made no sense, e.g. 2/5 of the children are girls and 1/4 are boys; '16 balls' when he has 8; a symmetry topic
# answered with a division)
base.JUDGE_VERIFIED = lambda t: t["class"] <= 5 and t["subject"] == "maths"
base.CHUNK_FILTER = lambda r: not (r.get("src", "").startswith("diksha")
                                   and (TEACHER.search(r.get("title", "")) or TEACHER.search(r.get("text", "")[:3000])))
base.JUDGE_MEDIUM = "Hindi medium"

REAL_EN = ("The story must make sense in real life (things are where they really are; amounts are realistic) and the "
           "question must ask exactly what the answer gives. ")
REAL_HI = ("कहानी असल जीवन में सही लगे (चीज़ें वहीं हों जहाँ सच में होती हैं, मात्राएँ सही हों) और प्रश्न ठीक वही पूछे जो उत्तर देता है। ")
PRIMARY_MATHS = {
    "en": ("You write practice questions for a Class {cls} child in India (CBSE and Bihar Board), mathematics.\n"
           "Topic: {topic}. Every question must practise exactly this topic (not plain take-away sums unless the topic "
           "is subtraction).\n"
           "Write 3 DIFFERENT questions a Class {cls} child can do ({numbers}), in very simple words, with things from "
           "a Bihar village or town (mangoes, coins, a market, a school, a farm). Use different names, objects and "
           "numbers in each. Use your own wording; never copy a textbook (NCERT or any other) question. " + REAL_EN + "\n"
           "answer: 2-5 short, simple sentences showing how to get the answer, then 'Answer: ...' with the number and "
           "its unit or object. Plain text only, no LaTeX.\n"
           "kind: 'short' for one step, 'worked' for two or more steps. check_kind: 'value'. check_expr: a Python "
           "expression that computes the answer from the question's numbers, e.g. '45 + 27', '3 * 20 - 15', "
           "'Rational(3, 4) * 20'. final: only that number, e.g. '72' or '3/4'.{avoid}"),
    "hi": ("आप भारत के कक्षा {cls} के बच्चे (CBSE और बिहार बोर्ड, हिंदी माध्यम) के लिए गणित के अभ्यास प्रश्न लिखते हैं।\n"
           "विषय-वस्तु: {topic_hi} ({topic})। हर प्रश्न ठीक इसी विषय का अभ्यास कराए (जब तक विषय घटाना न हो, केवल घटाने वाले "
           "सवाल नहीं)।\n"
           "3 अलग-अलग प्रश्न लिखिए जिन्हें कक्षा {cls} का बच्चा हल कर सके ({numbers}), बहुत सरल शब्दों में, बिहार के गाँव या शहर "
           "की चीज़ों के साथ (आम, सिक्के, बाज़ार, स्कूल, खेत)। हर प्रश्न में अलग नाम, अलग चीज़ें और अलग संख्याएँ। प्रश्न और उत्तर "
           "सरल, शुद्ध हिंदी (देवनागरी) में। अपने शब्द प्रयोग कीजिए; किसी पाठ्यपुस्तक (NCERT या कोई अन्य) का प्रश्न कभी न दोहराएँ। "
           + REAL_HI + "\n"
           "answer: 2-5 छोटे, सरल वाक्यों में हल कैसे निकला, फिर 'उत्तर: ...' संख्या और उसकी इकाई या चीज़ के साथ। सादा पाठ, "
           "LaTeX नहीं।\n"
           "(Fields for a computer, in English/Python:) kind: 'short' for one step, 'worked' for two or more. check_kind: "
           "'value'. check_expr: a Python expression that computes the answer from the question's numbers, e.g. "
           "'45 + 27', '3 * 20 - 15', 'Rational(3, 4) * 20'. final: only that number, e.g. '72' or '3/4'.{avoid}"),
}
PRIMARY_EVS = {
    "en": ("You write simple study questions for Class {cls} children in India (CBSE and Bihar Board), environmental "
           "studies (EVS).\nTopic: {topic}.\n"
           "Write 3 DIFFERENT short questions about basic, well-known facts on this topic that a Class {cls} child learns. "
           "Answer each in 1-2 short, simple sentences. Write only facts you are completely sure of and that are true "
           "everywhere in India; no exact numbers, dates or names you are unsure of, no opinions, nothing a parent would "
           "disagree with. Use your own wording; never copy a textbook (NCERT or any other).\n"
           "kind: 'short' for a fact, 'concept' for a why/how question. check_kind 'none' and leave check_expr, "
           "check_lower, check_upper and final empty.{avoid}"),
    "hi": ("आप भारत के कक्षा {cls} के बच्चों (CBSE और बिहार बोर्ड, हिंदी माध्यम) के लिए पर्यावरण अध्ययन (EVS) के सरल प्रश्न लिखते हैं।\n"
           "विषय-वस्तु: {topic_hi} ({topic}).\n"
           "इस विषय पर 3 अलग-अलग छोटे प्रश्न लिखिए, ऐसे मूल और जाने-माने तथ्यों पर जो कक्षा {cls} का बच्चा सीखता है। हर उत्तर 1-2 छोटे, "
           "सरल वाक्यों में, सरल, शुद्ध हिंदी (देवनागरी) में। केवल वे तथ्य लिखिए जिनके बारे में आप पूरी तरह निश्चित हैं और जो पूरे भारत में "
           "सही हैं; अनिश्चित संख्या, तारीख या नाम नहीं, कोई राय नहीं। अपने शब्द प्रयोग कीजिए; किसी पाठ्यपुस्तक (NCERT या कोई अन्य) "
           "का वाक्य कभी न दोहराएँ।\n"
           "(The fields below are for a computer.) kind: 'short' for a fact, 'concept' for a why/how question. check_kind "
           "'none' and leave check_expr, check_lower, check_upper and final empty.{avoid}"),
}


PRIMARY_ITEM = {"type": "object", "properties": {
    "question": {"type": "string"}, "answer": {"type": "string"},
    "kind": {"type": "string", "enum": ["short", "worked"]},
    "check_kind": {"type": "string", "enum": ["value"]},
    "check_expr": {"type": "string"}, "final": {"type": "string"}},
    "required": ["question", "answer", "kind", "check_kind", "check_expr", "final"]}
PRIMARY_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "maxItems": 3, "items": PRIMARY_ITEM}},
                  "required": ["items"]}
NUMBERS = {1: "numbers up to 99", 2: "numbers up to 999", 3: "numbers up to 9999",
           4: "numbers up to 99999, simple fractions", 5: "large numbers, fractions and decimals"}


def schema_hook(j: dict, t: dict) -> dict | None:
    return PRIMARY_SCHEMA if t["class"] <= 5 and t["subject"] == "maths" else None


base.SCHEMA_HOOK = schema_hook


def prompt_hook(j: dict, t: dict, avoid: str) -> str | None:
    """Own-job prompts for these classes; the 10-12 prompts speak of board exams."""
    kw = dict(cls=t["class"], subject=base.SUBJ_EN[t["subject"]], subject_hi=base.SUBJ_HI[t["subject"]],
              topic=t["en"], topic_hi=t["hi"], focus=j["focus"], avoid=avoid, numbers=NUMBERS.get(t["class"], ""))
    if t["class"] <= 5:
        return (PRIMARY_MATHS if t["subject"] == "maths" else PRIMARY_EVS)[j["lang"]].format(**kw)
    p = base.PROMPT_OWN[j["lang"]].format(**kw)
    p = p.replace("original board-exam practice questions", "original practice questions")
    p = p.replace("बोर्ड परीक्षा जैसे मौलिक अभ्यास प्रश्न", "मौलिक अभ्यास प्रश्न")
    p = p.replace("as a good teacher would in an exam", "as a good teacher would")
    return p + (f"\nKeep the questions at Class {t['class']} level: no calculus, no topics from higher classes."
                if j["lang"] == "en" else
                f"\nप्रश्न कक्षा {t['class']} के स्तर के रखिए: उच्च कक्षाओं के विषय (जैसे कलन) नहीं।")


base.PROMPT_HOOK = prompt_hook
# The pilot's judge passed a Hindi Wikipedia orbit passage turned into garbled terms ('गर्भ कक्षा') for Class 8:
# ask the judge about level and terms too.
base.JUDGE_OWN = base.JUDGE_OWN.replace(
    "contradicting itself.", "contradicting itself, and the situation in the question makes sense in real life.")
base.JUDGE_PASSAGE = base.JUDGE_PASSAGE + (
    " Set clear to false as well if the question is far above Class {cls} level or uses a wrong or made-up word for a "
    "standard term.")


def _sorted(chunks: dict):
    return sorted(chunks.items(), key=lambda kv: hashlib.sha256(kv[0].encode()).hexdigest())


def _level(r: dict, tid: str) -> str:
    return next((s.get("level", "") for s in r.get("serves", []) if s["topic_id"] == tid), "")


def jobs() -> list[dict]:
    tops = base.topics()
    chunks = base.mapped_chunks(tops)
    js = []
    for tid, t in tops.items():
        langs = ("en", "hi")
        if t["subject"] == "maths":
            focus = (f"{t['en']} — questions with numbers, solved step by step" if t["class"] >= 7
                     else t["en"])
        elif t["subject"] == "science" and tid in NUMERIC_SCI:
            focus = f"{t['en']} — numerical problems with a formula (every question has numbers to calculate)"
        elif t["subject"] == "evs":
            focus = "simple facts"
            langs = ("en",)     # Hindi pilot: wrong facts the judge passed ('पक्षी के पंजे चिपचिपे'); see REVIEW
        else:
            continue
        for lang in langs:
            js.append({"job": f"own:{tid}:{lang}:0:0", "type": "own", "topic": tid, "lang": lang, "focus": focus})
    # passages: Classes 7-9 only, at the class's level ("fits"), at most 1 per topic and language
    per, has_hi = collections.Counter(), collections.Counter()
    for cid, (r, tid) in _sorted(chunks):
        t = tops[tid]
        if t["class"] not in CLASSES_UPPER or _level(r, tid) != "fits":
            continue
        n = len(r["text"].split())
        if r["lang"] == "hi":
            has_hi[tid] += 1
        if per[(tid, r["lang"])] >= 1 or n < (40 if r["lang"] == "hi" else 60):
            continue
        per[(tid, r["lang"])] += 1
        js.append({"job": f"chunk:{cid}", "type": "chunk", "topic": tid, "lang": r["lang"], "chunk": cid})
    done = set()
    for cid, (r, tid) in _sorted(chunks):
        t = tops[tid]
        if (t["class"] not in CLASSES_UPPER or t["subject"] == "maths" or has_hi[tid] or tid in done or r["lang"] != "en"
                or _level(r, tid) != "fits" or len(r["text"].split()) < 60 or f"chunk:{cid}" in {j["job"] for j in js}):
            continue
        done.add(tid)
        js.append({"job": f"xchunk:{cid}", "type": "xchunk", "topic": tid, "lang": "hi", "chunk": cid})
    # Classes 7-9 first, then 1-5 (the run is resumable; --classes picks a part)
    order = {c: i for i, c in enumerate(CLASSES_UPPER + CLASSES_PRIMARY)}
    return sorted(js, key=lambda j: order[tops[j["topic"]]["class"]])


base.jobs = jobs

if __name__ == "__main__":
    # Never start Ollama while a training run holds the GPU: wait here before any model command, and
    # base.wait_free() also runs before every single gen / judge call (sleeps 5 min while the lock exists).
    if len(sys.argv) > 1 and sys.argv[1] in ("gen", "judge"):
        base.wait_free()
    base.main()
