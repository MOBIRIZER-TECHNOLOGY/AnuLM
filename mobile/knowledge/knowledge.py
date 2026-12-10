"""The offline knowledge pack: find the passage that answers an everyday question.

This is the reference for the phone app's `Knowledge.kt`; keep the two in step (same
normalisation, stopwords, weights and thresholds). No embeddings: a 400M model's phone
has no room for a second network, and ~80 hand-written passages are found reliably by
weighted keyword overlap.

    from knowledge import Pack
    pack = Pack.load()                       # pack_en.jsonl + pack_hi.jsonl beside this file
    hits = pack.search("Is tap water safe?") # [(score, passage), ...] best first
    plan = pack.plan("Is tap water safe?")   # {"mode": "card" | "read" | "free", ...}

Modes:
  card  the best passage is a safety passage (PIN/OTP, emergencies, first aid, unsafe
        water...) and matches well: the app shows the checked passage itself, no generation.
  read  a passage matches: the model reads it with its rc-en / rc-hi template (trained on
        SQuAD/MLQA with numbered passages) and the app shows the passage under the answer.
        Always THREE passages: in training, answerable items had 3 and the unanswerable ones
        2, so with 1 or 2 the model just says "not found" (measured 2026-12-10). The model's
        short answer is kept only when it is grounded in the matched passage (`grounded`).
  free  nothing matches: the plain Question/Answer prompt, as before.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

W_KEYS, W_TITLE, W_TEXT = 3.0, 2.0, 1.0
READ_MIN = 4.0          # best score below this -> free mode
CARD_MIN = 6.0          # a safety passage needs at least this for card mode
STRONG_SCORE = 12.0    # ...unless the passage scores this much: long, detailed questions
COVER_MIN = 1 / 3      # a passage must match a third of the question's terms, one of them
                       # in its keys or title ("cook dal makhani" ~ "cooking" is not enough)
PREFIX_MIN = 4          # shared-prefix match for inflections (mosquito/mosquitoes, फैलता/फैलती)

PUNCT = set(".,;:!?\"'()[]{}<>/\\|-–—_*#%&@+=~`^।॥“”‘’…")

STOP = set("""
a an the is are was were be been am do does did of to in on at for from by with and or not
no yes what which who whom whose why how when where can could should would will shall may
might must i me my mine we our you your he she it its they them their this that these those
there here if then than so as about into over under up down out very much many some any
tell please explain give write short simple words me us much make get one two three
india indian
क्या है हैं था थे हो होता होती होते का की के को में से पर और या भी तो ही यह वह ये वे कैसे
कौन कब कहाँ कहां क्यों कितना कितने कितनी किस किसी कोई कुछ एक मैं मेरा मेरे मेरी हम आप
अपना अपने अपनी बताइए बताएँ बताओ बताएं लिए करें करना कर दीजिए सरल शब्दों
ने लिया ली गया गई गए दिया दी जाता जाती जाते सकते सकती सकता रहा रही रहे हूँ हूं था जब तब
मुझे मुझको मैंने भारत भारतीय""".split())

# Creative requests go to the model, not to a passage that shares a word ("a poem about the monsoon").
CREATIVE = set("""poem poems poetry story stories song songs joke jokes kavita kahani geet
कविता कहानी गीत चुटकुला चुटकुले शायरी""".split())


def norm(word: str) -> str:
    """Lowercase, strip edge punctuation, drop the nukta and fold chandrabindu into
    anusvara, so गेहूँ/गेहूं and ज़िंक/जिंक meet."""
    w = word.lower().strip("".join(PUNCT))
    return w.replace("़", "").replace("ँ", "ं")


def terms(text: str) -> list[str]:
    out = []
    for raw in text.replace("/", " ").replace("-", " ").split():
        w = norm(raw)
        # small numbers ("15% of 200", "3 kg") say nothing about the topic; helplines do
        if w and w not in STOP and (len(w) >= 3 if w.isdigit() else len(w) > 1):
            out.append(w)
    return out


def match(q: str, field: set[str]) -> bool:
    if q in field:
        return True
    if len(q) >= PREFIX_MIN:
        for f in field:
            if len(f) >= PREFIX_MIN and (f.startswith(q) or q.startswith(f)):
                return True
    return False


def lang_of(text: str) -> str:
    return "hi" if any("ऀ" <= c <= "ॿ" for c in text) else "en"


class Pack:
    def __init__(self, passages: list[dict]):
        self.passages = passages
        for p in passages:
            p["_keys"] = set(terms(p["keys"]))
            p["_title"] = set(terms(p["title"]))
            p["_text"] = set(terms(p["text"]))
        self.df: dict[str, dict[str, int]] = {}
        for lang in ("en", "hi"):
            df: dict[str, int] = {}
            for p in passages:
                if p["lang"] == lang:
                    for t in p["_keys"] | p["_title"] | p["_text"]:
                        df[t] = df.get(t, 0) + 1
            self.df[lang] = df
        self.n = {lang: sum(p["lang"] == lang for p in passages) for lang in ("en", "hi")}

    @classmethod
    def load(cls, folder: Path = HERE) -> "Pack":
        rows = []
        for f in ("pack_en.jsonl", "pack_hi.jsonl"):
            rows += [json.loads(l) for l in open(folder / f, encoding="utf-8") if l.strip()]
        return cls(rows)

    def idf(self, lang: str, t: str) -> float:
        df = self.df[lang].get(t, 0)
        return math.log(1 + self.n[lang] / (df + 0.5))

    def search(self, question: str, k: int = 3) -> list[tuple[float, dict]]:
        lang = lang_of(question)
        qs = list(dict.fromkeys(terms(question)))
        scored = []
        for p in self.passages:
            if p["lang"] != lang:
                continue
            s, hit, strong = 0.0, 0, False
            for q in qs:
                w = W_KEYS if match(q, p["_keys"]) else W_TITLE if match(q, p["_title"]) else \
                    W_TEXT if match(q, p["_text"]) else 0.0
                if w:
                    s += w * self.idf(lang, q)
                    hit += 1
                    strong = strong or w >= W_TITLE
            if strong and (hit >= COVER_MIN * len(qs) - 1e-9 or s >= STRONG_SCORE):
                scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]

    def search_all(self, question: str) -> list[tuple[float, dict]]:
        """Like `search` but with no cover rule: any overlap, for the reader's extra passages."""
        lang = lang_of(question)
        qs = list(dict.fromkeys(terms(question)))
        scored = []
        for p in self.passages:
            if p["lang"] == lang:
                s = sum(self.idf(lang, q) for q in qs
                        if match(q, p["_keys"] | p["_title"] | p["_text"]))
                if s > 0:
                    scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        return scored

    def plan(self, question: str) -> dict:
        lang = lang_of(question)
        if any(norm(w) in CREATIVE for w in question.split()):
            return {"mode": "free", "lang": lang, "hits": [], "question": question}
        hits = self.search(question, 2)
        if not hits or hits[0][0] < READ_MIN:
            return {"mode": "free", "lang": lang, "hits": hits, "question": question}
        best = hits[0][1]
        if best["safety"] and hits[0][0] >= CARD_MIN:
            # a second checked card when it is nearly as good (fake link -> KYC scam + where to report)
            cards = [h for h in hits if h[1]["safety"] and h[0] >= 0.6 * hits[0][0]]
            return {"mode": "card", "lang": lang, "hits": cards, "question": question}
        return {"mode": "read", "lang": lang, "hits": hits[:1], "question": question}


FILLERS = {"en": ["national_flower", "handwash", "sky", "capital"],
           "hi": ["ganga", "national_days", "battery", "capital"]}


def reader_passages(pack: "Pack", plan: dict, alt: bool = False) -> list[dict]:
    """Three passages for the reader: the match, then the next search hits, then fixed
    off-topic fillers. The match goes first in English and last in Hindi (each placement
    gave the most right answers in a 9-question probe; a small sample). `alt` puts the match
    in the middle: the app reads twice and keeps the short answer only if both readings agree,
    because the phone's int8 reader sometimes picks a wrong span from the right passage
    ("national bird" -> "the tiger", from "national animal is the tiger")."""
    lang, right = plan["lang"], plan["hits"][0][1]
    rest = [p for _, p in pack.search_all(plan["question"]) if p is not right][:2]
    byid = {p["id"]: p for p in pack.passages if p["lang"] == lang}
    for f in FILLERS[lang]:
        if len(rest) >= 2:
            break
        if f != right["id"] and all(f != p["id"] for p in rest):
            rest.append(byid[f])
    if alt:
        return rest[:1] + [right] + rest[1:]
    return [right] + rest if lang == "en" else rest + [right]


def agree(a: str, b: str) -> bool:
    """Two readings agree when the shorter one's words are mostly inside the longer one."""
    wa = [norm(w) for w in a.replace("-", " ").split() if norm(w)]
    wb = [norm(w) for w in b.replace("-", " ").split() if norm(w)]
    if not wa or not wb:
        return False
    short, long_ = (wa, set(wb)) if len(wa) <= len(wb) else (wb, set(wa))
    return sum(w in long_ for w in short) >= 0.8 * len(short)


def grounded(answer: str, passage: dict) -> bool:
    """The model's answer counts only if nearly all its words are in the matched passage:
    the reader is extractive, so anything else is copied from a filler or invented."""
    def ws(t: str) -> list[str]:
        t = re.sub(r"(?<=\d),(?=\d)", "", t)                  # 6,000 -> 6000
        return [w for w in (norm(x) for x in t.replace("-", " ").split()) if w]
    a = ws(answer)
    if not a or answer.strip().lower().startswith(("not found", "अनुच्छेदों में", "[")):
        return False
    grams = [tuple(a[i:i + 4]) for i in range(len(a) - 3)]
    if len(grams) != len(set(grams)):                            # stuck in a loop
        return False
    words = set(ws(passage["text"]))
    return sum(w in words for w in a) >= 0.8 * len(a)


def read_prompt(question: str, passages: list[dict], templates: dict) -> str:
    """The rc-en / rc-hi prompt in make_rc.py's layout: numbered passages, then the question."""
    lang = lang_of(question)
    qword = "Question" if lang == "en" else "प्रश्न"
    body = "\n\n".join(f"[{i + 1}] {p['text']}" for i, p in enumerate(passages))
    return templates[f"rc-{lang}"].format(q=f"{body}\n\n{qword}: {question}")


if __name__ == "__main__":
    import sys
    pack = Pack.load()
    for q in sys.argv[1:]:
        pl = pack.plan(q)
        print(q, "->", pl["mode"], [(s, p["id"]) for s, p in pl["hits"]])
