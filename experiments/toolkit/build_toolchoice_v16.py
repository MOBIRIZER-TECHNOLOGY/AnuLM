"""v16 tool-choice rows: set_timer, datetime and answer, each with a contrast.

v14 alone (17 Dec, sorted by pattern only) took set_timer as calculator or set_reminder, and took
datetime and answer commands as `unsupported`. This set teaches the right choice:
  timer       set_timer {"duration"}: study, break and test countdowns in many wordings
  timer_calc  calculator: arithmetic about minutes and hours ("3 ghante me kitne minute")
  dt          datetime: the time, the day, the date, the month or year, "is today Sunday"
  dt_unsup    unsupported: the time somewhere else, the weather (needs the internet)
  ans         answer: class 6-10 study questions (what is / explain / define), en, hi, Hinglish
  ans_unsup   unsupported: play music, order food, book a cab, post online

Every message comes from this file's templates and word lists (seeded; no model rewording), filled by
the helpers of mobile/agent/toolcall_data.py. Rows use the single-step format of
data/omni/toolcall_train.jsonl ({"question": "फ़ोन टूल कॉल: <msg>", "answer", "lang", "src", "tool",
"message"}, plus "gen" and "kind").

Validation: one template in four (per kind and language) is held out, so validation measures new
wordings, not new fillers. Validation is for choosing a checkpoint only.

Leak check: build_toolkit_v13.leak_check, i.e. no message equal to, within edit
similarity 0.8 of, or sharing a 6-word run with any eval/test message (mobile/eval, multistep and
multiquery tests, *_test.jsonl, reasoning_set, golden), and no message containing a whole eval
message of 3+ words. A template with any such message is dropped whole (the build prints which).

  python -X utf8 experiments/toolkit/build_toolchoice_v16.py
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import toolcall_data as TD          # noqa: E402  (fillers, polite/speech forms, row())
from build_toolkit_v13 import eval_messages, leak_check, norm  # noqa: E402

SEED = 161
OUT = ROOT / "data" / "omni"

CONCEPTS = {
    "en": ["photosynthesis", "a prime number", "Newton's first law of motion", "an acid", "the HCF of two numbers",
           "a noun", "democracy", "the water cycle", "a rational number", "friction", "an atom", "respiration",
           "the Pythagoras theorem", "a cell", "osmosis", "electric current", "a quadratic equation", "an ecosystem",
           "the refraction of light", "a magnet", "an adjective", "the Indian constitution", "a food chain",
           "the area of a circle", "evaporation", "a fraction", "gravity", "a pronoun", "the monsoon", "an isotope"],
    "hi": ["प्रकाश संश्लेषण", "अभाज्य संख्या", "न्यूटन का पहला नियम", "अम्ल", "महत्तम समापवर्तक", "संज्ञा", "लोकतंत्र",
           "जल चक्र", "परिमेय संख्या", "घर्षण", "परमाणु", "श्वसन", "पाइथागोरस प्रमेय", "कोशिका", "परासरण",
           "विद्युत धारा", "द्विघात समीकरण", "पारिस्थितिकी तंत्र", "प्रकाश का अपवर्तन", "चुंबक", "विशेषण", "संविधान",
           "खाद्य श्रृंखला", "वाष्पीकरण", "भिन्न", "गुरुत्वाकर्षण", "सर्वनाम", "मानसून", "समस्थानिक"],
    "hinglish": ["photosynthesis", "prime number", "Newton ka pehla niyam", "acid", "HCF", "sangya", "loktantra",
                 "water cycle", "rational number", "gharshan", "atom", "shwasan", "Pythagoras theorem", "cell",
                 "osmosis", "electric current", "quadratic equation", "ecosystem", "refraction", "chumbak",
                 "visheshan", "samvidhan", "food chain", "vashpikaran", "bhinn", "gravity", "sarvanam", "monsoon"],
}
CITIES = {"en": ["London", "Dubai", "New York", "Tokyo", "Singapore"],
          "hi": ["लंदन", "दुबई", "न्यूयॉर्क", "टोक्यो", "अमेरिका"],
          "hinglish": ["London", "Dubai", "America", "Japan", "Canada"]}
SONGS = {"en": ["some old Hindi songs", "the new Arijit song", "bhajans", "lofi music"],
         "hi": ["पुराने गाने", "अरिजीत का नया गाना", "भजन", "कोई अच्छा गाना"],
         "hinglish": ["purane gaane", "Arijit ka naya gaana", "bhajan", "koi accha gaana"]}
FOODS = {"en": ["a pizza", "two plates of momos", "biryani"], "hi": ["पिज़्ज़ा", "दो प्लेट मोमो", "बिरयानी"],
         "hinglish": ["pizza", "do plate momos", "biryani"]}
PLACES = {"en": ["the railway station", "the airport", "Patna Junction"], "hi": ["रेलवे स्टेशन", "एयरपोर्ट", "पटना जंक्शन"],
          "hinglish": ["station", "airport", "Patna Junction"]}

# (kind, lang, tool, template, argmap)
T = [
    # --- timer: set_timer
    ("timer", "en", "set_timer", "Start a {dur} study timer", {"duration": "dur"}),
    ("timer", "en", "set_timer", "{dur} countdown for my break", {"duration": "dur"}),
    ("timer", "en", "set_timer", "Time me for {dur}", {"duration": "dur"}),
    ("timer", "en", "set_timer", "Give me {dur} to solve this, start the timer", {"duration": "dur"}),
    ("timer", "en", "set_timer", "I want to read for {dur}, set a timer", {"duration": "dur"}),
    ("timer", "en", "set_timer", "Begin a countdown of {dur}", {"duration": "dur"}),
    ("timer", "en", "set_timer", "Run a {dur} timer for the maths test", {"duration": "dur"}),
    ("timer", "en", "set_timer", "Start counting down {dur} for me", {"duration": "dur"}),
    ("timer", "en", "set_timer", "Set the timer to {dur} for my practice", {"duration": "dur"}),
    ("timer", "en", "set_timer", "I am taking a {dur} break, start a countdown", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "{dur} की उल्टी गिनती चालू करो", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "पढ़ाई के लिए {dur} का टाइमर चलाओ", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "मेरे ब्रेक के लिए {dur} का टाइमर", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "{dur} की गिनती शुरू करो", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "टेस्ट के लिए {dur} का टाइमर चालू करो", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "{dur} का काउंटडाउन लगाओ", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "मुझे {dur} दो, टाइमर चला दो", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "{dur} के लिए घड़ी में टाइमर लगा दो", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "अभ्यास के लिए {dur} का टाइमर शुरू करो", {"duration": "dur"}),
    ("timer", "hi", "set_timer", "{dur} बाद बजने वाला टाइमर लगाओ", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "{dur} ka countdown shuru karo", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "padhai ke liye {dur} ka timer chalao", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "{dur} ki ulti ginti start karo", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "break ke liye {dur} ka timer", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "test ke liye {dur} timer on karo", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "{dur} ke liye timer chala do", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "mujhe {dur} do, timer start karo", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "practice ke liye {dur} ka countdown", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "{dur} baad bajne wala timer lagao", {"duration": "dur"}),
    ("timer", "hinglish", "set_timer", "ek {dur} ka timer set kar do", {"duration": "dur"}),
    # --- timer_calc: calculator (arithmetic about time units)
    ("timer_calc", "en", "calculator", "How many minutes are there in {h} hours", {}),
    ("timer_calc", "en", "calculator", "What is {m} minutes plus {m2} minutes", {}),
    ("timer_calc", "en", "calculator", "How many seconds make {m} minutes", {}),
    ("timer_calc", "en", "calculator", "If I study {m} minutes a day, how many minutes is that in {d} days", {}),
    ("timer_calc", "en", "calculator", "{m} minutes times {d}", {}),
    ("timer_calc", "hi", "calculator", "{h} घंटे में कितने मिनट होते हैं", {}),
    ("timer_calc", "hi", "calculator", "{m} मिनट और {m2} मिनट मिलाकर कितने हुए", {}),
    ("timer_calc", "hi", "calculator", "{m} मिनट में कितने सेकंड होते हैं", {}),
    ("timer_calc", "hi", "calculator", "रोज़ {m} मिनट पढ़ूँ तो {d} दिन में कितने मिनट", {}),
    ("timer_calc", "hi", "calculator", "{m} मिनट गुणा {d} कितना होता है", {}),
    ("timer_calc", "hinglish", "calculator", "{h} ghante me kitne minute hote hain", {}),
    ("timer_calc", "hinglish", "calculator", "{m} minute plus {m2} minute kitna hua", {}),
    ("timer_calc", "hinglish", "calculator", "{m} minute me kitne second hote hain", {}),
    ("timer_calc", "hinglish", "calculator", "roz {m} minute padhu to {d} din me kitne minute", {}),
    ("timer_calc", "hinglish", "calculator", "{m} minute guna {d} kitna hai", {}),
    # --- dt: datetime
    ("dt", "en", "datetime", "What's the time right now", {}),
    ("dt", "en", "datetime", "Tell me today's date", {}),
    ("dt", "en", "datetime", "What day of the week is it", {}),
    ("dt", "en", "datetime", "Is today {day}", {}),
    ("dt", "en", "datetime", "Which month are we in", {}),
    ("dt", "en", "datetime", "What year is it now", {}),
    ("dt", "en", "datetime", "Tell me the time", {}),
    ("dt", "en", "datetime", "What date is it going to be tomorrow", {}),
    ("dt", "en", "datetime", "Is it {day} tomorrow", {}),
    ("dt", "en", "datetime", "How late is it", {}),
    ("dt", "en", "datetime", "Show me the current time", {}),
    ("dt", "en", "datetime", "I need today's date for my homework", {}),
    ("dt", "en", "datetime", "Check which day it is today", {}),
    ("dt", "hi", "datetime", "अभी क्या समय हुआ है", {}),
    ("dt", "hi", "datetime", "आज कौन सा दिन है", {}),
    ("dt", "hi", "datetime", "आज कौन सी तारीख है", {}),
    ("dt", "hi", "datetime", "यह कौन सा महीना चल रहा है", {}),
    ("dt", "hi", "datetime", "क्या आज {day_hi} है", {}),
    ("dt", "hi", "datetime", "समय बताओ", {}),
    ("dt", "hi", "datetime", "कल कौन सी तारीख होगी", {}),
    ("dt", "hi", "datetime", "कल कौन सा दिन होगा", {}),
    ("dt", "hi", "datetime", "अभी कितना बजा है", {}),
    ("dt", "hi", "datetime", "यह कौन सा साल है", {}),
    ("dt", "hi", "datetime", "आज दिनांक क्या है", {}),
    ("dt", "hi", "datetime", "घड़ी में अभी क्या टाइम है", {}),
    ("dt", "hi", "datetime", "आज का दिन और तारीख बताओ", {}),
    ("dt", "hinglish", "datetime", "abhi time kya hua hai", {}),
    ("dt", "hinglish", "datetime", "aaj kaun sa din hai", {}),
    ("dt", "hinglish", "datetime", "aaj ki date kya hai", {}),
    ("dt", "hinglish", "datetime", "kya aaj {day_hl} hai", {}),
    ("dt", "hinglish", "datetime", "kaun sa mahina chal raha hai", {}),
    ("dt", "hinglish", "datetime", "time batao", {}),
    ("dt", "hinglish", "datetime", "kal kaun si date hogi", {}),
    ("dt", "hinglish", "datetime", "kal kaun sa din hoga", {}),
    ("dt", "hinglish", "datetime", "abhi kitna baja hai", {}),
    ("dt", "hinglish", "datetime", "ye kaun sa saal hai", {}),
    ("dt", "hinglish", "datetime", "aaj ka din aur date batao", {}),
    ("dt", "hinglish", "datetime", "ghadi me abhi kya time hai", {}),
    ("dt", "hinglish", "datetime", "homework ke liye aaj ki date batao", {}),
    # --- dt_unsup: unsupported (another place, weather)
    ("dt_unsup", "en", "unsupported", "What time is it in {city}", {}),
    ("dt_unsup", "en", "unsupported", "What is the weather today", {}),
    ("dt_unsup", "en", "unsupported", "Will it rain in {city} tomorrow", {}),
    ("dt_unsup", "hi", "unsupported", "{city} में अभी क्या समय है", {}),
    ("dt_unsup", "hi", "unsupported", "आज मौसम कैसा रहेगा", {}),
    ("dt_unsup", "hi", "unsupported", "कल {city} में बारिश होगी क्या", {}),
    ("dt_unsup", "hinglish", "unsupported", "{city} me abhi kitne baje hain", {}),
    ("dt_unsup", "hinglish", "unsupported", "aaj mausam kaisa hai", {}),
    ("dt_unsup", "hinglish", "unsupported", "kal {city} me baarish hogi kya", {}),
    ("dt_unsup", "en", "unsupported", "How hot will it be in {city} today", {}),
    ("dt_unsup", "hi", "unsupported", "आज {city} का तापमान कितना है", {}),
    ("dt_unsup", "hinglish", "unsupported", "aaj {city} ka temperature kitna hai", {}),
    # --- ans: answer (study questions)
    ("ans", "en", "answer", "What is {c}", {}),
    ("ans", "en", "answer", "Explain {c} to me", {}),
    ("ans", "en", "answer", "Define {c} in simple words", {}),
    ("ans", "en", "answer", "Can you teach me about {c}", {}),
    ("ans", "en", "answer", "I don't understand {c}, help me", {}),
    ("ans", "en", "answer", "Give an example of {c}", {}),
    ("ans", "en", "answer", "Tell me two facts about {c}", {}),
    ("ans", "en", "answer", "Write a short note on {c}", {}),
    ("ans", "hi", "answer", "{c} क्या है", {}),
    ("ans", "hi", "answer", "{c} किसे कहते हैं", {}),
    ("ans", "hi", "answer", "{c} समझाओ", {}),
    ("ans", "hi", "answer", "मुझे {c} के बारे में बताओ", {}),
    ("ans", "hi", "answer", "{c} का एक उदाहरण दो", {}),
    ("ans", "hi", "answer", "{c} आसान भाषा में समझा दो", {}),
    ("ans", "hi", "answer", "{c} पर छोटा नोट लिखो", {}),
    ("ans", "hi", "answer", "{c} मुझे समझ नहीं आया, मदद करो", {}),
    ("ans", "hinglish", "answer", "{c} kya hota hai", {}),
    ("ans", "hinglish", "answer", "{c} samjhao", {}),
    ("ans", "hinglish", "answer", "{c} kise kehte hain", {}),
    ("ans", "hinglish", "answer", "mujhe {c} ke baare me batao", {}),
    ("ans", "hinglish", "answer", "{c} ka ek example do", {}),
    ("ans", "hinglish", "answer", "{c} aasan bhasha me samjha do", {}),
    ("ans", "hinglish", "answer", "{c} par chhota note likho", {}),
    ("ans", "hinglish", "answer", "{c} samajh nahi aaya, help karo", {}),
    # --- ans_unsup: unsupported (needs the internet or another app)
    ("ans_unsup", "en", "unsupported", "Play {song}", {}),
    ("ans_unsup", "en", "unsupported", "Order {food} for dinner", {}),
    ("ans_unsup", "en", "unsupported", "Book a cab to {place}", {}),
    ("ans_unsup", "en", "unsupported", "Post my photo on Instagram", {}),
    ("ans_unsup", "hi", "unsupported", "{song} चलाओ", {}),
    ("ans_unsup", "hi", "unsupported", "खाने में {food} ऑर्डर करो", {}),
    ("ans_unsup", "hi", "unsupported", "{place} के लिए कैब बुक करो", {}),
    ("ans_unsup", "hi", "unsupported", "मेरी फोटो इंस्टाग्राम पर डालो", {}),
    ("ans_unsup", "hinglish", "unsupported", "{song} bajao", {}),
    ("ans_unsup", "hinglish", "unsupported", "dinner me {food} order karo", {}),
    ("ans_unsup", "hinglish", "unsupported", "{place} ke liye cab book karo", {}),
    ("ans_unsup", "hinglish", "unsupported", "meri photo instagram pe daal do", {}),
]
PER = {"timer": 24, "timer_calc": 14, "dt": 8, "dt_unsup": 8, "ans": 16, "ans_unsup": 8}
DAYS = (["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"],
        ["somvar", "mangalvar", "budhvar", "guruvar", "shukravar", "shanivar", "ravivar", "sunday", "monday"])
ASK_LEAD = {"en": ["", "", "anulm ", "hey anulm, ", "quick question, ", "excuse me, ", "do you know, "],
            "hi": ["", "", "अनुलम ", "सुनो, ", "एक बात बताओ, ", "अरे, ", "ज़रा देखकर बताओ, "],
            "hinglish": ["", "", "anulm ", "suno, ", "ek baat batao, ", "arre, ", "zara dekh ke batao, "]}
ASK_TAIL = {"en": ["", "", "?", " anulm"], "hi": ["", "", "?", " भैया"], "hinglish": ["", "", "?", " yaar"]}
QUESTION = re.compile(r"^(can you|i don't)|help|मदद|समझ नहीं", re.I)
TAG = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}


def fill(rnd: random.Random, lang: str) -> dict:
    v = TD.fill(rnd, lang, "")
    v.update(c=rnd.choice(CONCEPTS[lang]), city=rnd.choice(CITIES[lang]), song=rnd.choice(SONGS[lang]),
             food=rnd.choice(FOODS[lang]), place=rnd.choice(PLACES[lang]), day=rnd.choice(DAYS[0]),
             day_hi=rnd.choice(DAYS[1]), day_hl=rnd.choice(DAYS[2]), h=str(rnd.choice([2, 3, 4, 5, 6])),
             m=str(rnd.choice([15, 20, 25, 30, 35, 40, 45])), m2=str(rnd.choice([10, 12, 18, 50])),
             d=str(rnd.choice([5, 6, 7, 10, 30])))
    return v


def build(drop: set[int] = frozenset()) -> tuple[list[dict], list[dict]]:
    rnd = random.Random(SEED)
    train, val, seen = [], [], set()
    idx = collections.Counter()
    for i, (kind, lang, tool, tmpl, argmap) in enumerate(T):
        held = idx[(kind, lang)] % 4 == 3          # one template in four: validation only
        idx[(kind, lang)] += 1
        if i in drop:
            continue
        k = PER[kind]
        for _ in range(k * 3):                     # retries for duplicates
            if k == 0:
                break
            v = fill(rnd, lang)
            msg = re.sub(r"\s+", " ", tmpl.format(**v)).strip()
            if kind in ("timer", "ans_unsup") or (kind == "ans" and not QUESTION.search(tmpl)):
                msg = TD.polite(msg, lang, rnd)   # "please …" / "ज़रा …" on commands only
            elif kind in ("dt", "dt_unsup"):    # a question: an opening, never "please"
                lead, tail = rnd.choice(ASK_LEAD[lang]), rnd.choice(ASK_TAIL[lang])
                msg = lead + (msg[0].lower() + msg[1:] if lead and lang == "en" else msg) + tail
            if lang in ("en", "hinglish"):
                low = TD.speechify(msg, rnd)
                if low != msg:
                    msg = low
                    v = {k2: TD.PUNCT.sub("", x.lower()) for k2, x in v.items()}
            if msg.lower() in seen:
                continue
            seen.add(msg.lower())
            args = {k2: v[s] for k2, s in argmap.items()}
            r = TD.row(msg, tool, args, TAG[lang], "anulm_written")
            r.update(gen="build_toolchoice_v16", kind=kind, tmpl=i)
            (val if held else train).append(r)
            k -= 1
    random.Random(SEED + 1).shuffle(train)
    random.Random(SEED + 2).shuffle(val)
    return train, val


EVAL_SHORT: list[str] = []


def contains_eval(msgs: list[str]) -> list[tuple]:
    """An eval message of 3+ words inside a training message ("hey anulm, <eval message>?") is a leak too."""
    if not EVAL_SHORT:
        EVAL_SHORT.extend(sorted({n for n in map(norm, eval_messages()[0]) if 3 <= len(n.split()) <= 12}))
    hits = []
    for m in msgs:
        n = f" {norm(m)} "
        for e in EVAL_SHORT:
            if f" {e} " in n:
                hits.append(("contains", m, e))
                break
    return hits


def main():
    drop: set[int] = set()
    while True:                       # a template with any message near an eval message is dropped whole
        train, val = build(drop)
        msgs = sorted({r["message"] for r in train + val})
        lc = leak_check(msgs)
        lc["hits"] += contains_eval(msgs)
        tmpl_of = {r["message"]: r["tmpl"] for r in train + val}
        bad = {tmpl_of[h[1]] for h in lc["hits"]}
        if not bad:
            break
        for i in sorted(bad):
            print(f"  dropped template {i} {T[i][0]}/{T[i][1]}: {T[i][3]!r}")
        drop |= bad
    print(f"leak check: {len(msgs)} messages vs {lc['n_eval']} eval/test strings from {len(lc['files'])} files; "
          f"max edit similarity {lc['max_sim'][0]:.3f} ({lc['max_sim'][1]!r} ~ {lc['max_sim'][2]!r})")
    if lc["hits"]:
        for h in lc["hits"][:40]:
            print("  LEAK", h)
        sys.exit(f"build failed: {len(lc['hits'])} leak hits")
    for name, rows in (("train", train), ("validation", val)):
        p = OUT / f"toolchoice_v16_{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} -> {p}")
        print("  by kind:", dict(collections.Counter(r["kind"] for r in rows)))
        print("  by tool:", dict(collections.Counter(r["tool"] for r in rows)))
        print("  by lang:", dict(collections.Counter(r["lang"] for r in rows)))


if __name__ == "__main__":
    main()
