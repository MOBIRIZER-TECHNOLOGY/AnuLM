"""v21 tool-choice rows: study questions in many wordings and on many subjects, next to notes to keep and things the phone cannot do.

v20's new timer rows made timers 52% of the tool-choice rows. Its score on the v16 set fell from 93.6 to 90.5%: "samvidhan ke baare me
batao" went to unsupported and "write a short note on an acid" to add_note. v16 has few study sentences and few subjects. Here the
wordings are joined from parts, the subjects come from a longer list, and the neighbours (a note to keep, a request that needs another
app, the date) get rows too, so the meaning decides and not the first words.

Same leak rules as v20, against the v16, v17, v18 and v20 validation sets; a template near a held-out one, or with
a fifth of its messages too close to a test message, is dropped whole; otherwise only those messages go.
Validation = one template in four. Train = v20 train + the new train rows.

  python -X utf8 experiments/toolkit/build_toolchoice_v21.py
"""
from __future__ import annotations

import collections
import difflib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_toolchoice_v16 as B  # noqa: E402
import build_toolchoice_v17 as V17  # noqa: E402
import build_toolchoice_v18 as V18  # noqa: E402
import build_toolchoice_v20 as V20  # noqa: E402

SEED, OUT = 211, B.OUT
SUBJECTS = {
    "en": ["friction", "the water table", "a triangle", "the French Revolution", "democracy", "percentages", "the digestive system", "magnets", "fractions", "soil erosion", "the Mughal empire", "adjectives", "a noun", "evaporation",
           "the heart", "pollution", "a decimal number", "the Harappan civilisation", "simple interest", "cells", "acids and bases", "the solar system", "tenses", "area and perimeter", "nutrition", "sound waves", "the Constitution", "volcanoes"],
    "hi": ["घर्षण", "त्रिभुज", "लोकतंत्र", "प्रतिशत", "पाचन तंत्र", "भिन्न", "मिट्टी का कटाव", "मुग़ल साम्राज्य", "विशेषण", "वाष्पीकरण", "हृदय", "प्रदूषण", "दशमलव", "हड़प्पा सभ्यता", "साधारण ब्याज", "कोशिका", "सौर मंडल", "क्षेत्रफल", "पोषण", "ध्वनि", "संधि", "ज्वालामुखी", "मौलिक अधिकार", "समास"],
    "hinglish": ["gharshan", "friction", "tribhuj", "loktantra", "percentage", "paachan tantra", "fraction", "mitti ka kataav", "mughal samrajya", "visheshan", "evaporation", "dil ki banavat", "pradushan", "decimal", "harappa sabhyata", "simple interest",
                 "cell", "solar system", "kshetrafal", "poshan", "dhwani", "sandhi", "jwalamukhi", "maulik adhikar", "samas", "LCM", "ohm ka niyam", "french kranti"],
}
# openings and asks that are joined, and whole sentences; all are answer
STUDY = {
    "en": (["", "I have a test tomorrow, ", "For my class, ", "Before the exam, "],
           ["help me learn {c}", "go over {c} with me", "describe {c}", "summarise {c} in a few lines", "break down {c} for a beginner", "give me the main points of {c}", "write a paragraph about {c}", "write five lines on {c}", "make a short essay on {c}", "quiz me on {c}"],
           ["Why is {c} important", "I keep getting {c} wrong", "How would you explain {c} to a child", "My teacher asked about {c} and I had no answer", "What should I know about {c}", "I missed the lesson on {c}", "Where do we use {c} in real life", "Is {c} hard to learn"]),
    "hi": (["", "कल मेरी परीक्षा है, ", "मेरी क्लास के लिए ", "परीक्षा से पहले "],
           ["{c} पढ़ा दो", "{c} का मतलब बता दो", "{c} की ख़ास बातें बताओ", "{c} पर पाँच लाइन लिख दो", "{c} पर एक निबंध लिखो", "{c} दोहरा दो", "{c} के सवाल पूछो", "{c} को शुरू से सिखाओ", "{c} का सार लिखो"],
           ["{c} क्यों ज़रूरी है", "मुझसे {c} में हमेशा ग़लती होती है", "टीचर ने {c} पूछा था, मुझे नहीं आया", "{c} वाला पाठ मुझसे छूट गया", "{c} हमारे किस काम आता है", "बच्चे को {c} कैसे समझाएँगे", "{c} बहुत कठिन लग रहा है"]),
    "hinglish": (["", "kal mera exam hai, ", "meri class ke liye ", "exam se pehle "],
                 ["{c} padha do", "{c} ka matlab bata do", "{c} ki khaas baatein batao", "{c} par paanch line likh do", "{c} par ek nibandh likho", "{c} revise karwa do", "{c} ke sawal pucho", "{c} shuru se sikhao", "{c} ka saar likho", "{c} detail me bataiye", "{c} ka concept clear karo"],
                 ["{c} kyun zaroori hai", "mujhse {c} me hamesha galti hoti hai", "teacher ne {c} pucha tha, mujhe nahi aaya", "{c} wala chapter mujhse chhoot gaya", "{c} hamare kis kaam aata hai", "bachche ko {c} kaise samjhayenge", "{c} bahut mushkil lag raha hai", "{c} me doubt hai mera", "{c} dimag me nahi ghus raha"]),
}
X = {"text": "rtext"}
NEAR = [   # the neighbours: kind, language, tool, sentence, arguments
    ("note", "en", "add_note", "Note down that I must {rtext}", X), ("note", "en", "add_note", "Save this in my notes: {rtext}", X), ("note", "en", "add_note", "Keep a note saying {rtext}", X), ("note", "en", "add_note", "Put {rtext} in my notes", X),
    ("note", "hi", "add_note", "मेरे नोट्स में लिख लो: {rtext}", X), ("note", "hi", "add_note", "यह नोट कर लो, {rtext}", X), ("note", "hi", "add_note", "नोट में सेव करो: {rtext}", X), ("note", "hi", "add_note", "लिखकर रख लो कि {rtext}", X),
    ("note", "hinglish", "add_note", "mere notes me likh lo: {rtext}", X), ("note", "hinglish", "add_note", "ye note kar lo, {rtext}", X), ("note", "hinglish", "add_note", "notes me save karo: {rtext}", X), ("note", "hinglish", "add_note", "likh ke rakh lo ki {rtext}", X),
    ("ans_unsup", "en", "unsupported", "Find a video about {c} online", {}), ("ans_unsup", "en", "unsupported", "Buy me a book on {c}", {}), ("ans_unsup", "en", "unsupported", "Get {food} delivered to my house", {}), ("ans_unsup", "en", "unsupported", "Turn on {song} on the speaker", {}),
    ("ans_unsup", "hi", "unsupported", "{c} का वीडियो यूट्यूब पर चला दो", {}), ("ans_unsup", "hi", "unsupported", "{c} की किताब ऑनलाइन ख़रीद दो", {}), ("ans_unsup", "hi", "unsupported", "घर पर {food} मँगवा दो", {}), ("ans_unsup", "hi", "unsupported", "{place} की टिकट बुक कर दो", {}),
    ("ans_unsup", "hinglish", "unsupported", "{c} ka video youtube par chala do", {}), ("ans_unsup", "hinglish", "unsupported", "{c} ki kitaab online khareed do", {}), ("ans_unsup", "hinglish", "unsupported", "ghar pe {food} bhijwa do", {}), ("ans_unsup", "hinglish", "unsupported", "{place} ki ticket book kar do", {}),
    ("dt", "en", "datetime", "Remind me, which date is today", {}), ("dt", "en", "datetime", "By the way, is it {day} today", {}), ("dt", "en", "datetime", "I forgot what day it is", {}), ("dt", "en", "datetime", "Could you look at the clock and say the time", {}),
    ("dt", "hi", "datetime", "मैं भूल गया आज कौन सा वार है", {}), ("dt", "hi", "datetime", "घड़ी देखकर समय बता दो", {}), ("dt", "hi", "datetime", "आज {day_hi} ही है ना", {}), ("dt", "hi", "datetime", "तारीख याद नहीं आ रही, बता दो", {}),
    ("dt", "hinglish", "datetime", "main bhool gaya aaj kaun sa vaar hai", {}), ("dt", "hinglish", "datetime", "ghadi dekh kar time bata do", {}), ("dt", "hinglish", "datetime", "aaj {day_hl} hi hai na", {}), ("dt", "hinglish", "datetime", "tareekh yaad nahi aa rahi, bata do", {}),
]
PER = {**B.PER, "ans": 12, "note": 10, "ans_unsup": 10, "dt": 8}


def templates():
    r, out = random.Random(SEED), []
    for lang, (opens, asks, whole) in STUDY.items():
        joined = [o + (a if o or lang != "en" else a[0].upper() + a[1:]) for a in asks for o in opens]
        r.shuffle(joined)
        out += [("ans", lang, "answer", t, {}) for t in joined[:26] + whole]
    return out + NEAR


T21 = templates()


def build21(drop):
    saved = B.T, B.SEED, B.PER, B.CONCEPTS
    B.T, B.SEED, B.PER = T21, SEED, PER
    B.CONCEPTS = {k: list(v) + SUBJECTS[k] * 2 for k, v in saved[3].items()}
    try:
        tr, va = B.build(drop)
    finally:
        B.T, B.SEED, B.PER, B.CONCEPTS = saved
    for x in tr + va:
        x["gen"] = "build_toolchoice_v21"
    return tr, va


def main():
    read = lambda f: [json.loads(x) for x in open(OUT / f"toolchoice_{f}.jsonl", encoding="utf-8")]
    vals = [x for n in ("v16", "v17", "v18", "v20") for x in read(f"{n}_validation")]
    tables = {"build_toolchoice_v16": B.T, "build_toolchoice_v17": V17.T17, "build_toolchoice_v18": V18.T18, "build_toolchoice_v20": V20.T20}
    held = sorted({V17.skel(tables[x["gen"]][x["tmpl"]][3]) for x in vals})
    near = lambda a, b, lim: (m := difflib.SequenceMatcher(None, a, b)).real_quick_ratio() >= lim and m.quick_ratio() >= lim and m.ratio() >= lim
    msgs_v, runs_v = [B.norm(x["message"]) for x in vals], set().union(*(V17.runs(x["message"]) for x in vals))
    drop = {i for i, t in enumerate(T21) if any(near(V17.skel(t[3]), h, .7) for h in held)}
    print("templates", len(T21), "| near a held-out template:", len(drop))
    tr, va = build21(drop)
    msgs = sorted({x["message"] for x in tr + va})
    lc = B.leak_check(msgs)
    why = {m: "eval" for m in [h[1] for h in lc["hits"] + B.contains_eval(msgs)]}
    why |= {m: "validation" for m in msgs if V17.runs(m) & runs_v or any(near(B.norm(m), v, .85) for v in msgs_v)}
    per, bad = collections.Counter(x["tmpl"] for x in tr + va), collections.Counter(x["tmpl"] for x in tr + va if x["message"] in why)
    whole = {i for i, n in bad.items() if n >= per[i] / 5}              # the sentence itself is a test sentence: drop it all
    print("messages too close", collections.Counter(why.values()), "| templates dropped whole:", len(whole), [T21[i][3] for i in sorted(whole)])
    tr, va = ([x for x in rows if x["tmpl"] not in whole and x["message"] not in why] for rows in (tr, va))
    drop |= whole
    msgs = sorted({x["message"] for x in tr + va})
    lc = B.leak_check(msgs)                                             # again, on what is kept
    assert not lc["hits"] and not B.contains_eval(msgs)
    print(f"leak check: {len(msgs)} messages vs {lc['n_eval']} eval/test strings, highest edit similarity {lc['max_sim'][0]:.3f}")
    train = read("v20_train") + tr
    random.Random(SEED + 1).shuffle(train)
    for name, rows in (("train", train), ("validation", va)):
        with open(OUT / f"toolchoice_v21_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    count = lambda rows: dict(collections.Counter((x["kind"], x["lang"]) for x in rows))
    print("templates kept", len(T21) - len(drop), "| train", len(train), "new", len(tr), count(tr), "| validation", len(va), count(va))
    print("tools in train", collections.Counter(x["tool"] for x in train).most_common())


if __name__ == "__main__":
    main()
