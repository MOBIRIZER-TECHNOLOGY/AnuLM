"""v13 tool-calling fix set: send_email, set_reminder (notification wording), one-step calculator.

Three failures of the phone model on the 65-command phone check (mobile/eval/model_tools.jsonl, an
EVAL set: read here only by the leak check, never as a source of wording):
  1. doable email commands answered "unsupported" (gold send_email);
  2. a Hindi "notification for a game" refused (gold set_reminder);
  3. a sum asked in words got calculator twice (gold: one calculator call, then done).

Every message here comes from this file's own templates and word lists (seeded, deterministic; no
model rewording). Rows use the multi-step trace format of data/omni/multistep_train_v10.jsonl:
  {"question": "फ़ोन टूल कॉल: <msg>[\nनतीजा 1: <tool> = <result>]", "answer": "<tool> {json}" | "done"
   | "unsupported", "lang", "src", "tool", "step", "message"}
Results are made by the phone's own reference loop (mobile/agent/multistep.step_result), so they are
exactly the strings the app writes. send_email has no result there (the loop cannot run it; the app
plans a single email through the single-step call), so an email trace is its first step only.
A calculator wording the phone's parser cannot compute ("23 aur 19 jod do") is likewise step 1 only.

Kinds: email, reminder, calc (one step, then done); contrast: unsupported (things v10/toolcall data
treat as unsupported: play a game, pay, cab, food, live news/scores, weather, music, smart home, social,
reading the inbox) and calc_then (calculator, then a note or SMS with the result, then done).

Leak check (fails the build): no message equal to, or within normalised edit similarity > 0.8 of, or
sharing a 6-word run with any message of the eval/test sets listed in EVAL_GLOBS.

  python -X utf8 experiments/toolkit/build_toolkit_v13.py [--out data/omni/multistep_toolkit_v13.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
import multistep as M  # noqa: E402  (the phone's reference loop: result strings)

SEED = 131
TOOL_Q = "फ़ोन टूल कॉल: "
EVAL_GLOBS = [
    "mobile/eval/model_tools.jsonl", "mobile/eval/*.jsonl", "mobile/eval/**/*.jsonl",
    "data/omni/multistep_test.jsonl", "data/omni/multistep_reworded_test.jsonl",
    "data/omni/multistep_reworded_fresh_s41.jsonl", "data/omni/multiquery_eval_*.jsonl",
    "data/omni/*_test.jsonl", "data/omni/*_test.*.jsonl", "experiments/reasoning/reasoning_set.jsonl",
    "golden/*", "golden/**/*",
]

# ------------------------------------------------------------------ word lists
EN = dict(
    names=["Riya", "Arjun", "Kabir", "Sana", "Mr Verma", "Mrs Das", "Rohit", "Ananya", "Farhan", "Meera",
           "Ishaan", "Tanvi", "Dev", "Nisha", "Aditya"],
    rels=["my teacher", "my class teacher", "the principal", "my coach", "my brother", "my sister",
          "my uncle", "my tutor"],
    bodies=["I am running late for class", "the class is cancelled", "I have finished the assignment",
            "I need the notes from today", "the fees are paid", "I reached home safely", "the test is on Monday",
            "I need one more day for the project", "my results are out", "I will bring the books tomorrow"],
    subjects=["the science project", "tomorrow's test", "the school trip", "the fee receipt",
              "the parent teacher meeting", "my leave", "the maths homework", "the admission form"],
)
HI = dict(
    names=["राहुल", "सीमा", "अंकित", "पूजा", "विकास", "शर्मा जी", "गुप्ता सर", "मीरा", "आरव", "कविता",
           "सुरेश", "अनीता"],
    rels=["टीचर", "प्रिंसिपल", "कोच", "भैया", "दीदी", "चाचा जी", "मामा जी", "ट्यूशन वाले सर"],
    bodies=["मैं आज देर से आऊँगा", "कल की क्लास रद्द है", "मैंने होमवर्क पूरा कर लिया है",
            "कृपया नोट्स भेज दीजिए", "फीस जमा हो गई है", "मैं घर आ चुका हूँ", "टेस्ट सोमवार को है",
            "प्रोजेक्ट के लिए एक दिन और चाहिए", "रिज़ल्ट आ गया है", "मैं कल किताबें ले आऊँगा"],
    subjects=["विज्ञान प्रोजेक्ट", "कल की परीक्षा", "स्कूल ट्रिप", "फीस की रसीद", "अभिभावक बैठक",
              "छुट्टी", "गणित होमवर्क", "दाखिला फॉर्म"],
)
HL = dict(
    names=["Rahul", "Seema", "Ankit", "Pooja", "Vikas", "Sharma ji", "Gupta sir", "Meera", "Aarav",
           "Kavita", "Suresh", "Anita"],
    rels=["teacher", "principal", "coach", "bhaiya", "didi", "chacha", "mama ji", "tuition sir"],
    bodies=["main aaj late aaunga", "kal ki class cancel hai", "maine homework kar liya",
            "notes bhej dena please", "fees jama ho gayi", "main ghar pahunch gaya", "test somvar ko hai",
            "project ke liye ek din aur chahiye", "result aa gaya hai", "main kal books le aaunga"],
    subjects=["science project", "kal ka test", "school trip", "fees ki receipt", "PTM", "chhutti",
              "maths homework", "admission form"],
)
DOMAINS = ["gmail.com", "yahoo.in", "school.edu.in", "outlook.com", "rediffmail.com"]
LATIN_FOR = {"राहुल": "rahul", "सीमा": "seema", "अंकित": "ankit", "पूजा": "pooja", "विकास": "vikas",
             "शर्मा जी": "sharma", "गुप्ता सर": "gupta", "मीरा": "meera", "आरव": "aarav", "कविता": "kavita",
             "सुरेश": "suresh", "अनीता": "anita"}


def address(rng: random.Random, name: str) -> str:
    base = LATIN_FOR.get(name, name).lower().replace(" ", "")
    base = re.sub(r"[^a-z]", "", base) or "student"
    sep = rng.choice(["", ".", "_"])
    tail = rng.choice(["", str(rng.randint(1, 99)), str(rng.randint(2000, 2012))])
    return f"{base}{sep}{tail}@{rng.choice(DOMAINS)}".replace(f"{sep}@", "@")


# Email templates: (template, args). Placeholders {name} {rel} {addr} {body} {subj}; args name the
# placeholder each argument copies (contact / address / subject / text).
EMAIL_T = {
    "en": [
        ("email {name} that {body}", dict(contact="name", text="body")),
        ("send an email to {name} about {subj}", dict(contact="name", subject="subj")),
        ("write a mail to {addr} saying {body}", dict(address="addr", text="body")),
        ("I have a new email id {addr}, send a mail there about {subj}", dict(address="addr", subject="subj")),
        ("drop a quick email to {rel} about {subj}", dict(contact="rel", subject="subj")),
        ("compose an email to {addr} with the subject {subj} and say {body}", dict(address="addr", subject="subj", text="body")),
        ("save the new address {addr} and email them that {body}", dict(address="addr", text="body")),
        ("send {name} an email", dict(contact="name")),
        ("shoot an email to {rel} saying {body}", dict(contact="rel", text="body")),
        ("email {addr}", dict(address="addr")),
        ("mail {addr} regarding {subj}", dict(address="addr", subject="subj")),
        ("please write to {name} by email that {body}", dict(contact="name", text="body")),
        ("my friend's new mail is {addr}, write to it that {body}", dict(address="addr", text="body")),
        ("can you email {rel} about {subj}", dict(contact="rel", subject="subj")),
    ],
    "hi": [
        ("{name} को ईमेल भेजो कि {body}", dict(contact="name", text="body")),
        ("{name} को {subj} के बारे में ईमेल लिखो", dict(contact="name", subject="subj")),
        ("{addr} पर ईमेल कर दो कि {body}", dict(address="addr", text="body")),
        ("यह नया ईमेल पता है {addr}, इस पर {subj} के बारे में मेल भेज दो", dict(address="addr", subject="subj")),
        ("{rel} को मेल कर दो कि {body}", dict(contact="rel", text="body")),
        ("{addr} को एक ईमेल भेजो, विषय {subj}", dict(address="addr", subject="subj")),
        ("{name} को ईमेल करके बता दो कि {body}", dict(contact="name", text="body")),
        ("नई आईडी {addr} सेव करो और उस पर मेल भेजो कि {body}", dict(address="addr", text="body")),
        ("{name} को मेल भेज दो", dict(contact="name")),
        ("{rel} को {subj} वाला ईमेल भेजना है", dict(contact="rel", subject="subj")),
        ("{addr} पर मेल लिखो", dict(address="addr")),
        ("ज़रा {name} को ईमेल पर लिख दो कि {body}", dict(contact="name", text="body")),
        ("{rel} को ईमेल कर दो", dict(contact="rel")),
    ],
    "hi-latn": [
        ("{name} ko email karo ki {body}", dict(contact="name", text="body")),
        ("{name} ko {subj} ke baare mein mail kar do", dict(contact="name", subject="subj")),
        ("{addr} pe mail bhej do ki {body}", dict(address="addr", text="body")),
        ("naya email id hai {addr}, ispe {subj} ke baare mein mail bhejo", dict(address="addr", subject="subj")),
        ("{rel} ko ek email likh do ki {body}", dict(contact="rel", text="body")),
        ("{addr} par email kar do, subject {subj}", dict(address="addr", subject="subj")),
        ("{name} ko mail kar do", dict(contact="name")),
        ("ye naya address save karo {addr} aur usko mail karo ki {body}", dict(address="addr", text="body")),
        ("{rel} ko email bhejo {subj} ke liye", dict(contact="rel", subject="subj")),
        ("zara {name} ko mail pe bata do ki {body}", dict(contact="name", text="body")),
        ("{addr} ko ek mail bhejna hai", dict(address="addr")),
        ("{rel} ko email kar do please", dict(contact="rel")),
    ],
}

# Reminder events (nouns that read well in every template of their language).
EVENTS = {
    "en": {"game": ["the cricket match", "my chess game", "the football match", "the badminton match",
                    "the kabaddi match", "the IPL match", "the ludo game with cousins"],
           "study": ["my maths homework", "the science revision", "the English test", "tuition class",
                     "the Hindi essay", "history chapter reading"],
           "medicine": ["my evening medicine", "the cough syrup dose", "my vitamin tablet"],
           "festival": ["Diwali shopping", "the Holi party", "Chhath puja", "Raksha Bandhan", "the Eid dinner"]},
    "hi": {"game": ["क्रिकेट मैच", "शतरंज प्रतियोगिता", "फुटबॉल मैच", "बैडमिंटन मैच", "कबड्डी मैच",
                    "आईपीएल मैच", "लूडो गेम"],
           "study": ["गणित की कक्षा", "विज्ञान की पढ़ाई", "अंग्रेज़ी की परीक्षा", "ट्यूशन क्लास",
                     "हिंदी की कॉपी", "इतिहास की तैयारी"],
           "medicine": ["दवाई", "खांसी की दवा", "विटामिन की गोली"],
           "festival": ["दिवाली पूजा", "होली मिलन", "छठ पूजा", "रक्षाबंधन", "ईद की दावत"]},
    "hi-latn": {"game": ["cricket match", "chess competition", "football match", "badminton match",
                         "kabaddi match", "IPL match", "ludo game"],
                "study": ["maths ki class", "science ki padhai", "english ka test", "tuition class",
                          "hindi ki copy", "history ki taiyari"],
                "medicine": ["dawai", "khansi ki dawa", "vitamin ki goli"],
                "festival": ["Diwali puja", "Holi milan", "Chhath puja", "Rakhi", "Eid ki dawat"]},
}
# (span, hh:mm) and date spans; checked against the phone's own reading below.
TIMES = {
    "en": [("6 pm", "18:00"), ("7:30 am", "07:30"), ("5 pm", "17:00"), ("8:15 pm", "20:15"),
           ("4 pm", "16:00"), ("6:45 am", "06:45"), ("9 pm", "21:00"), ("11 am", "11:00")],
    "hi": [("शाम 6 बजे", "18:00"), ("सुबह 7 बजे", "07:00"), ("रात 8:30 बजे", "20:30"), ("दोपहर 2 बजे", "14:00"),
           ("शाम 5 बजे", "17:00"), ("सुबह 6:45 बजे", "06:45"), ("रात 9 बजे", "21:00"), ("शाम 4:15 बजे", "16:15")],
    "hi-latn": [("shaam 6 baje", "18:00"), ("subah 7 baje", "07:00"), ("raat 8:30 baje", "20:30"),
                ("dopahar 3 baje", "15:00"), ("shaam 5 baje", "17:00"), ("subah 6:45 baje", "06:45"),
                ("raat 9 baje", "21:00"), ("shaam 4:15 baje", "16:15")],
}
DATES = {"en": [("tomorrow", True), ("this Saturday", False), ("next Monday", False)],
         "hi": [("कल", True), ("रविवार को", False), ("परसों", False)],
         "hi-latn": [("kal", True), ("sunday ko", False), ("parson", False)]}
# Reminder templates: which of {time} {date} they need; args copy ev/time/date.
REM_T = {
    "en": [
        ("set a notification for {ev} at {time}", "t"),
        ("notify me about {ev} at {time} {date}", "td"),
        ("remind me of {ev} {date}", "d"),
        ("give me an alert for {ev} at {time}", "t"),
        ("put a reminder for {ev}", ""),
        ("I don't want to miss {ev}, remind me at {time}", "t"),
        ("ping me at {time} for {ev}", "t"),
        ("can you remind me about {ev} {date} at {time}", "dt"),
        ("add a notification for {ev}", ""),
        ("send me a reminder notification for {ev} at {time} {date}", "td"),
    ],
    "hi": [
        ("{time} {ev} की सूचना दे देना", "t"),
        ("{date} {ev} का रिमाइंडर लगा दो", "d"),
        ("{ev} की अधिसूचना {time} चाहिए", "t"),
        ("मुझे {date} {time} {ev} याद दिला देना", "dt"),
        ("{ev} का नोटिफिकेशन {time} लगा दो", "t"),
        ("{ev} भूलना नहीं है, {time} याद दिलाना", "t"),
        ("{date} {ev} है, मुझे सूचना दे देना", "d"),
        ("{time} पर {ev} के लिए रिमाइंडर सेट करो", "t"),
        ("{ev} का रिमाइंडर लगा दो", ""),
        ("{ev} के लिए नोटिफिकेशन लगा देना", ""),
        ("{date} {time} {ev} की अधिसूचना भेज देना", "dt"),
    ],
    "hi-latn": [
        ("{ev} ki notification laga do {time}", "t"),
        ("{time} {ev} yaad dila dena", "t"),
        ("{date} {ev} hai, reminder laga do", "d"),
        ("{ev} ke liye {time} ka alert laga do", "t"),
        ("mujhe {date} {time} {ev} ke baare mein yaad dilana", "dt"),
        ("{ev} ka reminder set kar do", ""),
        ("{time} {ev} ka notification bhej dena", "t"),
        ("{ev} ki notification laga do", ""),
        ("{date} {time} {ev} ka reminder chahiye", "dt"),
        ("{ev} bhoolna nahi hai, {time} yaad dila dena", "t"),
    ],
}

# Calculator: (template, op, phone_computes_expected). Number placeholders {a} {b}.
CALC_T = {
    "en": [
        ("what's the total of {a} and {b}", "+"), ("{a} plus {b}, how much is that", "+"),
        ("tell me the sum of {a} and {b}", "+"), ("what is the difference between {a} and {b}", "-"),
        ("{a} minus {b}", "-"), ("find the product of {a} and {b}", "*"), ("{a} times {b} please", "*"),
        ("how much is {a} divided by {b}", "/"), ("work out {a} multiplied by {b}", "*"),
        ("add {a} and {b}", "+"), ("subtract {b} from {a}", "-"), ("multiply {a} by {b}", "*"),
        ("divide {a} by {b}", "/"),
    ],
    "hi": [
        ("{a} जमा {b} कितना होता है", "+"), ("{a} घटा {b} कितना है", "-"), ("{a} गुणा {b} बताओ", "*"),
        ("{a} भाग {b} कितना होगा", "/"), ("ज़रा {a} गुणा {b} कर दो", "*"), ("{a} जमा {b} बताओ", "+"),
        ("{a} और {b} का जोड़ बताओ", "+"), ("{a} में से {b} घटाओ", "-"), ("{a} को {b} से गुणा करो", "*"),
        ("{a} को {b} से भाग दो", "/"),
    ],
    "hi-latn": [
        ("{a} plus {b} kitna hota hai", "+"), ("{a} minus {b} batao", "-"), ("{a} guna {b} kitna hai", "*"),
        ("{a} divided by {b} kitna aayega", "/"), ("{a} times {b} kitna hai", "*"),
        ("{a} aur {b} jod do", "+"), ("{a} me se {b} ghatao", "-"), ("{a} ko {b} se guna karo", "*"),
        ("{a} aur {b} ka total batao", "+"),
    ],
}
EN_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}
HI_WORDS = {1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच", 6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस",
            11: "ग्यारह", 12: "बारह", 15: "पंद्रह", 20: "बीस", 25: "पच्चीस", 30: "तीस", 40: "चालीस",
            45: "पैंतालीस", 50: "पचास", 100: "सौ"}


def en_words(n: int) -> str:
    if n < 20:
        return EN_UNITS[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_UNITS[n % 10])
    h, r = divmod(n, 100)
    return EN_UNITS[h] + " hundred" + ("" if r == 0 else " " + en_words(r))


def show(n: int, lang: str, rng: random.Random) -> str:
    if lang == "en" and rng.random() < 0.5:
        return en_words(n)
    if lang == "hi" and n in HI_WORDS and rng.random() < 0.5:
        return HI_WORDS[n]
    if lang == "hi-latn" and n < 100 and rng.random() < 0.2:
        return en_words(n)
    return str(n)


def fmt(v: float) -> str:
    return str(int(v)) if v == int(v) else f"{v:.2f}".rstrip("0").rstrip(".")


def operands(op: str, rng: random.Random) -> tuple[int, int, float]:
    if op == "/":
        b = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25])
        a = b * rng.randint(2, 40)
        return a, b, a / b
    a, b = rng.randint(2, 999), rng.randint(2, 999)
    if op == "*":
        a, b = rng.randint(2, 99), rng.randint(2, 60)
    if op == "-" and b > a:
        a, b = b, a
    return a, b, {"+": a + b, "-": a - b, "*": a * b}[op]


# Contrast: really unsupported (no offline tool). Kinds as in toolcall_train / v10's planner (ONLINE).
UNSUP = {
    "en": ["let's play a round of {g} together", "pay {amt} rupees to {name} on UPI", "book a cab to the {place}",
           "order a {food} from the nearby restaurant", "send me live score updates of the {m}",
           "what's the weather like in {city} right now", "play some {music} songs", "turn on the bedroom AC",
           "post my exam result on Instagram", "read out my latest emails", "open my inbox and show the unread mails",
           "dim the hall lights", "notify me whenever there is breaking news", "start the {g} game on the phone"],
    "hi": ["आओ मेरे साथ {g} की एक बाज़ी खेलो", "{name} को यूपीआई से {amt} रुपये भेजो", "{place} के लिए कैब बुक करो",
           "पास के होटल से {food} मँगवा दो", "{m} का लाइव स्कोर भेजते रहना", "{city} का अभी का मौसम बताओ",
           "कुछ {music} गाने चलाओ", "कमरे का एसी चालू करो", "मेरा रिज़ल्ट फेसबुक पर पोस्ट कर दो",
           "मेरे नए ईमेल पढ़कर सुनाओ", "इनबॉक्स खोलकर बिना पढ़े मेल दिखाओ", "हॉल की लाइट धीमी कर दो",
           "हर ताज़ा खबर की सूचना देते रहना", "फ़ोन पर {g} का गेम शुरू करो"],
    "hi-latn": ["chalo {g} khelte hain", "{name} ko UPI se {amt} rupaye bhejo", "{place} ke liye cab book karo",
                "paas ke hotel se {food} mangwa do", "{m} ka live score bhejte rehna", "{city} mein abhi mausam kaisa hai",
                "kuch {music} gaane chalao", "kamre ka AC on karo", "mera result Instagram pe post kar do",
                "mere naye email padh ke sunao", "inbox khol ke unread mail dikhao", "hall ki light dheemi kar do",
                "har breaking news ki notification dete rehna", "phone pe {g} ka game start karo"],
}
UNSUP_FILL = {
    "en": dict(g=["chess", "ludo", "carrom", "snakes and ladders"], name=["Riya", "Kabir", "Meera"],
               amt=["200", "350", "1000"], place=["railway station", "airport", "bus stand"],
               food=["pizza", "veg biryani", "masala dosa"], m=["cricket match", "football match", "IPL match"],
               city=["Patna", "Gaya", "Delhi"], music=["old Hindi", "Bhojpuri", "Punjabi"]),
    "hi": dict(g=["शतरंज", "लूडो", "कैरम", "साँप-सीढ़ी"], name=["सीमा", "विकास", "मीरा"],
               amt=["200", "350", "1000"], place=["रेलवे स्टेशन", "एयरपोर्ट", "बस अड्डे"],
               food=["पिज़्ज़ा", "बिरयानी", "मसाला डोसा"], m=["क्रिकेट मैच", "फुटबॉल मैच", "आईपीएल मैच"],
               city=["पटना", "गया", "दिल्ली"], music=["पुराने हिंदी", "भोजपुरी", "पंजाबी"]),
    "hi-latn": dict(g=["chess", "ludo", "carrom", "saanp seedhi"], name=["Seema", "Vikas", "Meera"],
                    amt=["200", "350", "1000"], place=["railway station", "airport", "bus stand"],
                    food=["pizza", "biryani", "masala dosa"], m=["cricket match", "football match", "IPL match"],
                    city=["Patna", "Gaya", "Delhi"], music=["purane Hindi", "Bhojpuri", "Punjabi"]),
}
# Contrast: calculate, then save or send the result (two tool steps, then done).
CALC_THEN = {
    "en": [("work out {a} times {b} and keep the answer in my notes", "*", "note"),
           ("what is {a} plus {b}, then text the result to {name}", "+", "sms:name"),
           ("{a} minus {b}, and put the answer in a note", "-", "note")],
    "hi": [("{a} गुणा {b} कितना है, जवाब नोट में लिख लो", "*", "note"),
           ("{a} जमा {b} करके नतीजा {name} को मैसेज कर दो", "+", "sms:name"),
           ("{a} घटा {b} कितना होता है, उसे नोट में सेव कर दो", "-", "note")],
    "hi-latn": [("{a} guna {b} karke answer note mein save kar do", "*", "note"),
                ("{a} plus {b} kitna hai, result {name} ko message kar do", "+", "sms:name"),
                ("{a} minus {b} karo aur jawab note mein likh lo", "-", "note")],
}
SMS_NAMES = {"en": ["Riya", "Arjun", "Sana", "Dev"], "hi": ["राहुल", "सीमा", "पूजा", "आरव"],
             "hi-latn": ["Rahul", "Seema", "Pooja", "Aarav"]}

# ------------------------------------------------------------------ rows


def call_text(tool: str, args: dict) -> str:
    return tool if not args else f"{tool} {json.dumps(args, ensure_ascii=False)}"


def trace(msg: str, lang: str, src: str, calls: list[tuple[str, dict]], stop_after_first: bool = False) -> list[dict]:
    """The rows of one trace: each call, then `done`, with the phone's own result lines."""
    rows, q, ncalc, results = [], TOOL_Q + msg, 0, []
    for i, (tool, args) in enumerate(calls):
        for v in args.values():
            assert v in msg or v in results, (v, msg)    # every argument is a span of the message or a result
        rows.append(dict(question=q, answer=call_text(tool, args), lang=lang, src=src, tool=tool, step=i + 1, message=msg))
        if stop_after_first or tool in ("send_email", "unsupported"):
            return rows
        res = M.step_result(tool, args, msg, k=ncalc)
        assert res is not None, (tool, args, msg)
        ncalc += tool == "calculator"
        results.append(res)
        q += f"\nनतीजा {i + 1}: {tool} = {res}"
    rows.append(dict(question=q, answer="done", lang=lang, src=src, tool="done", step=len(calls) + 1, message=msg))
    return rows


def lang_pool(lang):
    return {"en": EN, "hi": HI, "hi-latn": HL}[lang]


def gen_email(rng, lang, n):
    out, seen = [], set()
    W, T = lang_pool(lang), EMAIL_T[lang]
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        ti = rng.randrange(len(T))
        tpl, amap = T[ti]
        name = rng.choice(W["names"])
        fill = dict(name=name, rel=rng.choice(W["rels"]), addr=address(rng, name if lang != "hi" else rng.choice(list(LATIN_FOR))),
                    body=rng.choice(W["bodies"]), subj=rng.choice(W["subjects"]))
        msg = tpl.format(**fill)
        if msg in seen:
            continue
        seen.add(msg)
        args = {k: fill[v] for k, v in amap.items()}
        out.append((msg, f"toolkit13-email-{lang}-t{ti}", [("send_email", args)], False))
    return out


def gen_reminder(rng, lang, n):
    out, seen = [], set()
    T, tries = REM_T[lang], 0
    while len(out) < n and tries < n * 50:
        tries += 1
        ti = rng.randrange(len(T))
        tpl, need = T[ti]
        cat = rng.choice(list(EVENTS[lang]))
        ev = rng.choice(EVENTS[lang][cat])
        if cat == "medicine" and re.search(r"\{ev\} (है|hai),", tpl):   # "कल दवाई है" does not read well
            continue
        (tspan, hhmm), (dspan, tomorrow) = rng.choice(TIMES[lang]), rng.choice(DATES[lang])
        msg = tpl.format(ev=ev, time=tspan, date=dspan)
        msg = msg[0].upper() + msg[1:] if lang == "en" and rng.random() < 0.3 else msg
        if msg in seen:
            continue
        seen.add(msg)
        args = {"text": re.sub(r"^(the|my) ", "", ev)}  # the article stays out of the span
        if "t" in need:
            args["time"] = tspan
        if "d" in need:
            args["date"] = dspan
        res = M.step_result("set_reminder", args, msg)
        want = "reminder saved" + ((" " + hhmm + (" tomorrow" if tomorrow and "d" in need else "")) if "t" in need else "")
        assert res == want, (msg, args, res, want)      # the phone reads the time as meant
        out.append((msg, f"toolkit13-reminder-{cat}-{lang}-t{ti}", [("set_reminder", args)], False))
    return out


def gen_calc(rng, lang, n):
    out, seen, T, tries, nophone = [], set(), CALC_T[lang], 0, 0
    while len(out) < n and tries < n * 80:
        tries += 1
        ti = rng.randrange(len(T))
        tpl, op = T[ti]
        a, b, v = operands(op, rng)
        msg = tpl.format(a=show(a, lang, rng), b=show(b, lang, rng))
        if msg in seen:
            continue
        got = M.step_result("calculator", {}, msg)
        if got is None:
            if nophone >= n // 6:                        # wordings the phone cannot compute: step 1 only, capped
                continue
            nophone += 1
            seen.add(msg)
            out.append((msg, f"toolkit13-calc-nophone-{lang}-t{ti}", [("calculator", {})], True))
            continue
        if got != fmt(v):                                # the phone read other numbers ("twenty three and" -> 20 3)
            continue
        seen.add(msg)
        out.append((msg, f"toolkit13-calc-{lang}-t{ti}", [("calculator", {})], False))
    return out


def gen_unsup(rng, lang, n):
    out, seen, tries = [], set(), 0
    T, F = UNSUP[lang], UNSUP_FILL[lang]
    while len(out) < n and tries < n * 50:
        tries += 1
        ti = rng.randrange(len(T))
        msg = T[ti].format(**{k: rng.choice(v) for k, v in F.items()})
        if msg in seen:
            continue
        seen.add(msg)
        out.append((msg, f"toolkit13-unsupported-{lang}-t{ti}", [("unsupported", {})], False))
    return out


def gen_calc_then(rng, lang, n):
    out, seen, tries = [], set(), 0
    while len(out) < n and tries < n * 80:
        tries += 1
        ti = rng.randrange(len(CALC_THEN[lang]))
        tpl, op, then = CALC_THEN[lang][ti]
        a, b, v = operands(op, rng)
        name = rng.choice(SMS_NAMES[lang])
        msg = tpl.format(a=a, b=b, name=name)
        if msg in seen:
            continue
        got = M.step_result("calculator", {}, msg)
        if got != fmt(v):
            continue
        seen.add(msg)
        second = ("add_note", {"text": got}) if then == "note" else ("send_sms", {"contact": name, "text": got})
        out.append((msg, f"toolkit13-calc_then-{lang}-t{ti}", [("calculator", {}), second], False))
    return out


# ------------------------------------------------------------------ leak check
def norm(s: str) -> str:
    # punctuation and symbols -> space; Devanagari vowel signs (category M) are kept ("\w" drops them)
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s.lower())
    return re.sub(r"\s+", " ", s).strip()


def eval_messages() -> list[str]:
    files = sorted({f for g in EVAL_GLOBS for f in glob.glob(str(ROOT / g), recursive=True) if Path(f).is_file()})
    msgs = set()
    for f in files:
        try:
            lines = open(f, encoding="utf-8").read().splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            vals = r.values() if isinstance(r, dict) else []
            for v in vals:
                if not isinstance(v, str) or len(v) < 6 or re.search(r"\.(jpg|png|wav|flac|mp3)$", v):
                    continue
                for part in v.split("\n"):
                    if part.startswith("नतीजा "):
                        continue
                    part = re.sub(r"^(फ़ोन टूल कॉल|यह किस काम का आदेश है\?)[:\s]*", "", part)
                    if len(part) >= 6:
                        msgs.add(part)
    return sorted(msgs), files


def lev_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != b[j - 1]))
        prev = cur
    return 1 - prev[lb] / max(la, lb)


def leak_check(messages: list[str]) -> dict:
    ev, files = eval_messages()
    evn = [norm(e) for e in ev]
    grams = set()
    for e in evn:
        w = e.split()
        grams.update(tuple(w[i:i + 6]) for i in range(len(w) - 5))
    by_len = collections.defaultdict(list)
    for e in set(evn):
        if len(e) <= 400:
            by_len[len(e)].append((e, collections.Counter(e)))
    hits, max_sim = [], (0.0, "", "")
    evset = set(evn)
    for m in messages:
        n = norm(m)
        if n in evset:
            hits.append(("exact", m, n))
            continue
        w = n.split()
        g = [tuple(w[i:i + 6]) for i in range(len(w) - 5)]
        shared = [x for x in g if x in grams]
        if shared:
            hits.append(("6gram", m, " ".join(shared[0])))
        cn, L = collections.Counter(n), len(n)
        for l2 in range(int(L * 0.8), int(L / 0.8) + 2):
            for e, ce in by_len.get(l2, ()):
                # sim > 0.8 needs at least that much common character mass
                common = sum((cn & ce).values())
                if common < 0.8 * max(L, l2):
                    continue
                s = lev_sim(n, e)
                if s > max_sim[0]:
                    max_sim = (s, m, e)
                if s > 0.8:
                    hits.append((f"edit{s:.2f}", m, e))
    return dict(files=[str(Path(f).relative_to(ROOT)) for f in files], n_eval=len(ev), hits=hits,
                max_sim=max_sim)


# ------------------------------------------------------------------ main
PLAN = {  # traces per language
    "email": 150, "reminder": 95, "calc": 85, "unsupported": 36, "calc_then": 18,
}
GEN = {"email": gen_email, "reminder": gen_reminder, "calc": gen_calc, "unsupported": gen_unsup,
       "calc_then": gen_calc_then}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/omni/multistep_toolkit_v13.jsonl"))
    ap.add_argument("--no-leak-check", action="store_true", help="debug only; the build is not valid without it")
    a = ap.parse_args()
    rng = random.Random(SEED)
    rows, traces = [], collections.Counter()
    for kind, n in PLAN.items():
        for lang in ("en", "hi", "hi-latn"):
            for msg, src, calls, first_only in GEN[kind](rng, lang, n):
                rows += trace(msg, lang, src + f"|s{SEED}", calls, stop_after_first=first_only)
                traces[(kind, lang)] += 1
    msgs = sorted({r["message"] for r in rows})
    if not a.no_leak_check:
        lc = leak_check(msgs)
        print(f"leak check: {len(msgs)} messages vs {lc['n_eval']} eval/test strings from {len(lc['files'])} files; "
              f"max edit similarity {lc['max_sim'][0]:.3f} ({lc['max_sim'][1]!r} ~ {lc['max_sim'][2]!r})")
        if lc["hits"]:
            for h in lc["hits"][:40]:
                print("  LEAK", h)
            sys.exit(f"build failed: {len(lc['hits'])} leak hits")
        print("leak check: 0 hits")
    random.Random(SEED + 1).shuffle(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows, {sum(traces.values())} traces, {len(msgs)} unique messages -> {a.out}")
    for (kind, lang), c in sorted(traces.items()):
        nr = sum(1 for r in rows if r["src"].startswith(f"toolkit13-{kind}-") and r["lang"] == lang) if kind != "calc" else \
            sum(1 for r in rows if r["src"].startswith("toolkit13-calc-") and r["lang"] == lang)
        print(f"  {kind:12s} {lang:8s} traces {c:4d} rows {nr:4d}")
    print("by answer tool:", dict(collections.Counter(r["tool"] for r in rows)))
    print("by lang:", dict(collections.Counter(r["lang"] for r in rows)))


if __name__ == "__main__":
    main()
