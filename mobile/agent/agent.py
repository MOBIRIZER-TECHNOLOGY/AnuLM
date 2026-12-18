"""The phone agent's planner, reference implementation (Agent.kt is the port; the app's self-test
replays this file's golden plans, as Knowledge.kt does for knowledge.py).

A message -> a plan: a list of steps, each a tool call {"tool", "args"} or an answer. Nothing here
acts. The app shows the plan and runs each step through Android's own screens (dialler, SMS,
clock, calendar) so the person makes the final tap; only harmless local steps run directly.

How a step's tool is chosen, in order:
  1. Safety first: a question the knowledge pack marks as a checked safety card is answered, never
     routed to a tool (an OTP-on-a-call question must not become "send a message").
  2. Rules: explicit, high-precision patterns (a timer, "call 98...", "text 98...", "make a note").
  3. The model: it writes one of its 60 trained MASSIVE intent labels after the trained prompt
     ("यह किस काम का आदेश है?"), decoding constrained to valid label names (a few steps), and the label
     maps to a tool. Labels with no offline tool (weather, taxi, music) become "unsupported".
  4. Anything else is a question for the answer path (knowledge pack, calculator, model).
Arguments always come from rules (times, durations, numbers, message text): the model was never
trained to write them, and a wrong phone number must not come from a guess.

A message with two commands ("set an alarm for 6 and remind me at 9") is split on and/और/then and
each part planned; "it"/"that"/"इसे" in a later part refers to the earlier part's result.

    python mobile/agent/agent.py            # plan commands.jsonl with the model (PC), score it
"""

from __future__ import annotations

import json
import ast
import math
import operator
import re
from pathlib import Path

import memory as MEM          # noqa: E402  (same folder; contacts, facts and past chats)
import notes_search as NS     # noqa: E402  (same folder; the search of saved notes)

HERE = Path(__file__).resolve().parent

# Tool registry: what the app can do offline. "confirm": shown as a card the person taps.
TOOLS = {
    "set_alarm":    {"args": ["time"], "confirm": True, "desc": "Set an alarm in the phone's clock app"},
    "set_timer":    {"args": ["seconds"], "confirm": True, "desc": "Start a countdown timer"},
    "set_reminder": {"args": ["text", "when"], "confirm": True, "desc": "Add a calendar reminder"},
    "call":         {"args": ["number"], "confirm": True, "desc": "Open the dialler with a number"},
    "send_sms":     {"args": ["number", "text"], "confirm": True, "desc": "Open SMS with a drafted message"},
    "send_email":   {"args": ["to", "subject", "text"], "confirm": True, "desc": "Open the mail app with a draft"},
    "flashlight":   {"args": ["on"], "confirm": False, "desc": "Turn the torch on or off"},
    "volume":       {"args": ["direction"], "confirm": False, "desc": "Volume up, down or mute"},
    "datetime":     {"args": [], "confirm": False, "desc": "Tell the time and date"},
    "calculator":   {"args": ["expr"], "confirm": False, "desc": "Exact arithmetic"},
    "add_note":     {"args": ["text"], "confirm": False, "desc": "Save a note on this phone"},
    "show_notes":   {"args": [], "confirm": False, "desc": "Show saved notes, or those that match a query"},
    "save_contact": {"args": ["name", "number"], "confirm": False, "desc": "Keep a name and number on this phone"},
    "search_chats": {"args": [], "confirm": False, "desc": "Find past questions in the saved chats"},
}

# The model's MASSIVE labels -> tools. Others: answer (questions, chat) or unsupported (needs internet).
LABEL_TOOL = {
    "alarm_set": "set_alarm", "alarm_query": "set_alarm", "calendar_set": "set_reminder",
    "datetime_query": "datetime", "qa_maths": "calculator", "lists_createoradd": "add_note",
    "lists_query": "show_notes", "audio_volume_up": "volume", "audio_volume_down": "volume",
    "audio_volume_mute": "volume", "audio_volume_other": "volume", "iot_hue_lighton": "flashlight",
    "iot_hue_lightoff": "flashlight", "iot_hue_lightup": "flashlight", "iot_hue_lightdim": "flashlight",
    "iot_hue_lightchange": "flashlight", "iot_wemo_on": "flashlight", "iot_wemo_off": "flashlight",
    "email_sendemail": "send_sms", "social_post": "send_sms", "email_querycontact": "call",
    "email_addcontact": "call",
}
ANSWER_PREFIX = ("qa_", "general_", "cooking_", "news_", "music_query", "recommendation_", "datetime_convert")
INTENT_PROMPT = "प्रश्न: यह किस काम का आदेश है? {m}\nउत्तर:"

# Well-known Indian numbers, for "call the police" (also in the knowledge pack's safety cards).
HELPLINES = {"police": "112", "पुलिस": "112", "ambulance": "108", "एम्बुलेंस": "108", "एंबुलेंस": "108",
             "fire": "101", "दमकल": "101", "cyber": "1930", "साइबर": "1930", "women": "181", "महिला": "181",
             "child": "1098", "emergency": "112", "आपातकाल": "112"}

NUM = r"(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}"
LEAD = r"^\s*(?:(?:please|pls|hey anulm|anulm|can you|could you|will you)[\s,]+)*"   # start of a command
TOLL = r"1800[\s-]?\d{3}[\s-]?\d{4}"       # toll-free helplines: 1800-180-1551
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
            "half": 0.5, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "सात": 7,
            "आठ": 8, "नौ": 9, "दस": 10, "आधा": 0.5}

# ------------------------------------------------------------------ spoken numbers
# Speech comes out as words: "six thirty", "nine eight seven six…", "fifteen percent of two thousand
# four hundred", "साढ़े छह". spoken() turns them into digits for the argument finders below; the text
# a person reads back (a message, a note) is still taken from their own words.
EN_UNITS = {"zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
            "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
           "eighty": 80, "ninety": 90}
EN_SCALE = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "lac": 100000,
            "crore": 10000000, "crores": 10000000}
HI_NUM = {"शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "छे": 6,
          "सात": 7, "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "पंद्रह": 15, "बीस": 20,
          "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पैंतालीस": 45, "पचास": 50, "सौ": 100, "हजार": 1000,
          "हज़ार": 1000, "लाख": 100000}
REPEAT = {"double": 2, "triple": 3}
HI_FRAC = {"साढ़े": (0, 30), "साढे": (0, 30), "सवा": (0, 15), "पौने": (-1, 45)}


def _digit(w: str) -> str | None:
    """One spoken or written digit, for phone numbers read out digit by digit."""
    if len(w) == 1 and w.isdigit():
        return w
    v = EN_UNITS.get(w, HI_NUM.get(w))
    return str(v) if v is not None and v < 10 else None


def _value(ws: list[str]) -> int | None:
    """'two thousand four hundred' -> 2400, 'forty five' -> 45; None if not one number."""
    total, cur, last = 0, 0, None
    for w in ws:
        if w == "and":
            continue
        if w.isdigit():
            if last is not None:
                return None
            cur, last = int(w), "n"
        elif w in EN_UNITS and w not in ("o", "oh") or w in HI_NUM and HI_NUM[w] < 100:
            v = EN_UNITS.get(w, HI_NUM.get(w))
            if last in ("u", "n") or (last == "t" and (v >= 10 or cur % 10)):
                return None
            cur, last = cur + v, "u"
        elif w in EN_TENS:
            if last in ("u", "t", "n"):
                return None
            cur, last = cur + EN_TENS[w], "t"
        elif w in EN_SCALE or w in ("सौ", "हजार", "हज़ार", "लाख"):
            k = EN_SCALE.get(w) or HI_NUM[w]
            cur = (cur or 1) * k
            if k >= 1000:
                total, cur = total + cur, 0
            last = "s"
        else:
            return None
    return total + cur


def _is_num_word(w: str) -> bool:
    return (w.isdigit() and len(w) <= 4) or w in EN_UNITS or w in EN_TENS or w in EN_SCALE or w in HI_NUM \
        or w in REPEAT or w == "and"


def _run(ws: list[str]) -> list[str]:
    """A run of number words -> what to write instead."""
    while ws and ws[-1] == "and":
        ws = ws[:-1]
    if ws == ["दो"]:                          # "लगा दो": the verb "give", not two
        return ws
    # Read out digit by digit ("nine eight seven…", "double five"): three or more digits.
    digits, ok, i = "", True, 0
    while i < len(ws):
        w = ws[i]
        if w in REPEAT and i + 1 < len(ws) and _digit(ws[i + 1]) is not None:
            digits += _digit(ws[i + 1]) * REPEAT[w]
            i += 2
            continue
        d = _digit(w)
        if d is None:
            ok = False
            break
        digits += d
        i += 1
    if ok and len(digits) >= 3 and len(ws) >= 3:
        return [digits]
    ws = [w for w in ws if w not in ("o", "oh", "double", "triple")] or ws
    if all(w.isdigit() for w in ws):
        return ws
    # A clock time: "six thirty", "seven forty five", "eleven fifteen".
    for cut in range(1, len(ws)):
        h, m = _value(ws[:cut]), _value(ws[cut:])
        if h is not None and m is not None and 1 <= h <= 12 and 10 <= m <= 59 and not ws[cut].isdigit() \
                and ws[cut] not in EN_SCALE and len(ws[:cut]) == 1:
            return [f"{h}:{m:02d}"]
    v = _value(ws)
    if v is not None:
        return [str(v)]
    out = []                                  # not one number: each word on its own
    for w in ws:
        v = _value([w])
        out.append(str(v) if v is not None and w != "and" else w)
    return out


def _past_to(kind: str, rel: str, h: str) -> str:
    h = int(h) if h.isdigit() else EN_UNITS[h]
    m = 15 if kind == "quarter" else 30
    if rel == "to":
        h, m = (h - 1) or 12, 60 - m
    return f"{h}:{m:02d}"


def _frac_latn(w: str, h: int) -> str:
    if w == "sawa":
        return f"{h}:15"
    if w == "paune":
        return f"{(h - 1) or 12}:45"
    return f"{h}:30"


def spoken(q: str) -> str:
    """Number words in a message -> digits, for times, durations, phone numbers and sums."""
    s = norm_digits(q)
    s = re.sub(r"\b(?:per\s*cent|percent)\b|प्रतिशत|परसेंट", " %", s, flags=re.I)
    s = re.sub(r"\bo\s*'?\s*clock\b", "o'clock", s, flags=re.I)
    s = re.sub(r"\bto morrow\b", "tomorrow", s, flags=re.I)
    s = re.sub(r"\b([ap])\s?\.?\s?m\b\.?", lambda m: m.group(1).lower() + "m", s, flags=re.I)
    s = re.sub(r"पी\.?\s?एम\.?", "pm", s)
    s = re.sub(r"ए\.?\s?एम\.?", "am", s)
    s = re.sub(r"(?<=\w)-(?=\w)", " ", s)
    for w, (dh, mi) in HI_FRAC.items():         # साढ़े छह -> 6:30, पौने आठ -> 7:45
        s = re.sub(w + r"\s+(\d{1,2}|" + "|".join(k for k, v in HI_NUM.items() if 1 <= v <= 12) + r")(?!\d)",
                   lambda m: f"{(int(m.group(1)) if m.group(1).isdigit() else HI_NUM[m.group(1)]) + dh}:{mi:02d}", s)
    s = re.sub(r"डेढ़|डेढ", "1:30", s)
    s = re.sub(r"ढाई", "2:30", s)
    # "दो बजे", "दो घंटे": two, not the verb "give" ("लगा दो").
    s = re.sub(r"(?<!\S)दो(?=\s+(?:बजे|मिनट|घंटे|घंटा|सेकंड|दिन|सौ|हजार|हज़ार|लाख|pm|am)(?![a-z]))", "2", s)
    s = re.sub(r"\bnoon\b|\bmid-?day\b", "12 pm", s, flags=re.I)
    s = re.sub(r"\bmidnight\b", "12 am", s, flags=re.I)
    clock = r"(\d{1,2}|" + "|".join(k for k, v in EN_UNITS.items() if 1 <= v <= 12) + r")"
    s = re.sub(r"\b(quarter|half)\s+(past|to)\s+" + clock + r"\b",
               lambda m: _past_to(m.group(1).lower(), m.group(2).lower(), m.group(3).lower()), s, flags=re.I)
    s = re.sub(r"\b(saa?dh?e|sawa|paune)\s+(\d{1,2})(?!\d)",          # Roman Hindi: saade 6 -> 6:30
               lambda m: _frac_latn(m.group(1).lower(), int(m.group(2))), s, flags=re.I)
    toks = re.findall(r"\S+|\s+", s)
    out, run = [], []                          # run: (index in out of first word, words)

    def flush():
        nonlocal run
        if run:
            words = [t.lower().strip(".,!?") for t in run if not t.isspace()]
            if any(not w.isdigit() for w in words if w != "and") or len([w for w in words if w != "and"]) >= 3:
                rep_ = _run(words)
            else:
                rep_ = None
            if rep_ is None:
                out.extend(run)
            else:
                trail = run[-1][len(run[-1].rstrip(".,!?")):] if not run[-1].isspace() else ""
                lead_space = []
                while run and run[-1].isspace():
                    lead_space.insert(0, run.pop())
                out.append(" ".join(rep_) + trail)
                out.extend(lead_space)
            run = []
    for t in toks:
        w = t.lower().strip(".,!?")
        if t.isspace():
            if run:
                run.append(t)
            else:
                out.append(t)
        elif w and _is_num_word(w) and not (w == "and" and not run) and not (w in ("o", "oh") and not run):
            run.append(t)
            if t != t.rstrip(".,!?") and w not in REPEAT:   # punctuation ends a run
                flush()
        else:
            flush()
            out.append(t)
    flush()
    # "eight hundred am" (a clock read as hundreds) -> 8 am
    # A clock read as hundreds: "eight hundred am" -> 8 am, "three hundred and thirty pm" -> 3:30 pm,
    # "दो सौ बजे" -> 2 बजे.
    s = re.sub(r"\b([1-9]|1[0-2])00(\s*(?:am|pm|बजे))", r"\1\2", "".join(out))
    return re.sub(r"\b([1-9]|1[0-2])([0-5]\d)(\s*(?:am|pm|बजे))", r"\1:\2\3", s)


RULES = [  # (tool, pattern) -- checked in order; only patterns that are hard to misread.
    # Matched against `fold(q)`: lower case, Devanagari digits as 0-9, the nukta dropped (फ़ोन = फोन).
    # A search of the notes first: "find my note about the timer" is not a timer (notes_search.py).
    ("show_notes", NS.FIND.pattern),
    # Memory (memory.py): a name and number to keep, a search of past chats, a fact to keep ("remember that").
    ("save_contact", MEM.SAVE_CONTACT),
    ("search_chats", MEM.CHATS),
    ("add_note", MEM.REMEMBER),
    ("set_timer", r"\btimers?\b|टाइमर|\bcount\s*down\b|काउंटडाउन|उल्टी\s*गिनती|\bulti\s+ginti\b"),
    ("set_alarm", r"\balarm\b|wake me|अलार्म|उठा\s*(देना|दो)|जगा\s*(देना|दो)|\b(utha|jaga)\s*(dena|do)\b"),
    ("set_reminder", r"\bremind(ing)?\b|reminder|याद\s*दिला|\byaad\s*dila"),
    ("send_email", LEAD + r"tell\s+(my\s+)?\S+\s+(by|via|over|in\s+an?)\s+(e-?mail|mail)\b|" + LEAD + r"((send|write|draft|compose)\s+(an?\s+|the\s+)?([\w-]+\s+){0,3}?(e-?mail|mail)(?!\s*(address|id)\b)|e-?mail)\b|(ईमेल|मेल)\s*(भेजो|भेजें|लिखो|लिखें|करो|करें|कर दो|भेज दो)|(ईमेल|मेल)\s*(में|का\s*(जवाब|उत्तर))\s*(कहें|कहो|कह दो|लिखें|लिखो|लिख दो|बताएं|बताएँ|बताओ|दें|दो|दे दो|भेजें|भेजो)|\b(e-?mail|mail)\s+(bhejo|bhej do|karo|kar do|likho|likh do)\b"),
    # English call/SMS rules match a command only: the verb first ("Call…", "Please text…"), so
    # "someone on a call is asking…" or "I got a message from 98…" is not one.
    ("send_sms", LEAD + r"tell\s+(my\s+)?\S+\s+(by|via|over|on|in\s+an?)\s+(sms|text|message|msg)\b|" + LEAD + r"(send\s+(an?\s+)?(text|sms|message|msg)|text|sms|message|msg)\b.*(" + NUM + r")|" + LEAD + r"send\s+(an?\s+)?(text|sms|message|msg)\s+to\b|" + NUM + r".*(मैसेज|संदेश|एसएमएस)\s*(भेजो|भेजें|भेज दो|करो|करें)|\b(msg|message|sms)\s+(bhejo|bhej do|karo|kar do)\b"),
    ("call", LEAD + r"(call|dial)\s+(" + NUM + r"|" + TOLL + r"|the\s+\w+|(?!(?:me|is|was|from|and|it|back|log|history|center|centre)\b)\w+)|" + LEAD + r"(phone|ring)\s+(" + NUM + r"|the\s+(police|ambulance|fire)|(?!(?:a|an|the|is|was|me|it|number|numbers|battery|charger|charging|screen|settings|not|ka|ki|ke|se|pe|par)\b)(my\s+)?[a-z]+(\s+[a-z]+)?\s*(now|please|quickly|right now|abhi|na)?\s*$)|(कॉल|फोन)\s*(करो|करें|लगाओ|लगा दो|मिलाओ)|\b(call|phone|fon)\s+(karo|kar do|lagao|laga do|milao|mila do)\b"),
    ("add_note", r"\b(make|take|write|save)\s+(it\s+)?(as\s+)?(a\s+)?note\b|\b(put|add)\b.*\b(on|to)\s+(my\s+|the\s+)?(shopping\s+)?(list|notes)\b(?!\s+app)|\bnote\s*(down|:)|नोट\s*(करो|कर लो|बनाओ|लिखो)|लिख\s*लो|\blist\s+(mein|me)\b.*\b(add|daal|dal|likh)|\bnote\s+(karo|kar lo|kar do)\b|\blikh\s+lo\b|\b(create|make|start)\s+(me\s+)?(a\s+)?(new\s+)?(shopping\s+|grocery\s+|to-?do\s+)?list\b|(नई\s+)?(लिस्ट|सूची)\s*(बनाओ|बना दो)|\blist\s+bana|(लिस्ट|सूची)\s*में\s+(?:\S.*\s)?(जोडो|डालो|लिखो|जोड दो|डाल दो)\s*$"),
    ("show_notes", r"\b(show|read|recite|what('s| is) on)\b.*\b(notes?|list)\b|(नोट्स|लिस्ट|सूची)\s*(दिखाओ|बताओ|पढ़ो)|\b(notes?|list)\s+(dikhao|batao|padho)\b"),
    ("flashlight", r"\b(torch|flashlight|flash light)\b|टॉर्च|फ्लैशलाइट"),
    ("volume", r"\b(volume|mute|unmute)\b|आवाज|वॉल्यूम|म्यूट|\bawaa?z\b"),
    ("datetime", r"what time is it|what('s| is) the time|(today'?s|what('s| is) the) date|(what|which) day is (it|today)"
                 r"|कितने बजे|कौन सा दिन|क्या तारीख|आज की तारीख|समय क्या|kitne\s+baje|\btime\s+kya\s+(hua|hai)|\baaj\s+(ki|kya)\s+date|kaun\s+sa\s+din|\bis it (morning|afternoon|evening|night|noon|midnight)( yet)?\b|\bcurrent (local )?time\b|\btime ?zone\b|वर्तमान\s*(स्थानीय\s*)?समय|समय\s*क्षेत्र"),
]
# A label for something that needs the internet or another app (weather, taxi, music) is believed
# only when the message names that thing; then it is said plainly, even when the knowledge pack has
# a passage on the topic (a monsoon passage is not today's weather). Without the word it is a
# question: "Why is the sky blue?" gets weather_query from the model.
OFFLINE_NO = [  # (label prefix, words that confirm it)
    # Short English words are whole words: "rain" is not in "drains", "bus" not in "business",
    # "book" not in "facebook", "post" not in "postpone", "ola" not in "cola".
    ("weather_", r"weather|\brain(s|y|ing|ed)?\b|forecast|temperature|humid|मौसम|बारिश|तापमान"),
    ("play_", r"\bplay\b|music|song|radio|podcast|audiobook|गाना|गाने|रेडियो|बजाओ|चलाओ"),
    ("music_", r"music|song|गाना|गाने"),
    ("takeaway_", r"\border(s|ed|ing)?\b|deliver|pizza|\bfood\b|swiggy|zomato|ऑर्डर|मंगा"),
    ("transport_", r"taxi|\bcabs?\b|\buber\b|\bola\b|ticket|\bbook(ing|ed)?\b|\btrains?\b|\bbus(es)?\b|flight|traffic|टैक्सी|टिकट|बुक|ट्रेन|बस"),
    ("iot_coffee", r"coffee|कॉफी"), ("iot_cleaning", r"vacuum|clean|सफाई"),
    ("social_", r"facebook|twitter|instagram|whatsapp|\bpost(s|ed|ing)?\b"), ("email_query", r"e-?mail|inbox|ईमेल"),
    ("news_", r"news|headline|खबर|समाचार"), ("qa_stock", r"\bstocks?\b|share price|sensex|nifty|शेयर"),
]
ONLINE = re.compile("|".join(w for _, w in OFFLINE_NO) + r"|wi-?fi|bluetooth|camera|selfie|youtube|navigat|directions?\s+to|\bgps\b|recharge|\bpay\b|upi|thermostat|pandora|spotify|gaana|saavn|audible|netflix|prime video|hotstar|zomato|swiggy|amazon|flipkart|\bac\b|\btv\b|लाइट|कैमरा|रिचार्ज")
# Writing the model can do offline: a poem, a story, a joke, a letter or an application. Such a
# request is answered even when the model's own tool call says "unsupported".
WRITING = re.compile(r"\b(write|draft|compose|tell me|recite|poem|poetry|story|stories|joke|jokes|essay|letter|application|"
                     r"speech|shayari|kavita|kahani|chutkula|nibandh|likho|likh do|sunao|suna do|bolo)\b"
                     r"|कविता|कहानी|चुटकुला|चुटकुले|शायरी|निबंध|पत्र|आवेदन|भाषण|लिखो|लिख दो|सुनाओ|सुना दो")


def model_unsupported_stands(q: str, kb_mode: str | None = None) -> bool:
    """The model said "unsupported": believe it for a command ("delete my dinner tomorrow"), not for
    a question ("where is New Zealand on a map") or a bare word ("ट्रम्प"), unless it names something
    that needs the internet or another app ("pandora"). It never stands when the knowledge pack
    answers the message (kb_mode "read" or "card": "write a leave application", "my battery drains
    fast") or when the message asks for writing the model can do ("मुझे एक कविता सुनाओ")."""
    f = fold(q)
    if ONLINE.search(f):
        return True
    if kb_mode in ("read", "card") or WRITING.search(f):
        return False
    return not (ASKS.search(f) or len(f.split()) == 1)


QUESTION = re.compile(r"\?|\bwhat should|\bhow (do|can|should)|\bis it safe|\bshould i\b|क्या करें|क्या करूँ|कैसे|चाहिए")
ASKS = re.compile(r"^\s*(what|why|how|who|whom|when|where|which|is|are|can|could|does|do|should|will|would)\b|\?|क्यों|कैसे|कौन|कब|कहाँ|कहां|क्या")
# A call or message about an OTP, PIN, password, CVV or KYC is answered with the safety card, never
# dialled or drafted: that is how these scams work.
SENSITIVE = re.compile(r"\b(otp|pin|password|passcode|cvv|kyc)\b|ओटीपी|पिन|पासवर्ड|केवाईसी")
ALWAYS_ASKED = ("datetime", "calculator", "show_notes", "search_chats")
REPORTED = re.compile(r"\b(aaya|aayi|aaye|aya|ayi)\b|\b(got|received|had)\s+(a|an|the)\s+(missed\s+)?(call|message|text|sms|mail|email)\b|आया|आई|आए")   # "… se call aaya tha": something that happened   # tools a question is the natural way to ask for
SPLIT_COMMA = re.compile(r"\s*,\s*(?:and then|and|then|also|और फिर|और|फिर|aur phir|aur|phir)?\s*|(?<!hundred)(?<!thousand)(?<!lakh)\s+(?:and after that|and then|and also|after that|then|and|also"
                         r"|और उसके बाद|उसके बाद|और फिर|और|फिर|तथा|aur uske baad|uske baad|aur phir|aur fir|aur|phir)\s+", re.I)
SPLIT = re.compile(r"(?<!hundred)(?<!thousand)(?<!lakh)\s+(?:and after that|and then|and also|after that|then|and|also"
                   r"|और उसके बाद|उसके बाद|और फिर|और|फिर|तथा|aur uske baad|uske baad|aur phir|aur fir|aur|phir)\s+", re.I)
# A part that copies an earlier result: "it", "the answer", "the result", Hinglish "answer"/"result"/"isko",
# Hindi जवाब/नतीजा/इसे. "that"/"this" only as the thing sent or noted ("text that to Rohan", "note this
# down"), not as "save a note that I will come tomorrow", which carries its own text. Not "make it"/"turn
# it" ("make it louder" is a command of its own).
REFER = re.compile(r"(?<!\bmake )(?<!\bturn )(?<!\bkeep )\bit\b|\b(?:the result|the answer|answer|result|isko|isse|usko)\b"
                   r"|\b(?:that|this)\b(?=\s+(?:to|down|in|on)\b|\s*[.!]?\s*$)"
                   r"|इसे|उसे|इसका|उसका|यह|वह|नतीजा|जवाब", re.I)
# "if it rains, remind me ...", "call dad if he doesn't reply", "अगर … तो", "agar … to": a condition the
# phone cannot wait for (conditional). An "if" after "check/ask/see/know …" asks something, no condition.
COND_HI = re.compile(r"(?:^|\s)(?:अगर|यदि|जब)\s|\b(?:agar|yadi|jab)\b|(?:ूँ|ूं)\s+तो(?=[\s,]|$)|\b\w+(?:un|oon)\s+(?:to|toh)\b"
                     r"|^\s*(?:when|once|as soon as)\s+(?:i|we|you|he|she|they|it)\b", re.I)
COND_EN = re.compile(r"\bif\b", re.I)
NOT_COND = re.compile(r"\b(?:check|checking|see|ask|asking|asks|know|wonder|confirm|sure|even|as|what|him|her|them|me|us|out|tell|whether)\s*$", re.I)


# ------------------------------------------------------------------ arguments
def fold(s: str) -> str:
    return norm_digits(s.lower()).replace("\u093c", "")


def norm_digits(s: str) -> str:
    return s.translate(str.maketrans("०१२३४५६७८९", "0123456789"))


def find_number(q: str) -> str | None:
    m = re.search(NUM, norm_digits(q))
    if m:
        d = re.sub(r"\D", "", m.group(0))
        return d[-10:]
    m = re.search(TOLL, norm_digits(q))
    if m:
        return re.sub(r"\D", "", m.group(0))
    m = re.search(r"(?<!\d)(" + "|".join(sorted(set(HELPLINES.values()), key=len, reverse=True)) + r")(?!\d)", norm_digits(q))
    if m:                                   # "call 1930": a short number only if it is a known helpline
        return m.group(1)
    low = q.lower()
    for k, v in HELPLINES.items():
        if re.search(r"\b" + re.escape(k) + r"\b" if k.isascii() else re.escape(k), low):
            return v
    return None


def find_time(q: str) -> dict | None:
    """'6 am', '5:30', '7 pm', 'सुबह 7 बजे', 'शाम 4 बजे', 'रात 9 बजे', '18:00' -> {"h", "m", "day"}."""
    s = norm_digits(q.lower())
    day = 1 if re.search(r"\btomorrow\b|कल|\bkal\b", s) else 0
    m = re.search(r"\b(\d{1,2})(?::|\.)(\d{2})(?!\s*(?:घंटे|घंटा|ghante|hours?))\s*(am|pm|a\.m\.|p\.m\.)?", s) or \
        re.search(r"\b(\d{1,2})()\s*(am|pm|a\.m\.|p\.m\.|o'?clock|बजे|baje)", s) or \
        re.search(r"(?:at|by|for|पर|को)\s+(\d{1,2})()(?!\d)(?!\s*(?:minute|min|hour|second|मिनट|घंटे|सेकंड|%|rupee|रुपये))", s)
    if not m:
        # A length of time and no clock time: from now. "in two hours", "20 minutes from now",
        # "अभी से दो घंटे", "2 घंटे बाद", and an alarm "for two hours". (find_time reads alarm and
        # reminder times only.) "पांच मिनट पहले" (before something) is not one.
        sec = find_seconds(s)
        if sec and not re.search(r"\bbefore\b|पहले|\bpehle\b", s):
            return {"in": sec, "day": 0}
        return None
    g = m.groups() + (None, None)
    h, mi, ap = int(g[0]), int(g[1] or 0), (g[2] or "").replace(".", "")
    if h > 23 or mi > 59:
        return None
    if ap in ("pm",) and h < 12:
        h += 12
    if ap in ("am",) and h == 12:
        h = 0
    if not ap or ap in ("बजे", "baje", "oclock", "o'clock"):
        night = re.search(r"रात|night|\braat\b", s)
        if night and h <= 12:                          # रात 9 -> 21, रात 12 -> 0, रात 2 -> 2 (early morning)
            h = 0 if h == 12 else h + 12 if h >= 6 else h
        elif re.search(r"शाम|evening|दोपहर|afternoon|\bshaam\b|\bsham\b|\bdopahar\b", s) and h < 12:
            h += 12
        elif re.search(r"सुबह|morning", s):
            pass
    return {"h": h, "m": mi, "day": day}


HALF_UNIT = r"\s+(?:and\s+)?a\s+half\s+(?=hours?\b|hrs?\b|minutes?\b|mins?\b)"


def find_seconds(q: str) -> int | None:
    s = norm_digits(q.lower())
    # "one and a half hours" (spoken() writes "1 a half hours") is 1.5 hours, not the "half" alone
    s = re.sub(r"\ban hour and a half\b", "1.5 hours", s)
    s = re.sub(r"(?<!\w)(\d+(?:\.\d+)?|" + "|".join(WORD_NUM) + r")" + HALF_UNIT,
               lambda m: f"{(float(m.group(1)) if m.group(1)[0].isdigit() else WORD_NUM[m.group(1)]) + 0.5:g} ", s)
    if re.search(r"half an? hour|आधे?\s*घंटे|aadhe?\s*ghante", s):
        return 1800
    for pat, sec in ((r"\ban hour\b|\bek ghante?\b|\bek ghanta\b", 3600), (r"\ba minute\b", 60),
                     (r"\bdedh ghante?\b", 5400), (r"\bdhai ghante?\b", 9000)):
        if re.search(pat, s) and not re.search(r"\d", s):
            return sec
    m = re.search(r"\b1:30\s*(?:घंटे|ghante|hours?)", s)     # डेढ़ घंटे (spoken() wrote 1:30)
    if m:
        return 5400
    m = re.search(r"\b2:30\s*(?:घंटे|ghante|hours?)", s)     # ढाई घंटे
    if m:
        return 9000
    total = 0
    for n, unit in re.findall(r"(\d+(?:\.\d+)?|" + "|".join(WORD_NUM) + r")\s*(hours?|hrs?|घंटे|घंटा|ghante|ghanta|minutes?|mins?|मिनट|seconds?|secs?|सेकंड)", s):
        v = float(n) if n[0].isdigit() else WORD_NUM[n]
        total += v * (3600 if unit[0] in "hघg" else 60 if unit[0] in "mम" else 1)
    return int(total) or None


def after(q: str, words: str) -> str:
    m = re.search(words, q, re.I)
    return q[m.end():].strip(" :,.-\"'") if m else ""


def message_text(q: str) -> str:
    t = after(q, r"\b(saying|that says|that|telling)\b|\s+(कि|ki)\s+")
    if not t:                                   # "SMS 98...: reached the station"
        m = re.search(NUM + r"\s*:\s*(.+)$", norm_digits(q))
        t = m.group(1).strip() if m else ""
    if not t:                                   # Hinglish: "98... pe msg karo ghar pahunch gaya"
        t = after(q, r"\b(?:msg|message|sms)\s+(?:bhejo|bhej do|karo|kar do)\b")
    return t


NUM_WORDS = r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|forty-five|fifty|half past \w+|quarter (?:past|to) \w+"


def reminder_text(q: str) -> str:
    # "set a reminder tonight to X", "set a reminder on Monday to X": the day between "reminder" and "to"
    t = after(q, r"\bremind(?:ing)? me (to|about|that)\b|\bremind(?:ing)? me\b|reminder\s+(?:(?:tonight|tomorrow|today|"
                 r"(?:on|this|next|coming)\s+[a-z]+)\s+)?(to|for)\b|^\s*reminder\s*:")
    if not t:   # Hindi: "<what> की याद दिलाना" / "याद दिलाना कि <what>" / "<what> याद दिला देना"
        m = re.search(r"(.+?)\s*(?:की|का|के)\s*याद\s*दिला", q)
        t = m.group(1) if m else after(q, r"याद\s*दिला[\w\u0900-\u097f]*(?:\s+(?:देना|दो|दीजिए))?\s*(कि)?")   # vowel signs too
        if not m and re.fullmatch(r"(?:देना|दो|दीजिए|दीजियेगा)?", t):
            m = re.search(r"(.+?)\s*याद\s*दिला", q)
            t = m.group(1) if m else t
    if not t:   # Hinglish: "<what> yaad dilana", "<what> ka reminder do", "yaad dila dena ki <what>"
        t = after(q, r"\byaad\s*dila\w*(\s+dena)?\s+ki\b")
        if not t:
            m = re.search(r"(.+?)\s*(?:\b(?:ka|ki|ke)\s+)?(?:\breminder\b|\byaad\s*dila)", q, re.I)
            t = m.group(1) if m else ""
        t = re.sub(r"\b(aaj|kal|parso|subah|dopahar|shaam|sham|raat|mujhe|please|zara|abhi|anulm)\b|\b\w+var\s+ko\b|\d{1,2}([:.]\d{2})?\s*baje\b", "", t, flags=re.I)
    t = re.sub(r"\b(tomorrow|today|tonight|at\s+\d{1,2}([:.]\d{2})?\s*(am|pm)?|in the (morning|evening))\b", "", t, flags=re.I)
    t = re.sub(r"\b(?:in|after)\s+\d+\s*(?:hours?|hrs?|minutes?|mins?|seconds?)(?:\s+from now)?\b", "", t, flags=re.I)
    # The time and the day said in words belong to "when", not to the text: "at three o'clock", "at five
    # ten in the morning", "this Sunday" (multi-query misses, 2026-12-15).
    t = re.sub(r"\bat\s+(?:" + NUM_WORDS + r")(?:\s+(?:" + NUM_WORDS + r"))?(?:\s+o'?clock)?\b|\bo'?clock\b", "", t, flags=re.I)
    t = re.sub(r"\b(?:(?:this|next|on|coming)\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", "", t, flags=re.I)
    t = re.sub(r"\bin the (?:morning|afternoon|evening|night)\b|\bat (?:night|noon|midnight)\b", "", t, flags=re.I)
    t = re.sub(r"\d+\s*(?:मिनट|घंटे)\s*(?:बाद|में)", "", t)
    t = re.sub(r"(कल|आज|परसों|सुबह|शाम|रात|दोपहर|मुझे|कृपया|ज़रा|ज़रा|जरा|अनुलम)\s*|\S+वार\s+को\s*", "", t)
    t = re.sub(r"\d{1,2}(?:[:.]\d{2})?\s*बजे", "", norm_digits(t))
    t = re.sub(r"\s+", " ", t).strip(" ,.")
    return re.sub(r"^(to|about|that)\s+", "", t, flags=re.I)


def note_text(q: str) -> str:
    t = after(q, r"\b(?:add|make|write|take|save)\s+(?:a\s+)?note\b\s*(?:that\b)?\s*:?|\bnote\s+(?:karo|kar lo|kar do)\b\s*:?|\blikh\s+lo\b\s*:?|\bnote\b\s*(down)?\s*:?|\badd\b|\bput\b|\bsave\b|नोट\s*(करो|कर लो|बनाओ|लिखो)?\s*:?|लिख\s*लो\s*:?")
    t = re.sub(r"\s*\b(to|in|on|as)\s+(my\s+|the\s+|a\s+)?(shopping\s+)?(list|notes?)\b.*$", "", t, flags=re.I)
    if re.search(r"(लिस्ट|सूची|नोट)\s*में", q):     # "मेरी लिस्ट में आटा और दाल जोड़ो"
        m = re.search(r"(?:लिस्ट|सूची|नोट)\s*में\s*(.+?)\s*(जोड़ो|डालो|लिखो|जोड़ दो)?$", q)
        if m:
            t = m.group(1)
    m = re.search(r"\blist\s+(?:mein|me)\s+(.+?)\s+(?:add|daal|dal|likh)\w*(?:\s+(?:karo|kar do|do|lo|dena))?$", q, re.I)
    if m:                                        # Hinglish: "shopping list mein doodh add karo"
        t = m.group(1)
    m = re.search(r"^(.+?)\s+(?:note|likh)\s*(?:karo|kar lo|kar do|lo|do)?\s*$", q.strip(" ,."), re.I)
    if not t.strip(" ,.") and m:                 # Hinglish: "aata aur daal note karo"
        t = re.sub(r"^(?:(?:hey\s+)?anulm|please|zara)\s+", "", m.group(1), flags=re.I)
    return t.strip(" ,.")


PRICE = re.compile(r"\b(?:an?|one|1|each|per|every)\s+([a-z]+?)(?:es|s)?\s+(?:costs?|is|are|was|for|at|=)?\s*(?:rs\.?\s*|₹\s*|\$\s*)?(\d+(?:\.\d+)?)", re.I)
QTY = re.compile(r"(\d+(?:\.\d+)?)\s+([a-z]+?)(?:es|s)?\b", re.I)
TOTAL_ASK = re.compile(r"\bhow much\b|\btotal\b|\bpay\b|\bspend\b", re.I)


def word_problem(s: str) -> str | None:
    """'a pencil costs 4 dollars and a book 10 … how much if I buy 2 pencils and 3 books' -> '2 * 4 + 3 * 10'."""
    if not TOTAL_ASK.search(s):
        return None
    prices = {}
    for item, price in PRICE.findall(s):
        prices.setdefault(item.lower(), price)
    m = re.search(r"\b(?:buy|buying|bought|purchase|get|take|order)\b(.*)$", s, re.I)
    if not prices or not m:
        return None
    terms = [f"{n} * {prices[it.lower()]}" for n, it in QTY.findall(m.group(1)) if it.lower() in prices]
    return " + ".join(terms) or None


def words_to_ops(q: str) -> str:
    """'125 times 8' -> '125 * 8', so the calculator (Calc.solve) can read spoken arithmetic."""
    s = norm_digits(q)
    wp = word_problem(s)
    if wp:
        return wp
    for pat, op in ((r"\b(times|into|multiplied by|guna|gune)\b|गुणा|गुणे", "*"), (r"\bdivided by\b|भाग", "/"),
                    (r"\bplus\b|जमा", "+"), (r"\bminus\b|घटा", "-")):
        s = re.sub(r"(?<=\d)\s*(?:" + pat + r")\s*(?=\d)", f" {op} ", s, flags=re.I)
    s = re.sub(r"(?<=\d)\s*(?:percent|per cent|प्रतिशत|फीसदी|pratishat|fisadi)", "%", s, flags=re.I)
    for word, op in (("sum|total", "+"), ("product", "*"), ("difference", "-")):
        s = re.sub(r"\b(?:" + word + r")\s+(?:of|between)\s+(?:the\s+)?(?:(?:two|2)\s+)?(?:numbers?\s+)?"
                   r"(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)", r"\1 " + op + r" \2", s, flags=re.I)
    return s


PCT_OF = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:of|का|की|के|ka|ki)\s*(\d+(?:\.\d+)?)", re.I)
OF_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:का|की|के|ka|ki)\s*(\d+(?:\.\d+)?)\s*%", re.I)


def calc(q: str) -> str | None:
    """Assistant.kt's Calc.solve, enough of it to plan with (the phone uses the real one)."""
    m = PCT_OF.search(q)
    if m:
        return str(float(m.group(1)) / 100 * float(m.group(2)))
    m = OF_PCT.search(q)
    if m:
        return str(float(m.group(2)) / 100 * float(m.group(1)))
    for e in re.findall(r"[\d(][\d\s.+\-*/x×÷^()]*[\d)]", q):
        n = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d(])", "*", e).replace("÷", "/")
        if re.search(r"\d\s*[+*/^]\s*[\d(]|\d\s+-\s+\d", n):
            try:
                return str(safe_eval(n.replace("^", "**")))
            except Exception:
                continue
    return None


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str):
    """+ - * / ** and brackets on numbers, as eval gives them, but no name, call or attribute, and no power
    that would run for minutes ("9**9**9" on unbounded ints): an exponent over 1000, or a result past
    10**300, is refused (ValueError), like a phone double would overflow."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 1000 or (abs(a) > 1 and abs(b) * math.log10(abs(a)) > 300)):
                raise ValueError("power too large")
            r = _OPS[type(n.op)](a, b)
            if isinstance(r, int) and abs(r) > 10 ** 300:
                raise ValueError("number too large")
            return r
        raise ValueError("not arithmetic")
    return ev(ast.parse(expr, mode="eval"))


EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def email_subject(q: str) -> str:
    m = re.search(r"\b(?:about|regarding|re:|asking for|for)\s+(.+?)(?:\s+(?:saying|that says|telling)\b.*)?$", q, re.I) \
        or re.search(r"(.+?)\s+(?:के बारे में|के लिए)", q)
    t = re.sub(r"^.*\s(?:को)\s+", "", m.group(1)) if m else ""
    if not t:                       # "write a short leave email to my manager": leave
        k = re.search(r"\b(?:write|send|draft|compose)\s+(?:an?\s+)?(?:short\s+|quick\s+|formal\s+)?([a-z-]+)\s+(?:e-?mail|mail)\b", q, re.I)
        if k and k.group(1).lower() not in ("reply", "replay", "new", "follow-up", "the", "my", "this", "an", "a"):
            t = k.group(1).capitalize()
    t = EMAIL.sub("", t)
    return re.sub(r"\s+", " ", re.sub(r"^(?:my\s+)?(?:to|the)\s+\w+\s+", "", t)).strip(" ,.")[:80]


EMAIL_FOR = re.compile(r"\bto\s+((?:my\s+)?[a-z]+)\b(?:\s+(?:saying|that|about|for|asking)\b|\s*$)|(?:^|\s)(\S+)\s+(?:द्वारा|ने)\s+भेजे", re.I)


def email_contact(q: str) -> str:
    """Who an email is for: 'a leave email to my manager', 'राम द्वारा भेजे गए ईमेल में कहें …'."""
    m = EMAIL_FOR.search(q)
    name = (m.group(1) or m.group(2)) if m else contact_of(q)
    return "" if not name or name.split()[-1].lower() in NOT_A_NAME else name


CONTACT_HI = re.compile(r"(?:^|\s)((?:mere|meri|mera|मेरे|मेरी|मेरा|my)\s+)?(\S+(?:\s+(?:साहब|जी|sahab|saheb|ji))?)\s+(?:ko|को)\s+"
                        r"(?:call|phone|fon|कॉल|फोन|message|msg|sms|मैसेज|संदेश|एसएमएस|e-?mail|mail|ईमेल|मेल)", re.I)
CONTACT_EN = re.compile(LEAD + r"(?:call|phone|ring|text|message|msg|sms|tell)\s+((?:my\s+)?\S+)"
                        r"|\bsend\s+(?:an?\s+)?(?:message|text|sms|msg)\s+to\s+((?:my\s+|the\s+)?\S+)", re.I)
NOT_A_NAME = {"me", "the", "a", "an", "to", "him", "her", "them", "back", "now", "it", "this", "that", "please",
              "by", "on", "someone", "somebody", "anyone", "number", "mujhe", "mujh", "मुझे", "is", "us", "contact", "संपर्क"}


def contact_of(q: str) -> str:
    """Who a call or message is for, when no number is given: 'Rahul ko call karo', 'phone my boss'."""
    m = CONTACT_HI.search(q)
    name = ((m.group(1) or "") + m.group(2)) if m else ""
    if not name:
        m = CONTACT_EN.search(q)
        name = (m.group(1) or m.group(2)) if m else ""
    name = name.strip(" ,.:;!?")
    last = name.split()[-1].lower() if name else ""
    return "" if not name or last in NOT_A_NAME or any(c.isdigit() for c in name) else name


def with_contact(args: dict, q: str) -> dict:
    if not args.get("number"):
        c = contact_of(q)
        if c:
            args["contact"] = c
    return args


def args_for(tool: str, q: str) -> dict:
    low = q.lower()
    qs = spoken(q)               # numbers from speech as digits
    if tool == "set_alarm":
        return {"time": find_time(qs)}
    if tool == "set_timer":
        return {"seconds": find_seconds(qs)}
    if tool == "set_reminder":
        when = find_time(qs) or ({"day": 1} if re.search(r"\btomorrow\b|कल|\bkal\b", fold(q)) else None)
        return {"text": reminder_text(qs), "when": when}
    if tool == "call":
        return with_contact({"number": find_number(qs)}, qs)
    if tool == "send_sms":
        return with_contact({"number": find_number(qs), "text": message_text(q)}, qs)
    if tool == "send_email":
        m = EMAIL.search(q)
        args = {"to": m.group(0) if m else "", "subject": email_subject(q), "text": message_text(q)}
        if not args["to"]:
            c = email_contact(q)
            if c:
                args["contact"] = c
        return args
    if tool == "flashlight":
        off = re.search(r"\boff\b|बंद|बुझा|\bband\b|\bbujha", low)
        return {"on": not off}
    if tool == "volume":
        d = "mute" if re.search(r"\bmute\b|silent|म्यूट|बंद|\bband\b", low) else \
            "down" if re.search(r"\b(down|lower|decrease|reduce|kam|dheemi|dheere|dhire)\b|कम|धीमी|धीरे", low) else "up"
        return {"direction": d}
    if tool == "calculator":
        return {"expr": words_to_ops(qs)}
    if tool == "add_note":       # "remember that X" keeps X
        return {"text": MEM.remember_text(q) if re.search(MEM.REMEMBER, fold(q)) else note_text(q)}
    if tool == "save_contact":
        return MEM.contact_args(q)
    if tool == "search_chats":
        qw = MEM.chat_query(q)
        return {"query": " ".join(qw)} if qw else {}
    if tool == "show_notes":     # a search ("find my note about …") carries its words; "show my list" shows all
        qw = NS.query(q) if NS.FIND.search(fold(q)) else []
        return {"query": " ".join(qw)} if qw else {}
    return {}


def missing(tool: str, args: dict) -> list[str]:
    if tool == "send_email":      # the mail app asks for anything left out
        return []
    return [a for a in TOOLS[tool]["args"] if args.get(a) in (None, "") and a not in ("on", "when")
            and not (a == "number" and args.get("contact"))]      # the phone's contacts have the number


# ------------------------------------------------------------------ planning
def rule_tool(q: str) -> str | None:
    f = fold(spoken(q))           # "text nine eight seven…" is a number too
    for tool, pat in RULES:
        if re.search(pat, f):
            return tool
    return None


# The torch is the only light the phone has: a smart-home label counts as the torch only when the
# message names a light; "set the thermostat to 22" or "turn on the AC" is not the torch.
LIGHT = re.compile(r"\b(light|lights|lamp|torch|flashlight|flash light|bulb|batti)\b|लाइट|बत्ती|बल्ब|टॉर्च|फ्लैशलाइट|रोशनी")


def label_tool(label: str, q: str = "") -> str:
    if label == "email_sendemail" and re.search(r"e-?mail|\bmail\b|ईमेल|मेल", fold(q)):
        return "send_email"
    if label.startswith(("iot_hue_light", "iot_wemo_")) and not LIGHT.search(fold(q)):
        return "unsupported" if ONLINE.search(fold(q)) else "answer"
    if label in LABEL_TOOL:
        return LABEL_TOOL[label]
    for prefix, words in OFFLINE_NO:
        if prefix == "email_query" and QUESTION.search(fold(q)):   # "How do I write a formal email?"
            continue
        if label.startswith(prefix) and re.search(words, fold(q)):
            return "unsupported"
    return "answer"


MESSAGE_START = re.compile(r"\b(saying|that says|that|telling)\b|\s+(कि|ki)\s+", re.I)


def command_part(q: str, tool: str | None) -> str:
    """The command without the message it carries: '… ईमेल में कहें कि मुझे पैसे चाहिए' asks nothing."""
    m = MESSAGE_START.search(q) if tool in ("send_sms", "send_email", "set_reminder") else None
    return q[:m.start()] if m else q


def plan_one(q: str, intent, kb_plan=None, calc=None) -> dict:
    """One command -> one step. intent(q) -> MASSIVE label (the model); kb_plan(q) -> the knowledge
    pack's plan dict or None; calc(q) -> exact result text or None."""
    tool = rule_tool(q)
    why = "rule"
    # A question that a rule happened to match ("Call 1800-180-1551 for what?") is answered when
    # the pack knows about it or the command's details are missing.
    cmd = fold(command_part(q, tool))
    if tool and tool not in ALWAYS_ASKED and QUESTION.search(cmd):
        if (kb_plan and (kb_plan(q) or {}).get("mode") in ("read", "card")) or missing(tool, args_for(tool, q)):
            return {"kind": "answer", "why": "question", "q": q}
    if tool in ("call", "send_sms", "send_email") and SENSITIVE.search(fold(q)):
        return {"kind": "answer", "why": "safety", "q": q}
    # Safety first: a question the pack answers with a checked card ("someone wants my OTP on a
    # call, what should I do?") is answered, never turned into an action. A plain command that
    # mentions a safety topic ("call the ambulance", "remind me to take medicine") still acts.
    if kb_plan is not None and (tool is None or QUESTION.search(cmd)):
        p = kb_plan(q)
        if p and p.get("mode") == "card":
            return {"kind": "answer", "why": "safety card", "q": q}
    label = None
    if tool is None:
        if calc is not None and calc(words_to_ops(spoken(q))) is not None:
            tool, why = "calculator", "calculator"
        else:
            label = intent(q)
            tool, why = label_tool(label, q), "model"
            # The model's tool guess stands only for a command: a question ("How do I make a
            # strong password?" -> email_querycontact) or one missing its details is answered.
            if tool in TOOLS and tool not in ALWAYS_ASKED and (ASKS.search(fold(q)) or missing(tool, args_for(tool, q))):
                tool = "answer"
            # "98... se call aaya tha", "I got a message from…": a report, not a command.
            if tool in ("call", "send_sms", "send_email") and REPORTED.search(fold(q)):
                tool = "answer"
    # The model's tool guess yields to the knowledge pack: "How do I apply for a PAN card?" is a
    # question the pack answers, whatever label it gets.
    if why == "model" and tool in TOOLS and kb_plan is not None and (kb_plan(q) or {}).get("mode") == "read":
        tool = "answer"
    if tool == "answer":
        return {"kind": "answer", "why": why, "label": label, "q": q}
    if tool == "unsupported":
        return {"kind": "unsupported", "why": why, "label": label, "q": q}
    args = args_for(tool, q)
    step = {"kind": "tool", "tool": tool, "args": args, "why": why, "q": q}
    if label:
        step["label"] = label
    miss = missing(tool, args)
    if miss:
        step["missing"] = miss
    return step


def names_other_thing(s: dict, steps: list[dict]) -> bool:
    """An unsupported part keeps the split only when it names something with no offline tool (an
    ONLINE word) that none of the command parts names too."""
    words = {m.group(0) for m in ONLINE.finditer(fold(s["q"]))}
    others = " ".join(fold(t["q"]) for t in steps if t["kind"] == "tool")
    return bool(words) and not any(w in others for w in words)


BARE_DURATION = re.compile(r"^\s*(?:\d+(?:\.\d+)?|one|two|three|five|ten|fifteen|twenty|thirty|an?|ek|do|दो|एक)\s*"
                           r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|minute|ghante|घंटे|घंटा|मिनट|सेकंड)\s*$", re.I)


UNITS = [("s", r"seconds?|secs?|सेकंड"), ("m", r"minutes?|mins?|minute|मिनट"), ("h", r"hours?|hrs?|ghante|घंटे|घंटा")]


def unit(part: str) -> str | None:
    """The last time unit a part names: "s", "m" or "h"."""
    best = None
    for u, pat in UNITS:
        for m in re.finditer(pat, part, re.I):
            if best is None or m.start() > best[0]:
                best = (m.start(), u)
    return best[1] if best else None


def shared_timer(parts: list[str], steps: list[dict]) -> list[dict] | None:
    """Two durations, one timer: "5 मिनट और 20 मिनट के टाइमर लगाओ", "10 minute aur 30 minute ke timer laga
    do": a timer for each, in the order spoken."""
    if len(parts) != 2:
        return None
    for i in (0, 1):
        s = steps[1 - i]
        secs = find_seconds(parts[i])
        # Two timers only in one unit: "5 मिनट और 20 मिनट", not "one hour and thirty minutes" (one timer).
        if BARE_DURATION.match(norm_digits(parts[i])) and s.get("tool") == "set_timer" and secs \
                and rule_tool(parts[1 - i]) == "set_timer" and unit(parts[i]) == unit(parts[1 - i]):
            mine = {**s, "args": {"seconds": secs}, "q": parts[i], "missing": []}
            return [mine, s] if i == 0 else [s, mine]
    return None


def shared_contact(parts: list[str], steps: list[dict]) -> list[dict] | None:
    """Two names, one verb: "mummy aur papa ko call karo", "call mummy and papa". One part is a bare
    name, the other a call or message whose contact is the other name: one step per name, in the
    order spoken. Whole, the command reached only the last name."""
    if len(parts) != 2:
        return None
    for i in (0, 1):
        name, s = parts[i].strip(" ,"), steps[1 - i]
        words = name.split()
        if (s["kind"] == "tool" and s.get("tool") in ("call", "send_sms") and s["args"].get("contact")
                and steps[i]["kind"] != "tool" and 0 < len(words) <= 2 and not any(c.isdigit() for c in name)
                and words[-1].lower() not in NOT_A_NAME):
            mine = {**s, "args": {**s["args"], "contact": name}, "q": name}
            return [mine, s] if i == 0 else [s, mine]
    return None


def conditional(q: str) -> bool:
    """"if it rains, remind me …", "call dad if he doesn't reply", "अगर … तो", "agar … to": the action
    waits for a condition the phone cannot watch. "check if the door is locked" is no condition."""
    if COND_HI.search(q):
        return True
    return any(not NOT_COND.search(q[:m.start()]) for m in COND_EN.finditer(q))


# A part that asks in its own words: ASKS without a bare "?" ("… and 2 pens?" is a fragment), and the
# Hinglish question words ASKS lacks ("UPI kya hota hai", "PAN card kaise banta hai").
ASKS_WORDS = re.compile(r"^\s*(what|why|how|who|whom|when|where|which|is|are|can|could|does|do|should|will|would)\b|क्यों|कैसे|कौन|कब|कहाँ|कहां|क्या")
ASKS_HINGLISH = re.compile(r"\b(kya|kaise|kaun|kab|kahan|kahaan|kyon|kyun|kitna|kitni|kitne)\b", re.I)
ASK_START = re.compile(r"^\s*(?:ask|tell|say|poocho|puchho|pucho|poochho|pooch\w*|puch\w*|batao|bata\s+do|kaho|keh\s+do|bolo|bol\s+do|bolna)\b"
                       r"|^\s*(?:पूछ|बता|कह|बोल)", re.I)
ASKS_OTHER = re.compile(r"\b(ask|poocho|puchho|pucho|poochho|pooch)\b|पूछो|पूछना|पूछ", re.I)


# Today's or tomorrow's weather needs the internet: such a part is unsupported, said plainly ("कल का मौसम
# कैसा रहेगा"), not a knowledge question; "what should I wear in this weather" stays a question.
WEATHER_NOW = re.compile(r"\bweather\b|\bmausam\b|मौसम|\bforecast\b|\btemperature\b|तापमान", re.I)


def weather_now(q: str) -> bool:
    f = fold(q)
    return WEATHER_NOW.search(f) is not None and not QUESTION.search(f) and rule_tool(q) is None


def asked_part(s: dict) -> bool:
    """A knowledge question next to an action ("what is UPI and call dad"): an answer step of its own.
    A part a rule reads is not one ("how do I set an alarm" is about the tool), nor one asking someone
    else ("unse poocho kab aayenge": what to ask on the call)."""
    q = s["q"]
    return s["kind"] == "answer" and (ASKS_WORDS.search(fold(q)) or ASKS_HINGLISH.search(q)) is not None \
        and not ASKS_OTHER.search(q) and rule_tool(q) is None


def plan(q: str, intent, kb_plan=None, calc=None, one=None) -> list[dict]:
    steps = plan_parts(q, intent, kb_plan, calc, one)
    # A conditional action runs nothing (P5): the phone cannot wait for "if it rains". A plan with no
    # action in it (a question: "what should I do if someone faints?", a sum) stays as it is.
    if conditional(q) and any(s["kind"] == "tool" and s.get("tool") not in ALWAYS_ASKED for s in steps):
        return [{"kind": "unsupported", "why": "conditional", "q": q}]
    return steps


def message_content(parts: list[str], steps: list[dict]) -> bool:
    """A part after a message that asks or tells something, and is no command of its own, is what the
    message says: "माँ को ईमेल करें और पूछें कि मौसम कैसा है" is one email asking about the weather, not an
    email and an unsupported weather request (phone model_tools m19, 2026-12-15)."""
    return any(i and steps[i - 1].get("tool") in ("send_sms", "send_email", "call")
               and steps[i].get("tool") not in ("send_sms", "send_email", "call")
               and ASK_START.search(parts[i]) for i in range(len(parts)))


def one_command(q: str, parts: list[str]) -> bool:
    """"शाम 6 बजे दूध और अंडे लाने की याद दिलाना", "मेरी लिस्ट में चावल और दाल जोड़ो": one reminder or note
    about two things. The whole is a reminder or a note, the last part says so too, and no earlier part is a
    command or a question of its own."""
    whole = rule_tool(q)
    return whole in ("set_reminder", "add_note") and rule_tool(parts[-1]) == whole and not REFER.search(parts[-1]) \
        and all(rule_tool(p) is None and not (ASKS_WORDS.search(fold(p)) or ASKS_HINGLISH.search(p)) for p in parts[:-1])


def plan_parts(q: str, intent, kb_plan=None, calc=None, one=None) -> list[dict]:
    """one(part) -> step, in place of plan_one (the eval passes the app's model fallback, Agent.kt planOne
    with toolCall set), so the split rules here are the only copy."""
    one = one or (lambda p: plan_one(p, intent, kb_plan, calc))
    # "torch jalao, 6 minute ka timer lagao aur awaaz kam karo": commas part commands too, when every part
    # is one; otherwise ("text Raj: hi, I'm late and call mom") the split on the words alone, as before.
    for splitter in ((SPLIT_COMMA, SPLIT) if "," in q or "،" in q else (SPLIT,)):
        got = split_plan(q, splitter, one)
        if got is not None:
            return got
    return [one(q)]


def split_plan(q: str, splitter, one) -> list[dict] | None:
    """The plan when q splits at splitter into a plan of its own; None when it does not (the caller then
    tries the next splitter, and at the end plans q whole)."""
    parts = [p.strip(" ,") for p in splitter.split(q.strip()) if p.strip(" ,")]
    if len(parts) > 1:
        if one_command(q, parts):
            return [one(q)]
        steps = [one(p) for p in parts]
        steps = [{"kind": "unsupported", "why": "online", "q": st["q"]} if st["kind"] == "answer" and weather_now(st["q"]) else st
                 for st in steps]
        if message_content(parts, steps):
            return [one(q)]
        two = shared_timer(parts, steps)
        if two:
            return two
        # Split only when every part is a command, a reference to the previous result, or something
        # named that has no offline tool: "milk and eggs" or "salt and sugar" stay whole, but in
        # "torch on karo aur phir music band karo" the torch goes on and music is reported as
        # unsupported (whole, "band" would have switched the torch off). An unsupported part counts
        # only when it names such a thing (music, taxi) that the command parts do not also name:
        # "add new email address and send email" is one email command, and a part the model alone
        # called unsupported ("find all names starting with A and make a list") stays with the whole.
        # A knowledge question keeps its own answer step next to an action (asked_part): "what is UPI
        # and call dad" is an answer and a call, not one call.
        if all(s["kind"] == "tool" or REFER.search(s["q"]) or (s["kind"] == "unsupported" and (s.get("why") == "online" or names_other_thing(s, steps)))
               or asked_part(s) for s in steps) and (sum(s["kind"] == "tool" for s in steps) >= 1
                                                    # questions alone split only when none follows up on
                                                    # another ("how does dengue spread and how can I prevent it")
                                                    or (sum(asked_part(s) for s in steps) >= 1
                                                        and not any(REFER.search(s["q"]) for s in steps[1:]))) \
                and not all(s["kind"] == "tool" and s.get("tool") == steps[0].get("tool") == "add_note" for s in steps) \
                and not all(s["kind"] == "tool" and s.get("tool") == steps[0].get("tool") and s.get("args") == steps[0].get("args")
                            and s.get("norm") == steps[0].get("norm") for s in steps):   # "the time and the time zone": one step, not the same one twice
            for i, s in enumerate(steps):
                if i and REFER.search(s["q"]):
                    s["uses"] = i - 1                       # "add it to my notes": the previous result
                    if s.get("tool") == "add_note":        # the note is the previous step's result
                        s["args"]["text"] = ""
                        s.pop("missing", None)
            return steps
        two = shared_contact(parts, steps)
        if two:
            return two
    return None


# ------------------------------------------------------------------ the model's intent, on the PC
class LabelTrie:
    """Valid continuations of the label names, as token ids: constrained decoding writes one."""

    def __init__(self, tok, labels):
        self.eos = tok.token_to_id("<|endoftext|>")
        self.seqs = {l: tok.encode(" " + l).ids + [self.eos] for l in labels}

    def allowed(self, prefix: list[int]) -> list[int]:
        n = len(prefix)
        return sorted({s[n] for s in self.seqs.values() if s[:n] == prefix and len(s) > n})

    def label(self, ids: list[int]) -> str | None:
        for l, s in self.seqs.items():
            if s == ids:
                return l
        return None


def pc_intent():
    import sys
    import torch
    sys.path.insert(0, str(HERE.parent / "speech")); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))
    import pc_asr
    from anulm.tasks.decide import labels
    _, mob, _, _, emb, tok, _ = pc_asr.load()
    trie = LabelTrie(tok, labels("massive-hi"))

    @torch.no_grad()
    def intent(q: str) -> str:
        ids = tok.encode(INTENT_PROMPT.format(m=q.strip())).ids
        mob.reset()
        logits = mob(emb[ids][None], torch.tensor([0]))
        pos, out = len(ids), []
        while True:
            ok = trie.allowed(out)
            nxt = ok[int(logits[0, ok].argmax())]
            out.append(nxt)
            if nxt == trie.eos:
                return trie.label(out)
            logits = mob(emb[[nxt]][None], torch.tensor([pos]))
            pos += 1
    return intent, tok


def main():
    import sys
    sys.path.insert(0, str(HERE.parent / "knowledge"))
    import knowledge as K
    intent, _ = pc_intent()
    pack = K.Pack.load()
    kb = pack.plan
    sets = sys.argv[1:] or ["commands.jsonl", "heldout.jsonl", "questions.jsonl", "safety.jsonl", "spoken.jsonl", "hinglish.jsonl", "gaps.jsonl"]
    rows = [json.loads(l) for f in sets for l in open(HERE / f, encoding="utf-8")]
    ok = 0
    out = []
    for r in rows:
        seen = {}

        def rec(q):
            seen[q] = intent(q)
            return seen[q]
        steps = plan(r["q"], rec, kb, calc)
        r = {**r, "intents": seen}
        got = "+".join(s.get("tool") or s["kind"] for s in steps)
        hit = got == r["tool"]
        if hit and r.get("args"):                     # expected arguments, where the set gives them
            a = steps[0].get("args", {})
            hit = all(a.get(k) == v for k, v in r["args"].items())
        ok += hit
        out.append({**r, "plan": steps})
        print(f"{'OK ' if hit else 'XX '}{r['id']} {r['q'][:50]:50} -> {got}  " +
              " | ".join(json.dumps(s.get("args", {}), ensure_ascii=False) + (f" missing {s['missing']}" if s.get("missing") else "")
                         for s in steps), flush=True)
    (HERE / "out").mkdir(exist_ok=True)
    text = "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    (HERE / "out" / "pc_plans.jsonl").write_text(text, encoding="utf-8")
    if not sys.argv[1:]:   # the app's golden plans: its unit test and on-phone check replay these
        (HERE.parent / "android/app/src/main/assets/agent_golden.jsonl").write_text(text, encoding="utf-8")
    print(f"\nplans with the right tools: {ok}/{len(rows)}")


if __name__ == "__main__":
    main()
