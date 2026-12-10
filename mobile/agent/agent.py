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
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Tool registry: what the app can do offline. "confirm": shown as a card the person taps.
TOOLS = {
    "set_alarm":    {"args": ["time"], "confirm": True, "desc": "Set an alarm in the phone's clock app"},
    "set_timer":    {"args": ["seconds"], "confirm": True, "desc": "Start a countdown timer"},
    "set_reminder": {"args": ["text", "when"], "confirm": True, "desc": "Add a calendar reminder"},
    "call":         {"args": ["number"], "confirm": True, "desc": "Open the dialler with a number"},
    "send_sms":     {"args": ["number", "text"], "confirm": True, "desc": "Open SMS with a drafted message"},
    "flashlight":   {"args": ["on"], "confirm": False, "desc": "Turn the torch on or off"},
    "volume":       {"args": ["direction"], "confirm": False, "desc": "Volume up, down or mute"},
    "datetime":     {"args": [], "confirm": False, "desc": "Tell the time and date"},
    "calculator":   {"args": ["expr"], "confirm": False, "desc": "Exact arithmetic"},
    "add_note":     {"args": ["text"], "confirm": False, "desc": "Save a note on this phone"},
    "show_notes":   {"args": [], "confirm": False, "desc": "Show saved notes"},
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

RULES = [  # (tool, pattern) -- checked in order; only patterns that are hard to misread.
    # Matched against `fold(q)`: lower case, Devanagari digits as 0-9, the nukta dropped (फ़ोन = फोन).
    ("set_timer", r"\btimer\b|टाइमर|countdown"),
    ("set_alarm", r"\balarm\b|wake me|अलार्म|उठा\s*(देना|दो)|जगा\s*(देना|दो)"),
    ("set_reminder", r"\bremind\b|reminder|याद\s*दिला"),
    # English call/SMS rules match a command only: the verb first ("Call…", "Please text…"), so
    # "someone on a call is asking…" or "I got a message from 98…" is not one.
    ("send_sms", LEAD + r"(send\s+(an?\s+)?(text|sms|message|msg)|text|sms|message|msg)\b.*(" + NUM + r")|" + NUM + r".*(मैसेज|संदेश|एसएमएस)\s*(भेजो|भेजें|भेज दो|करो)"),
    ("call", LEAD + r"(call|dial)\s+(" + NUM + r"|" + TOLL + r"|the\s+\w+|(?!(?:me|is|was|from|and|it|back|log|history|center|centre)\b)\w+)|" + LEAD + r"(phone|ring)\s+(" + NUM + r"|the\s+(police|ambulance|fire))|(कॉल|फोन)\s*(करो|करें|लगाओ|लगा दो|मिलाओ)"),
    ("add_note", r"\b(make|take|write|save)\s+(it\s+)?(as\s+)?(a\s+)?note\b|\b(put|add)\b.*\b(on|to)\s+(my\s+|the\s+)?(shopping\s+)?list\b|\bnote\s*(down|:)|नोट\s*(करो|कर लो|बनाओ|लिखो)|लिख\s*लो"),
    ("show_notes", r"\b(show|read|what('s| is) on)\b.*\b(notes?|list)\b|(नोट्स|लिस्ट|सूची)\s*(दिखाओ|बताओ|पढ़ो)"),
    ("flashlight", r"\b(torch|flashlight|flash light)\b|टॉर्च|फ्लैशलाइट"),
    ("volume", r"\b(volume|mute|unmute)\b|आवाज|वॉल्यूम|म्यूट"),
    ("datetime", r"what time is it|what('s| is) the time|(today'?s|what('s| is) the) date|what day is (it|today)"
                 r"|कितने बजे|कौन सा दिन|क्या तारीख|आज की तारीख|समय क्या"),
]
# A label for something that needs the internet or another app (weather, taxi, music) is believed
# only when the message names that thing; then it is said plainly, even when the knowledge pack has
# a passage on the topic (a monsoon passage is not today's weather). Without the word it is a
# question: "Why is the sky blue?" gets weather_query from the model.
OFFLINE_NO = [  # (label prefix, words that confirm it)
    ("weather_", r"weather|rain|forecast|temperature|humid|मौसम|बारिश|तापमान"),
    ("play_", r"\bplay\b|music|song|radio|podcast|audiobook|गाना|गाने|रेडियो|बजाओ|चलाओ"),
    ("music_", r"music|song|गाना|गाने"),
    ("takeaway_", r"order|deliver|pizza|food|swiggy|zomato|ऑर्डर|मंगा"),
    ("transport_", r"taxi|cab|uber|ola|ticket|book|train|bus|flight|traffic|टैक्सी|टिकट|बुक|ट्रेन|बस"),
    ("iot_coffee", r"coffee|कॉफी"), ("iot_cleaning", r"vacuum|clean|सफाई"),
    ("social_", r"facebook|twitter|instagram|whatsapp|post"), ("email_query", r"e-?mail|inbox|ईमेल"),
    ("news_", r"news|headline|खबर|समाचार"), ("qa_stock", r"stock|share price|sensex|nifty|शेयर"),
]
QUESTION = re.compile(r"\?|\bwhat should|\bhow (do|can|should)|\bis it safe|\bshould i\b|क्या करें|क्या करूँ|कैसे|चाहिए")
ASKS = re.compile(r"^\s*(what|why|how|who|whom|when|where|which|is|are|can|could|does|do|should|will|would)\b|\?|क्यों|कैसे|कौन|कब|कहाँ|कहां|क्या")
# A call or message about an OTP, PIN, password, CVV or KYC is answered with the safety card, never
# dialled or drafted: that is how these scams work.
SENSITIVE = re.compile(r"\b(otp|pin|password|passcode|cvv|kyc)\b|ओटीपी|पिन|पासवर्ड|केवाईसी")
ALWAYS_ASKED = ("datetime", "calculator", "show_notes")   # tools a question is the natural way to ask for
SPLIT = re.compile(r"\s+(?:and then|and also|then|and|और फिर|और|फिर|तथा)\s+", re.I)
REFER = re.compile(r"\b(it|that|this|the result|the answer)\b|इसे|उसे|यह|वह|नतीजा", re.I)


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
    day = 1 if re.search(r"\btomorrow\b|कल", s) else 0
    m = re.search(r"\b(\d{1,2})(?::|\.)(\d{2})\s*(am|pm|a\.m\.|p\.m\.)?", s) or \
        re.search(r"\b(\d{1,2})()\s*(am|pm|a\.m\.|p\.m\.|o'?clock|बजे)", s) or \
        re.search(r"(?:at|by|for|पर|को)\s+(\d{1,2})()(?!\d)(?!\s*(?:minute|min|hour|second|मिनट|घंटे|सेकंड|%|rupee|रुपये))", s)
    if not m:
        return None
    g = m.groups() + (None, None)
    h, mi, ap = int(g[0]), int(g[1] or 0), (g[2] or "").replace(".", "")
    if h > 23 or mi > 59:
        return None
    if ap in ("pm",) and h < 12:
        h += 12
    if ap in ("am",) and h == 12:
        h = 0
    if not ap or ap in ("बजे", "oclock", "o'clock"):
        if re.search(r"शाम|रात|evening|night|tonight|दोपहर|afternoon", s) and h < 12:
            h = h + 12 if not (re.search(r"रात|night", s) and h >= 10) else h
            if re.search(r"रात|night", s) and h == 12:
                h = 0
        elif re.search(r"सुबह|morning", s):
            pass
    return {"h": h, "m": mi, "day": day}


def find_seconds(q: str) -> int | None:
    s = norm_digits(q.lower())
    if re.search(r"half an? hour|आधे?\s*घंटे", s):
        return 1800
    total = 0
    for n, unit in re.findall(r"(\d+(?:\.\d+)?|" + "|".join(WORD_NUM) + r")\s*(hours?|hrs?|घंटे|घंटा|minutes?|mins?|मिनट|seconds?|secs?|सेकंड)", s):
        v = float(n) if n[0].isdigit() else WORD_NUM[n]
        total += v * (3600 if unit[0] in "hघ" else 60 if unit[0] in "mम" else 1)
    return int(total) or None


def after(q: str, words: str) -> str:
    m = re.search(words, q, re.I)
    return q[m.end():].strip(" :,.-\"'") if m else ""


def message_text(q: str) -> str:
    t = after(q, r"\b(saying|that says|that|telling)\b|\s+कि\s+")
    if not t:                                   # "SMS 98...: reached the station"
        m = re.search(NUM + r"\s*:\s*(.+)$", norm_digits(q))
        t = m.group(1).strip() if m else ""
    return t


def reminder_text(q: str) -> str:
    t = after(q, r"\bremind me (to|about|that)\b|\bremind me\b|reminder (to|for)\b")
    if not t:   # Hindi: "<what> की याद दिलाना" / "याद दिलाना कि <what>"
        m = re.search(r"(.+?)\s*(?:की|का|के)\s*याद\s*दिला", q)
        t = m.group(1) if m else after(q, r"याद\s*दिला\w*\s*(कि)?")
    t = re.sub(r"\b(tomorrow|today|tonight|at\s+\d{1,2}([:.]\d{2})?\s*(am|pm)?|in the (morning|evening))\b", "", t, flags=re.I)
    t = re.sub(r"(कल|आज|सुबह|शाम|रात|दोपहर|मुझे)\s*", "", t)
    t = re.sub(r"\d{1,2}\s*बजे", "", norm_digits(t))
    t = re.sub(r"\s+", " ", t).strip(" ,.")
    return re.sub(r"^(to|about|that)\s+", "", t, flags=re.I)


def note_text(q: str) -> str:
    t = after(q, r"\bnote\b\s*(down)?\s*:?|\badd\b|\bput\b|\bsave\b|नोट\s*(करो|कर लो|बनाओ|लिखो)?\s*:?|लिख\s*लो\s*:?")
    t = re.sub(r"\s*\b(to|in|on|as)\s+(my\s+|the\s+|a\s+)?(shopping\s+)?(list|notes?)\b.*$", "", t, flags=re.I)
    if re.search(r"(लिस्ट|सूची|नोट)\s*में", q):     # "मेरी लिस्ट में आटा और दाल जोड़ो"
        m = re.search(r"(?:लिस्ट|सूची|नोट)\s*में\s*(.+?)\s*(जोड़ो|डालो|लिखो|जोड़ दो)?$", q)
        if m:
            t = m.group(1)
    return t.strip(" ,.")


def words_to_ops(q: str) -> str:
    """'125 times 8' -> '125 * 8', so the calculator (Calc.solve) can read spoken arithmetic."""
    s = norm_digits(q)
    for pat, op in ((r"\b(times|into|multiplied by)\b|गुणा|गुणे", "*"), (r"\bdivided by\b|भाग", "/"),
                    (r"\bplus\b|जमा", "+"), (r"\bminus\b|घटा", "-")):
        s = re.sub(r"(?<=\d)\s*(?:" + pat + r")\s*(?=\d)", f" {op} ", s, flags=re.I)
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
                return str(eval(n.replace("^", "**"), {"__builtins__": {}}))
            except Exception:
                continue
    return None


def args_for(tool: str, q: str) -> dict:
    low = q.lower()
    if tool == "set_alarm":
        return {"time": find_time(q)}
    if tool == "set_timer":
        return {"seconds": find_seconds(q)}
    if tool == "set_reminder":
        when = find_time(q) or ({"day": 1} if re.search(r"\btomorrow\b|कल", fold(q)) else None)
        return {"text": reminder_text(q), "when": when}
    if tool == "call":
        return {"number": find_number(q)}
    if tool == "send_sms":
        return {"number": find_number(q), "text": message_text(q)}
    if tool == "flashlight":
        off = re.search(r"\boff\b|बंद|बुझा", low)
        return {"on": not off}
    if tool == "volume":
        d = "mute" if re.search(r"\bmute\b|silent|म्यूट|बंद", low) else \
            "down" if re.search(r"\b(down|lower|decrease|reduce)\b|कम|धीमी|धीरे", low) else "up"
        return {"direction": d}
    if tool == "calculator":
        return {"expr": words_to_ops(q)}
    if tool == "add_note":
        return {"text": note_text(q)}
    return {}


def missing(tool: str, args: dict) -> list[str]:
    return [a for a in TOOLS[tool]["args"] if args.get(a) in (None, "") and a not in ("on", "when")]


# ------------------------------------------------------------------ planning
def rule_tool(q: str) -> str | None:
    f = fold(q)
    for tool, pat in RULES:
        if re.search(pat, f):
            return tool
    return None


def label_tool(label: str, q: str = "") -> str:
    if label in LABEL_TOOL:
        return LABEL_TOOL[label]
    for prefix, words in OFFLINE_NO:
        if label.startswith(prefix) and re.search(words, fold(q)):
            return "unsupported"
    return "answer"


def plan_one(q: str, intent, kb_plan=None, calc=None) -> dict:
    """One command -> one step. intent(q) -> MASSIVE label (the model); kb_plan(q) -> the knowledge
    pack's plan dict or None; calc(q) -> exact result text or None."""
    tool = rule_tool(q)
    why = "rule"
    # A question that a rule happened to match ("Call 1800-180-1551 for what?") is answered when
    # the pack knows about it or the command's details are missing.
    if tool and tool not in ALWAYS_ASKED and QUESTION.search(fold(q)):
        if (kb_plan and (kb_plan(q) or {}).get("mode") in ("read", "card")) or missing(tool, args_for(tool, q)):
            return {"kind": "answer", "why": "question", "q": q}
    if tool in ("call", "send_sms") and SENSITIVE.search(fold(q)):
        return {"kind": "answer", "why": "safety", "q": q}
    # Safety first: a question the pack answers with a checked card ("someone wants my OTP on a
    # call, what should I do?") is answered, never turned into an action. A plain command that
    # mentions a safety topic ("call the ambulance", "remind me to take medicine") still acts.
    if kb_plan is not None and (tool is None or QUESTION.search(fold(q))):
        p = kb_plan(q)
        if p and p.get("mode") == "card":
            return {"kind": "answer", "why": "safety card", "q": q}
    label = None
    if tool is None:
        if calc is not None and calc(words_to_ops(q)) is not None:
            tool, why = "calculator", "calculator"
        else:
            label = intent(q)
            tool, why = label_tool(label, q), "model"
            # The model's tool guess stands only for a command: a question ("How do I make a
            # strong password?" -> email_querycontact) or one missing its details is answered.
            if tool in TOOLS and tool not in ALWAYS_ASKED and (ASKS.search(fold(q)) or missing(tool, args_for(tool, q))):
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


def plan(q: str, intent, kb_plan=None, calc=None) -> list[dict]:
    parts = [p.strip() for p in SPLIT.split(q.strip()) if p.strip()]
    if len(parts) > 1:
        steps = [plan_one(p, intent, kb_plan, calc) for p in parts]
        # Split only when every part is a command: "milk and eggs" or "salt and sugar" stay whole.
        if all(s["kind"] == "tool" or REFER.search(s["q"]) for s in steps) and sum(s["kind"] == "tool" for s in steps) >= 1 \
                and not all(s["kind"] == "tool" and s.get("tool") == steps[0].get("tool") == "add_note" for s in steps):
            for i, s in enumerate(steps):
                if i and REFER.search(s["q"]):
                    s["uses"] = i - 1                       # "add it to my notes": the previous result
                    if s.get("tool") == "add_note":        # the note is the previous step's result
                        s["args"]["text"] = ""
                        s.pop("missing", None)
            return steps
    return [plan_one(q, intent, kb_plan, calc)]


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
    sets = sys.argv[1:] or ["commands.jsonl", "heldout.jsonl", "questions.jsonl", "safety.jsonl"]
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
