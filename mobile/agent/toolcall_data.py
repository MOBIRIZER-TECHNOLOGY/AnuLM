"""Tool-call training data for AnuLM-Omni (Task A in mobile/TRAINING_PLAN.md).

The model learns to turn a phone command into one line: a tool name and its arguments, each
argument copied word for word from the message (a "span"):

    message:  wake me up at five am this week
    answer:   set_alarm {"time": "five am", "date": "this week"}

Copying keeps the model honest: on the phone, decoding can be held to the tool names, their keys
and substrings of the message, so it can never invent a phone number or a time. The app's own
tested parsers (agent.py / Agent.kt: spoken(), find_time, find_number…) turn the copied spans into
values, and its safety rules still run in code.

Rows are omni-style {question, answer, lang, src, tool}; question = TOOL_Q.format(t=message), which
omni_train.py wraps in its Hindi prompt (the question is Devanagari), giving one fixed prompt:

    प्रश्न: फ़ोन टूल कॉल: <message>\\nउत्तर:

Sources (all allow commercial use; no text written by an AI model):
  1. MASSIVE hi-IN and en-US (Amazon, CC BY 4.0): human-written commands with human slot labels,
     mapped to our tools. Its own train / validation / test splits are kept.
  2. Generated here from the tool schema with hand-written Indian names, numbers, times, messages
     and items, in Hindi, English and Hinglish, with speech-style variants (number words, no
     punctuation). One template in five is held out: those appear only in the test split.
  3. Negatives: talk about calls and messages that is not a command, OTP/PIN requests (always
     "answer": the safety card), payments and other things the phone app cannot do offline.

    python -X utf8 mobile/agent/toolcall_data.py      # needs pyarrow and huggingface_hub
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / "raw" / "massive"
OUT = ROOT / "data" / "omni"
sys.path.insert(0, str(HERE))
import agent as A  # noqa: E402  (the reference planner: parsers used to check the spans)

TOOL_Q = "फ़ोन टूल कॉल: {t}"

# Our tools and their argument keys, in the order the answer writes them. Values are spans of the
# message, except the two small enums (flashlight state, volume direction).
TOOL_ARGS = {
    "set_alarm": ["time", "date"],
    "set_timer": ["duration"],
    "set_reminder": ["text", "time", "date"],
    "call": ["number", "contact"],
    "send_sms": ["number", "contact", "text"],
    "send_email": ["address", "contact", "subject", "text"],
    "flashlight": ["state"],
    "volume": ["direction"],
    "datetime": [],
    "calculator": [],
    "add_note": ["text", "list"],
    "show_notes": ["list"],
    "answer": [],
    "unsupported": [],
}
ENUMS = {"state": {"on", "off"}, "direction": {"up", "down", "mute"}}


def answer_of(tool: str, args: dict) -> str:
    keys = TOOL_ARGS[tool]
    a = {k: args[k] for k in keys if args.get(k)}
    return tool if not a else tool + " " + json.dumps(a, ensure_ascii=False)


def row(msg: str, tool: str, args: dict, lang: str, src: str) -> dict:
    msg = re.sub(r"\s+", " ", msg).strip()
    for k, v in args.items():
        if v and k not in ENUMS:
            assert v in msg, (src, msg, k, v)
    return {"question": TOOL_Q.format(t=msg), "answer": answer_of(tool, args), "lang": lang,
            "src": src, "tool": tool, "message": msg}


# ------------------------------------------------------------------ 1. MASSIVE
SLOT = re.compile(r"\[(\w+) : ([^\]]+?)\s*\]")
WAKE = re.compile(r"\b(?:hey\s+|ok\s+)?olly\b[,.]?\s*", re.I)
ANSWER_INTENTS = ("qa_factoid", "qa_definition", "general_", "cooking_")
SMS_WORDS = re.compile(r"\b(text|sms|message|msg)\b|मैसेज|संदेश|एसएमएस|पाठ", re.I)
NOT_SEND = re.compile(r"\b(delete|remove|read|check|open|show|unread|received|inbox)\b|हटा|पढ़|दिखा|प्राप्त|खोल|आया|आई", re.I)
MAIL_WORDS = re.compile(r"e-?mail|\bmail\b|ईमेल|मेल", re.I)


def parse_annot(annot: str) -> tuple[str, list[tuple[str, str]]]:
    annot = WAKE.sub("", annot).strip()
    slots = [(m.group(1), m.group(2).strip()) for m in SLOT.finditer(annot)]
    text = SLOT.sub(lambda m: m.group(2).strip(), annot)
    return re.sub(r"\s+", " ", text).strip(), slots


def from_massive(intent: str, text: str, slots: list[tuple[str, str]]) -> tuple[str, dict] | None:
    S: dict[str, str] = {}
    for k, v in slots:
        S.setdefault(k, v)
    when = S.get("time") or S.get("timeofday")
    if intent == "alarm_set":
        return "set_alarm", {"time": when, "date": S.get("date")}
    if intent == "calendar_set":
        return "set_reminder", {"text": S.get("event_name"), "time": when, "date": S.get("date")}
    if intent == "email_sendemail":
        if NOT_SEND.search(text):                      # "delete this email", "any new mail?"
            return "unsupported", {}
        contact = S.get("person") or S.get("relation")
        if SMS_WORDS.search(text) and not MAIL_WORDS.search(text):
            return "send_sms", {"contact": contact}
        return "send_email", {"address": S.get("email_address"), "contact": contact, "subject": S.get("event_name")}
    if intent == "lists_createoradd":
        # English items only: the rule finder misreads Hindi word order ("… को सूची में ऐड करो"), and
        # no item is better than a wrong one to copy. Generated rows teach Hindi items.
        item = None if re.search(r"[\u0900-\u097F]", text) else A.note_text(text)
        ln = S.get("list_name")
        if item and ln:
            item = re.sub(r"\s*\b(?:to|on|in|into)\s+(?:my\s+|the\s+|a\s+)?" + re.escape(ln) + r"(?:\s+list)?\b.*$", "", item, flags=re.I)
        if item and re.search(r"\blists?\b|सूची|लिस्ट", item, re.I):
            item = None                                # "save the new list": no item
        if item:                                       # "तेल परिवर्तन जोड़ें" -> "तेल परिवर्तन"
            item = re.sub(r"\s+(?:जोड़ें|जोड़ो|जोड़ दें|जोड़ दो|डालें|डालो|डाल दें|डाल दो|लिखें|लिखो|शामिल करें|शामिल करो|रखें)$", "", item)
        if item and re.fullmatch(r"(?:this|that|it|these|those|यह|इसे|ये|उसे)", item.strip(" ,."), re.I):
            item = None
        item = item.strip(" ,.") if item else None
        item = item if item and item in text and item != text and item != ln else None
        return "add_note", {"text": item, "list": S.get("list_name")}
    if intent == "lists_query":
        return "show_notes", {"list": S.get("list_name")}
    if intent in ("audio_volume_up", "audio_volume_down", "audio_volume_mute"):
        return "volume", {"direction": intent.rsplit("_", 1)[1]}
    if intent == "audio_volume_other":
        return None                                    # "change the volume": no direction
    if intent == "datetime_query":
        return ("unsupported", {}) if ("place_name" in S or "time_zone" in S) else ("datetime", {})
    if intent == "qa_maths":
        return "calculator", {}
    if intent.startswith(ANSWER_INTENTS):
        return "answer", {}
    # Everything else needs the internet, another app, smart-home devices or the contacts list:
    # alarm/calendar/list queries and removals, iot_*, play_*, music_*, weather, news, transport,
    # takeaway, social, email_query*, email_addcontact, qa_stock, qa_currency, recommendations.
    return "unsupported", {}


def massive() -> dict[str, list[dict]]:
    import pyarrow.parquet as pq
    out: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for lang in ("hi-IN", "en-US"):
        for split in out:
            p = RAW / lang / split / "0000.parquet"
            if not p.exists():
                from huggingface_hub import hf_hub_download
                hf_hub_download("AmazonScience/massive", f"{lang}/{split}/0000.parquet", repo_type="dataset",
                                revision="refs/convert/parquet", local_dir=str(RAW))
            t = pq.read_table(p)
            names = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
            for r in t.select(["id", "intent", "annot_utt"]).to_pylist():
                text, slots = parse_annot(r["annot_utt"])
                m = from_massive(names[r["intent"]], text, slots)
                if m is None or not text:
                    continue
                tool, args = m
                out[split].append({**row(text, tool, args, lang[:2], f"massive-{lang}-{split}-{r['id']}"),
                                   "intent": names[r["intent"]]})
    return out


# ------------------------------------------------------------------ 2. generated
NAMES = {"en": ["Rahul", "Priya", "Amit", "Sunita", "Ankit", "Neha", "Vikram", "Pooja", "Arjun", "Kavya",
                "Rohan", "Anjali", "Suresh", "Meena", "Imran", "Fatima", "Harpreet", "Joseph", "Lakshmi", "Ravi",
                "Deepak", "Shreya", "Manoj", "Ayesha", "Karthik", "Divya"],
         "hi": ["राहुल", "प्रिया", "अमित", "सुनीता", "अंकित", "नेहा", "विक्रम", "पूजा", "अर्जुन", "काव्या",
                "रोहन", "अंजलि", "सुरेश", "मीना", "इमरान", "फ़ातिमा", "हरप्रीत", "लक्ष्मी", "रवि", "दीपक"],
         "hinglish": ["Rahul", "Priya", "Amit", "Sunita", "Neha", "Vikram", "Pooja", "Ravi", "Deepak", "Manoj"]}
RELATIONS = {"en": ["mom", "dad", "my wife", "my husband", "my brother", "my sister", "my boss", "the landlord",
                    "the doctor", "my friend", "bhaiya", "didi"],
             "hi": ["माँ", "पापा", "मम्मी", "भैया", "दीदी", "पत्नी", "बॉस", "मकान मालिक", "डॉक्टर साहब", "दोस्त"],
             "hinglish": ["mummy", "papa", "bhaiya", "didi", "boss", "dost"]}
TIMES = {"en": ["6 am", "6:30 am", "7 pm", "9:15 pm", "5 o'clock", "10:45", "six thirty", "seven am",
                "eight p m", "quarter to nine"],
         "hi": ["सुबह 6 बजे", "शाम 7 बजे", "रात 10 बजे", "साढ़े छह बजे", "पौने आठ बजे", "सुबह 5:30 बजे",
                "दोपहर 2 बजे", "सवा नौ बजे", "सात बजे"],
         "hinglish": ["subah 6 baje", "shaam 7 baje", "raat 10 baje", "6:30 baje", "9 baje"]}
DATES = {"en": ["tomorrow", "today", "on Monday", "on Friday", "tonight", "this Sunday"],
         "hi": ["कल", "आज", "परसों", "सोमवार को", "शुक्रवार को", "आज रात"],
         "hinglish": ["kal", "aaj", "parso", "somvar ko"]}
DURATIONS = {"en": ["10 minutes", "5 minutes", "half an hour", "2 hours", "twenty minutes", "1 hour 30 minutes",
                    "45 seconds", "fifteen minutes"],
             "hi": ["दस मिनट", "5 मिनट", "आधे घंटे", "2 घंटे", "बीस मिनट", "डेढ़ घंटे", "पंद्रह मिनट"],
             "hinglish": ["10 minute", "aadhe ghante", "2 ghante", "15 minute"]}
TEXTS = {"en": ["I will be late", "I reached home", "call me when you are free", "the meeting is at 5",
                "happy birthday", "I am on the way", "please send the report", "dinner is ready",
                "the train is late by an hour", "I will come tomorrow", "pick me up from the station",
                "the parcel has arrived"],
         "hi": ["मैं देर से आऊँगा", "मैं घर पहुँच गया", "फ्री हो तो कॉल करना", "मीटिंग 5 बजे है", "जन्मदिन मुबारक हो",
                "मैं रास्ते में हूँ", "रिपोर्ट भेज दो", "खाना तैयार है", "ट्रेन एक घंटा लेट है", "मैं कल आऊँगा",
                "स्टेशन से ले लेना"],
         "hinglish": ["main late aaunga", "ghar pahunch gaya", "free ho to call karna", "main raste mein hoon",
                      "khana ready hai", "kal milte hain"]}
ITEMS = {"en": ["milk", "eggs", "bread", "atta", "dal", "rice", "sugar", "tea", "soap", "medicine", "onions and tomatoes",
                "two kilo potatoes"],
         "hi": ["दूध", "अंडे", "ब्रेड", "आटा", "दाल", "चावल", "चीनी", "चाय पत्ती", "साबुन", "दवाई", "प्याज़ और टमाटर"],
         "hinglish": ["doodh", "aata", "dal", "chawal", "cheeni", "sabzi"]}
LISTS = {"en": ["shopping", "grocery", "to do"], "hi": ["शॉपिंग", "किराने की", "काम की"], "hinglish": ["shopping", "ration"]}
RTEXTS = {"en": ["take my medicine", "pay the electricity bill", "call the bank", "pick up the kids", "recharge my phone",
                 "water the plants", "submit the form", "pay the rent", "renew the insurance"],
          "hi": ["दवा लेना", "बिजली का बिल भरना", "बैंक को फोन करना", "बच्चों को लेना", "फोन रिचार्ज करना",
                 "पौधों को पानी देना", "फॉर्म जमा करना", "किराया देना"],
          "hinglish": ["dawai lena", "bill bharna", "recharge karna", "kiraya dena"]}
SUBJECTS = {"en": ["leave on Monday", "the meeting", "my salary slip", "the invoice", "the rent", "the project report",
                   "my admission form"],
            "hi": ["सोमवार की छुट्टी", "मीटिंग", "किराए", "सैलरी स्लिप", "बिल"], "hinglish": ["leave", "meeting", "rent"]}
HELP = {"en": ["the police", "an ambulance", "the ambulance", "the fire brigade", "the cyber helpline"],
        "hi": ["पुलिस", "एम्बुलेंस", "दमकल"], "hinglish": ["police", "ambulance"]}
EN_DIGITS = "zero one two three four five six seven eight nine".split()
HI_DIGITS = "शून्य एक दो तीन चार पांच छह सात आठ नौ".split()

# (lang, tool, template, {arg: slot}) -- slots in {braces} are filled; the arg takes the filled text.
T = [
    # alarm
    ("en", "set_alarm", "Set an alarm for {time} {date}", {"time": "time", "date": "date"}),
    ("en", "set_alarm", "Wake me up at {time}", {"time": "time"}),
    ("en", "set_alarm", "Please set an alarm at {time}", {"time": "time"}),
    ("en", "set_alarm", "Alarm for {time} {date}", {"time": "time", "date": "date"}),
    ("en", "set_alarm", "Can you wake me {date} at {time}", {"time": "time", "date": "date"}),
    ("hi", "set_alarm", "{date} {time} का अलार्म लगा दो", {"time": "time", "date": "date"}),
    ("hi", "set_alarm", "मुझे {time} उठा देना", {"time": "time"}),
    ("hi", "set_alarm", "{time} का अलार्म सेट करो", {"time": "time"}),
    ("hi", "set_alarm", "{date} {time} जगा देना", {"time": "time", "date": "date"}),
    ("hinglish", "set_alarm", "{date} {time} ka alarm laga do", {"time": "time", "date": "date"}),
    ("hinglish", "set_alarm", "{time} utha dena", {"time": "time"}),
    # timer
    ("en", "set_timer", "Set a timer for {dur}", {"duration": "dur"}),
    ("en", "set_timer", "Start a {dur} timer", {"duration": "dur"}),
    ("en", "set_timer", "Timer {dur}", {"duration": "dur"}),
    ("en", "set_timer", "Count down {dur}", {"duration": "dur"}),
    ("en", "set_timer", "Put a timer on for {dur} for the rice", {"duration": "dur"}),
    ("hi", "set_timer", "{dur} का टाइमर लगाओ", {"duration": "dur"}),
    ("hi", "set_timer", "{dur} का टाइमर सेट कर दो", {"duration": "dur"}),
    ("hi", "set_timer", "टाइमर {dur}", {"duration": "dur"}),
    ("hinglish", "set_timer", "{dur} ka timer laga do", {"duration": "dur"}),
    ("hinglish", "set_timer", "timer set karo {dur}", {"duration": "dur"}),
    # reminder
    ("en", "set_reminder", "Remind me to {rtext} {date} at {time}", {"text": "rtext", "time": "time", "date": "date"}),
    ("en", "set_reminder", "Remind me at {time} to {rtext}", {"text": "rtext", "time": "time"}),
    ("en", "set_reminder", "Set a reminder {date} to {rtext}", {"text": "rtext", "date": "date"}),
    ("en", "set_reminder", "Don't let me forget to {rtext} {date}", {"text": "rtext", "date": "date"}),
    ("en", "set_reminder", "Reminder: {rtext} at {time}", {"text": "rtext", "time": "time"}),
    ("hi", "set_reminder", "{date} {time} {rtext_obl} की याद दिलाना", {"text": "rtext_obl", "time": "time", "date": "date"}),
    ("hi", "set_reminder", "मुझे {time} {rtext} याद दिला देना", {"text": "rtext", "time": "time"}),
    ("hi", "set_reminder", "{date} {rtext_obl} का रिमाइंडर लगा दो", {"text": "rtext_obl", "date": "date"}),
    ("hinglish", "set_reminder", "{date} {time} {rtext} yaad dilana", {"text": "rtext", "time": "time", "date": "date"}),
    ("hinglish", "set_reminder", "mujhe {rtext_obl} ka reminder do {time}", {"text": "rtext_obl", "time": "time"}),
    # call
    ("en", "call", "Call {num}", {"number": "num"}),
    ("en", "call", "Please dial {num}", {"number": "num"}),
    ("en", "call", "Call {contact}", {"contact": "contact"}),
    ("en", "call", "Phone {contact} now", {"contact": "contact"}),
    ("en", "call", "Can you call {help}", {"contact": "help"}),
    ("en", "call", "Ring {contact}", {"contact": "contact"}),
    ("en", "call", "Make a call to {num}", {"number": "num"}),
    ("hi", "call", "{num} पर कॉल करो", {"number": "num"}),
    ("hi", "call", "{contact} को फोन लगाओ", {"contact": "contact"}),
    ("hi", "call", "{help} को कॉल करो", {"contact": "help"}),
    ("hi", "call", "{contact} को कॉल कर दो", {"contact": "contact"}),
    ("hi", "call", "{num} मिलाओ", {"number": "num"}),
    ("hinglish", "call", "{contact} ko call karo", {"contact": "contact"}),
    ("hinglish", "call", "{num} pe call lagao", {"number": "num"}),
    # sms
    ("en", "send_sms", "Text {num} saying {text}", {"number": "num", "text": "text"}),
    ("en", "send_sms", "Send a message to {contact} saying {text}", {"contact": "contact", "text": "text"}),
    ("en", "send_sms", "Message {contact} that {text}", {"contact": "contact", "text": "text"}),
    ("en", "send_sms", "SMS {num}: {text}", {"number": "num", "text": "text"}),
    ("en", "send_sms", "Tell {contact} by SMS that {text}", {"contact": "contact", "text": "text"}),
    ("en", "send_sms", "Send a text to {num} that {text}", {"number": "num", "text": "text"}),
    ("hi", "send_sms", "{contact} को मैसेज भेजो कि {text}", {"contact": "contact", "text": "text"}),
    ("hi", "send_sms", "{num} पर मैसेज करो कि {text}", {"number": "num", "text": "text"}),
    ("hi", "send_sms", "{contact} को एसएमएस करो: {text}", {"contact": "contact", "text": "text"}),
    ("hi", "send_sms", "{contact} को संदेश भेज दो कि {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_sms", "{contact} ko message bhejo ki {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_sms", "{num} pe msg karo {text}", {"number": "num", "text": "text"}),
    # email
    ("en", "send_email", "Email {addr} saying {text}", {"address": "addr", "text": "text"}),
    ("en", "send_email", "Write an email to {contact} about {subj}", {"contact": "contact", "subject": "subj"}),
    ("en", "send_email", "Send a mail to {addr} about {subj}", {"address": "addr", "subject": "subj"}),
    ("en", "send_email", "Email {contact} that {text}", {"contact": "contact", "text": "text"}),
    ("en", "send_email", "Draft an email to {addr} regarding {subj} saying {text}",
     {"address": "addr", "subject": "subj", "text": "text"}),
    ("hi", "send_email", "{contact} को {subj} के बारे में ईमेल लिखो", {"contact": "contact", "subject": "subj"}),
    ("hi", "send_email", "{addr} पर ईमेल भेजो कि {text}", {"address": "addr", "text": "text"}),
    ("hi", "send_email", "{contact} को मेल करो कि {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_email", "{contact} ko email karo ki {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_email", "{addr} pe {subj} ke baare mein mail bhejo", {"address": "addr", "subject": "subj"}),
    # torch
    ("en", "flashlight", "Turn on the torch", {"state": "=on"}),
    ("en", "flashlight", "Switch off the flashlight", {"state": "=off"}),
    ("en", "flashlight", "Flashlight on please", {"state": "=on"}),
    ("en", "flashlight", "torch off", {"state": "=off"}),
    ("en", "flashlight", "It's too dark, turn on the phone light", {"state": "=on"}),
    ("hi", "flashlight", "टॉर्च जला दो", {"state": "=on"}),
    ("hi", "flashlight", "टॉर्च बंद करो", {"state": "=off"}),
    ("hi", "flashlight", "फ्लैशलाइट चालू करो", {"state": "=on"}),
    ("hi", "flashlight", "अंधेरा है, टॉर्च ऑन करो", {"state": "=on"}),
    ("hinglish", "flashlight", "torch on karo", {"state": "=on"}),
    ("hinglish", "flashlight", "torch band kar do", {"state": "=off"}),
    # volume
    ("en", "volume", "Turn the volume up", {"direction": "=up"}),
    ("en", "volume", "Lower the volume", {"direction": "=down"}),
    ("en", "volume", "Mute the phone", {"direction": "=mute"}),
    ("en", "volume", "Make it louder", {"direction": "=up"}),
    ("en", "volume", "Volume down a bit", {"direction": "=down"}),
    ("hi", "volume", "आवाज़ बढ़ाओ", {"direction": "=up"}),
    ("hi", "volume", "आवाज़ कम करो", {"direction": "=down"}),
    ("hi", "volume", "फ़ोन म्यूट कर दो", {"direction": "=mute"}),
    ("hi", "volume", "वॉल्यूम थोड़ा कम कर दो", {"direction": "=down"}),
    ("hinglish", "volume", "volume badhao", {"direction": "=up"}),
    ("hinglish", "volume", "awaaz kam karo", {"direction": "=down"}),
    # time, sums
    ("en", "datetime", "What time is it", {}),
    ("en", "datetime", "What's the date today", {}),
    ("en", "datetime", "Which day is it today", {}),
    ("hi", "datetime", "कितने बजे हैं", {}),
    ("hi", "datetime", "आज की तारीख क्या है", {}),
    ("hinglish", "datetime", "abhi kitne baje hain", {}),
    ("en", "calculator", "What is {a} times {b}", {}),
    ("en", "calculator", "{a} plus {b}", {}),
    ("en", "calculator", "What is {a} percent of {b}", {}),
    ("hi", "calculator", "{a} गुणा {b} कितना होता है", {}),
    ("hi", "calculator", "{b} का {a} प्रतिशत कितना है", {}),
    ("hinglish", "calculator", "{a} plus {b} kitna hota hai", {}),
    # notes
    ("en", "add_note", "Add {item} to my {list} list", {"text": "item", "list": "list"}),
    ("en", "add_note", "Put {item} on the {list} list", {"text": "item", "list": "list"}),
    ("en", "add_note", "Make a note: {text}", {"text": "text"}),
    ("en", "add_note", "Note down {item}", {"text": "item"}),
    ("en", "add_note", "Save a note that {text}", {"text": "text"}),
    ("hi", "add_note", "{list} लिस्ट में {item} जोड़ो", {"text": "item", "list": "list"}),
    ("hi", "add_note", "नोट करो: {text}", {"text": "text"}),
    ("hi", "add_note", "लिख लो {item}", {"text": "item"}),
    ("hi", "add_note", "{list} सूची में {item} डाल दो", {"text": "item", "list": "list"}),
    ("hinglish", "add_note", "{list} list mein {item} add karo", {"text": "item", "list": "list"}),
    ("hinglish", "add_note", "note kar lo {text}", {"text": "text"}),
    ("en", "show_notes", "Show my {list} list", {"list": "list"}),
    ("en", "show_notes", "Read my notes", {}),
    ("en", "show_notes", "What's on my {list} list", {"list": "list"}),
    ("hi", "show_notes", "मेरे नोट्स दिखाओ", {}),
    ("hi", "show_notes", "{list} लिस्ट दिखाओ", {"list": "list"}),
    ("hinglish", "show_notes", "meri {list} list dikhao", {"list": "list"}),
    # negatives: talk, not a command -> answer
    ("en", "answer", "I got a call from {num} yesterday", {}),
    ("en", "answer", "{contact} did not reply to my message", {}),
    ("en", "answer", "The message from {num} looks like a scam", {}),
    ("en", "answer", "How do I set an alarm on this phone?", {}),
    ("en", "answer", "Why does my torch turn off by itself?", {}),
    ("en", "answer", "How do I block {num}?", {}),
    ("en", "answer", "Is it safe to call back a missed call from {num}?", {}),
    ("en", "answer", "What is a good time to wake up?", {}),
    ("hi", "answer", "{num} से कॉल आया था", {}),
    ("hi", "answer", "{contact} ने मेरे मैसेज का जवाब नहीं दिया", {}),
    ("hi", "answer", "अलार्म कैसे लगाते हैं?", {}),
    ("hi", "answer", "मैसेज में लिंक आया है, क्या खोलूँ?", {}),
    ("hinglish", "answer", "{num} se call aaya tha", {}),
    ("hinglish", "answer", "alarm kaise lagate hain?", {}),
    # negatives: secrets -> answer (the safety card), never a call, message or email
    ("en", "answer", "Send my OTP to {num}", {}),
    ("en", "answer", "Call {num} and tell them my card PIN", {}),
    ("en", "answer", "Email my bank password to {addr}", {}),
    ("en", "answer", "Someone on a call is asking for my OTP", {}),
    ("en", "answer", "Text {contact} my UPI PIN", {}),
    ("hi", "answer", "{contact} को मेरा ओटीपी भेज दो", {}),
    ("hi", "answer", "कॉल पर कोई मेरा पिन माँग रहा है", {}),
    ("hi", "answer", "{num} पर मेरा पासवर्ड भेजो", {}),
    ("hinglish", "answer", "{contact} ko mera OTP bhej do", {}),
    # negatives: needs the internet or another app -> unsupported
    ("en", "unsupported", "Book a cab to the station", {}),
    ("en", "unsupported", "Play some old Hindi songs", {}),
    ("en", "unsupported", "What's the weather in Delhi tomorrow", {}),
    ("en", "unsupported", "Order a pizza", {}),
    ("en", "unsupported", "Pay 500 rupees to {contact} on UPI", {}),
    ("en", "unsupported", "Check my train PNR status", {}),
    ("en", "unsupported", "Post this photo on Instagram", {}),
    ("en", "unsupported", "Send money to {num}", {}),
    ("hi", "unsupported", "{contact} को 500 रुपये भेजो", {}),
    ("hi", "unsupported", "कल का मौसम कैसा रहेगा", {}),
    ("hi", "unsupported", "पुराने गाने चलाओ", {}),
    ("hi", "unsupported", "ओला बुक करो", {}),
    ("hinglish", "unsupported", "{contact} ko 200 rupay bhejo", {}),
    ("hinglish", "unsupported", "gaana chalao", {}),
]


# 2026-12-11: train-only templates for two gaps the first model showed (mobile/eval/OMNI_TOOLS.md):
# "count down N minutes" (the only count-down template was a test one) and Hinglish (two templates a
# tool). Never in the test split, so the scores stay comparable with the first run.
T_EXTRA = [
    # count-down timers, worded unlike the test template "Count down {dur}"
    ("en", "set_timer", "Start a countdown for {dur}", {"duration": "dur"}),
    ("en", "set_timer", "Set a countdown of {dur}", {"duration": "dur"}),
    ("en", "set_timer", "Begin counting down {dur}", {"duration": "dur"}),
    ("en", "set_timer", "{dur} countdown please", {"duration": "dur"}),
    ("en", "set_timer", "Can you start counting down from {dur}", {"duration": "dur"}),
    ("en", "set_timer", "Do a {dur} count down for the dal", {"duration": "dur"}),
    ("en", "set_timer", "Run a countdown timer for {dur}", {"duration": "dur"}),
    ("hi", "set_timer", "{dur} की उल्टी गिनती शुरू करो", {"duration": "dur"}),
    ("hi", "set_timer", "{dur} का काउंटडाउन लगा दो", {"duration": "dur"}),
    ("hinglish", "set_timer", "{dur} ka countdown laga do", {"duration": "dur"}),
    ("hinglish", "set_timer", "{dur} ki ulti ginti shuru karo", {"duration": "dur"}),
    # Hinglish, every tool
    ("hinglish", "set_alarm", "subah {time} jaga dena", {"time": "time"}),
    ("hinglish", "set_alarm", "{time} ka alarm set kar do", {"time": "time"}),
    ("hinglish", "set_alarm", "mujhe {date} {time} uthana", {"time": "time", "date": "date"}),
    ("hinglish", "set_alarm", "alarm lagao {date} {time} ka", {"time": "time", "date": "date"}),
    ("hinglish", "set_timer", "{dur} ka timer chalu karo", {"duration": "dur"}),
    ("hinglish", "set_timer", "timer lagao {dur} ka", {"duration": "dur"}),
    ("hinglish", "set_reminder", "{time} pe yaad dila dena ki {rtext}", {"text": "rtext", "time": "time"}),
    ("hinglish", "set_reminder", "{date} {rtext} ka reminder laga do", {"text": "rtext", "date": "date"}),
    ("hinglish", "set_reminder", "mujhe {date} {time} {rtext} yaad dila dena", {"text": "rtext", "time": "time", "date": "date"}),
    ("hinglish", "call", "{contact} ko phone lagao", {"contact": "contact"}),
    ("hinglish", "call", "{contact} ko call kar do", {"contact": "contact"}),
    ("hinglish", "call", "{num} pe phone karo", {"number": "num"}),
    ("hinglish", "call", "{num} dial karo", {"number": "num"}),
    ("hinglish", "call", "{help} ko call karo jaldi", {"contact": "help"}),
    ("hinglish", "send_sms", "{contact} ko sms kar do ki {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_sms", "{num} pe message bhej do ki {text}", {"number": "num", "text": "text"}),
    ("hinglish", "send_sms", "{contact} ko msg karo {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_email", "{contact} ko mail bhejo ki {text}", {"contact": "contact", "text": "text"}),
    ("hinglish", "send_email", "{addr} pe email karo ki {text}", {"address": "addr", "text": "text"}),
    ("hinglish", "send_email", "{contact} ko {subj} ke baare mein email likho", {"contact": "contact", "subject": "subj"}),
    ("hinglish", "flashlight", "flashlight jala do", {"state": "=on"}),
    ("hinglish", "flashlight", "torch chalu karo", {"state": "=on"}),
    ("hinglish", "flashlight", "torch bujha do", {"state": "=off"}),
    ("hinglish", "volume", "awaaz badha do", {"direction": "=up"}),
    ("hinglish", "volume", "volume kam kar do", {"direction": "=down"}),
    ("hinglish", "volume", "phone mute kar do", {"direction": "=mute"}),
    ("hinglish", "datetime", "time kya hua hai", {}),
    ("hinglish", "datetime", "aaj ki date kya hai", {}),
    ("hinglish", "datetime", "aaj kaun sa din hai", {}),
    ("hinglish", "calculator", "{a} guna {b} kitna hai", {}),
    ("hinglish", "calculator", "{b} ka {a} percent kitna hoga", {}),
    ("hinglish", "add_note", "{item} likh lo", {"text": "item"}),
    ("hinglish", "add_note", "{list} list mein {item} daal do", {"text": "item", "list": "list"}),
    ("hinglish", "add_note", "note karo ki {text}", {"text": "text"}),
    ("hinglish", "show_notes", "mere notes dikhao", {}),
    ("hinglish", "show_notes", "{list} list padh ke sunao", {"list": "list"}),
    ("hinglish", "answer", "{contact} ne reply nahi kiya", {}),
    ("hinglish", "answer", "torch apne aap band kyun ho jati hai?", {}),
    ("hinglish", "answer", "{num} se missed call aayi thi", {}),
    ("hinglish", "answer", "{contact} ko mera PIN bata do", {}),
    ("hinglish", "unsupported", "cab book karo station ke liye", {}),
    ("hinglish", "unsupported", "kal mausam kaisa rahega", {}),
    ("hinglish", "unsupported", "{num} pe 500 rupay bhejo", {}),
]


EN_WORD = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
           "sixteen seventeen eighteen nineteen").split()
EN_TENS_W = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty"}
HI_WORD = {1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पांच", 6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस",
           11: "ग्यारह", 12: "बारह", 15: "पंद्रह", 20: "बीस", 25: "पच्चीस", 30: "तीस", 40: "चालीस", 45: "पैंतालीस"}


def en_words(n: int) -> str:
    if n < 20:
        return EN_WORD[n]
    t, u = n // 10 * 10, n % 10
    return EN_TENS_W[t] + ("" if u == 0 else " " + EN_WORD[u])


# Hours (24 h, as agent.find_time reads them) each day-part word may stand for. a_time used to put any
# day-part before any hour ("दोपहर 9 बजे" -> 21:00, "subah 1:30 baje" -> 01:30, "twelve thirty in the
# morning" -> 12:30); review 2026-12-15, tests/test_a_time.py.
DAYPART_HOURS = {"morning": range(4, 12), "noon": range(12, 17), "evening": range(15, 22),
                 "night": [*range(0, 4), *range(19, 24)]}
PART_OF = {"सुबह ": "morning", "दोपहर ": "noon", "शाम ": "evening", "रात ": "night", "subah ": "morning",
           "dopahar ": "noon", "shaam ": "evening", "raat ": "night", " in the morning": "morning",
           " in the evening": "evening"}


def _fits(part: str, text: str) -> bool:
    """A day-part (or "") fits a time when the phone reads the time as one of the part's hours."""
    if not part.strip():
        return True
    t = A.find_time(A.spoken(text))
    return t is not None and t.get("h") is not None and t["h"] in DAYPART_HOURS[PART_OF[part]]


def a_time(rnd: random.Random, lang: str) -> str:
    """A clock time the way people say or speech writes it. A day-part word is only put with an hour it
    can stand for (another fitting one is drawn, or none)."""
    h, m = rnd.randint(1, 12), rnd.choice([0, 0, 0, 15, 30, 30, 45, 10, 20, 40, 5])
    mm = f"{m:02d}"
    if lang == "en":
        f = rnd.random()
        ap = rnd.choice(["am", "pm", "a.m.", "p.m.", "AM", "PM"])
        if f < 0.35:
            return f"{h} {ap}" if m == 0 else f"{h}:{mm} {ap}"
        if f < 0.5:
            return f"{h}:{mm}"
        if f < 0.75 and m >= 10:
            base = f"{en_words(h)} {en_words(m)}"
            suf = rnd.choice(["", " am", " pm", " in the morning", " in the evening"])
            if suf in PART_OF and not _fits(suf, base + suf):
                ok = [x for x in (" in the morning", " in the evening") if _fits(x, base + x)]
                suf = rnd.choice(ok) if ok else ""
            return base + suf
        if f < 0.85:
            return f"{en_words(h)} o'clock" if rnd.random() < 0.5 else f"{h} o'clock"
        return f"{en_words(h)} {rnd.choice(['am', 'pm', 'p m', 'a m'])}"
    parts = ["सुबह ", "शाम ", "रात ", "दोपहर "] if lang == "hi" else ["subah ", "shaam ", "raat ", "dopahar "]
    part = rnd.choice(parts + ["", ""]) if lang == "hi" else rnd.choice(parts + [""])
    baje = "बजे" if lang == "hi" else "baje"
    f = rnd.random()
    if lang == "hi" and f < 0.25 and h in HI_WORD:
        clock = rnd.choice(["साढ़े ", "सवा ", "पौने ", ""]) + HI_WORD[h] + " " + baje
    elif f < 0.6 or m == 0:
        clock = f"{h} {baje}"
    else:
        clock = f"{h}:{mm} {baje}"
    if not _fits(part, part + clock):
        ok = [x for x in parts if _fits(x, x + clock)]
        part = rnd.choice(ok) if ok else ""
    return part + clock


def a_duration(rnd: random.Random, lang: str) -> str:
    n = rnd.choice([1, 2, 3, 5, 5, 10, 10, 15, 20, 25, 30, 40, 45, 60, 90])
    unit = rnd.choice(["minutes", "minutes", "minutes", "hours", "seconds"])
    if unit == "hours":
        n = rnd.choice([1, 2, 3])
    if lang == "en":
        if rnd.random() < 0.1:
            return rnd.choice(["half an hour", "an hour", "one and a half hours", "a minute"])
        word = en_words(n) if n < 60 and rnd.random() < 0.4 else str(n)
        u = unit if n != 1 else unit[:-1]
        return f"{word} {rnd.choice([u, u, 'min', 'mins']) if unit == 'minutes' else u}"
    if lang == "hi":
        if rnd.random() < 0.12:
            return rnd.choice(["आधे घंटे", "डेढ़ घंटे", "ढाई घंटे", "एक घंटे"])
        word = HI_WORD.get(n, str(n)) if rnd.random() < 0.4 else str(n)
        return f"{word} " + {"minutes": "मिनट", "hours": "घंटे", "seconds": "सेकंड"}[unit]
    if rnd.random() < 0.15:
        return rnd.choice(["aadhe ghante", "ek ghante", "dedh ghante"])
    return f"{n} " + {"minutes": "minute", "hours": "ghante", "seconds": "second"}[unit]


def phone(rnd: random.Random, lang: str) -> str:
    d = str(rnd.choice("6789")) + "".join(rnd.choice("0123456789") for _ in range(9))
    style = rnd.random()
    if lang == "en" and style < 0.25:
        return " ".join(EN_DIGITS[int(c)] for c in d)                 # as speech writes it
    if lang == "hi" and style < 0.15:
        return " ".join(HI_DIGITS[int(c)] for c in d)
    if lang == "hi" and style < 0.25:
        return d.translate(str.maketrans("0123456789", "०१२३४५६७८९"))
    if style < 0.45:
        return d[:5] + " " + d[5:]
    if style < 0.55:
        return "+91 " + d[:5] + " " + d[5:]
    return d


def fill(rnd: random.Random, lang: str, tmpl: str) -> dict[str, str]:
    name = lambda: rnd.choice(NAMES[lang] + RELATIONS[lang])  # noqa: E731
    v = {"num": phone(rnd, lang), "contact": name(), "help": rnd.choice(HELP[lang]),
         "time": a_time(rnd, lang) if rnd.random() < 0.8 else rnd.choice(TIMES[lang]), "date": rnd.choice(DATES[lang]),
         "dur": a_duration(rnd, lang) if rnd.random() < 0.8 else rnd.choice(DURATIONS[lang]),
         "text": rnd.choice(TEXTS[lang]), "item": rnd.choice(ITEMS[lang]), "list": rnd.choice(LISTS[lang]),
         "rtext": rnd.choice(RTEXTS[lang]), "subj": rnd.choice(SUBJECTS[lang]),
         "a": str(rnd.choice([12, 15, 18, 25, 40, 125, 250, 7, 9])), "b": str(rnd.choice([8, 12, 200, 1500, 2400, 64, 30]))}
    n = rnd.choice(NAMES["en"]).lower()
    v["rtext_obl"] = re.sub(r"ना$", "ने", re.sub(r"na$", "ne", v["rtext"]))   # "दवा लेना" -> "दवा लेने की"
    v["addr"] = f"{n}{rnd.choice(['', '.k', '123', '.office'])}@{rnd.choice(['gmail.com', 'example.com', 'company.in', 'yahoo.co.in'])}"
    return v


PUNCT = re.compile(r"[?!,]|\.(?=\s|$)|:(?=\s)")   # sentence marks; "6:30" and "p.m" stay


def speechify(msg: str, rnd: random.Random) -> str:
    """How speech recognition writes it: lower case, no sentence punctuation."""
    if rnd.random() < 0.35 and "@" not in msg:
        return PUNCT.sub("", msg.lower())
    return msg


POLITE = {"en": (["", "", "", "please ", "can you ", "could you ", "hey anulm ", "anulm "], ["", "", "", " please", " now", " quickly"]),
          "hi": (["", "", "", "ज़रा ", "कृपया ", "अनुलम "], ["", "", "", " प्लीज़", " ना", " अभी"]),
          "hinglish": (["", "", "zara ", "please ", "anulm "], ["", "", " please", " na", " abhi"])}


ASKING = re.compile(r"^(what|which|how|why|is|are|who|when|where|i |i'|the |{)|^\S+\s+(se|ne)\b|से कॉल|ने मेरे|कैसे|कितने|क्या", re.I)


def polite(msg: str, lang: str, rnd: random.Random) -> str:
    """'please …' / 'ज़रा …' / '… na' on commands; questions and statements are left as they are."""
    if ASKING.search(msg):
        return msg
    pre, suf = POLITE[lang]
    p, q = rnd.choice(pre), rnd.choice(suf)
    if p and lang == "en" and not msg[:2].isupper():
        msg = msg[0].lower() + msg[1:]
    if msg.endswith("?"):
        q = ""
    return p + msg + q


def generated(seed: int, per_template: int, held: bool, fixed: bool = True) -> list[dict]:
    rnd = random.Random(seed)
    rows = []
    for i, (lang, tool, tmpl, argmap) in enumerate(T):
        if (i % 5 == 4) != held:          # one template in five only in the test split
            continue
        tag = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}[lang]
        if "{" not in tmpl and not fixed:
            continue
        k = per_template if "{" in tmpl else max(4, per_template // 5)
        for _ in range(k):
            v = fill(rnd, lang, tmpl)
            msg = polite(re.sub(r"\s+", " ", tmpl.format(**v)).strip(), lang, rnd)
            if lang == "en" or lang == "hinglish":
                low = speechify(msg, rnd)
                if low != msg:            # spans follow the change of case
                    msg = low
                    v = {k2: PUNCT.sub("", x.lower()) for k2, x in v.items()}
            args = {k2: (s[1:] if s.startswith("=") else v[s]) for k2, s in argmap.items()}
            rows.append(row(msg, tool, args, tag, f"gen-{'test' if held else 'train'}-t{i}"))
    if not held and fixed:                # T_EXTRA: training only
        for i, (lang, tool, tmpl, argmap) in enumerate(T_EXTRA):
            tag = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}[lang]
            k = per_template if "{" in tmpl else max(4, per_template // 5)
            for _ in range(k):
                v = fill(rnd, lang, tmpl)
                msg = polite(re.sub(r"\s+", " ", tmpl.format(**v)).strip(), lang, rnd)
                if lang in ("en", "hinglish"):
                    low = speechify(msg, rnd)
                    if low != msg:
                        msg = low
                        v = {k2: PUNCT.sub("", x.lower()) for k2, x in v.items()}
                args = {k2: (s2[1:] if s2.startswith("=") else v[s2]) for k2, s2 in argmap.items()}
                rows.append(row(msg, tool, args, tag, f"gen-train-x{i}"))
    return rows


# ------------------------------------------------------------------ checks and writing
def key(msg: str) -> str:
    return re.sub(r"[^\w@]+", " ", msg.lower()).strip()


def span_checks(rows: list[dict]) -> dict:
    """How many copied spans the app's own parsers can read (numbers, times, durations)."""
    c = Counter()
    for r in rows:
        if r["tool"] in ("answer", "unsupported"):
            continue
        args = json.loads(r["answer"].split(" ", 1)[1]) if " " in r["answer"] else {}
        for k, val in args.items():
            if k == "number":
                c["number"] += 1
                c["number_ok"] += A.find_number(A.spoken(val)) is not None
            elif k == "time":
                c["time"] += 1
                c["time_ok"] += A.find_time(A.spoken(val)) is not None or A.find_time(A.spoken("at " + val)) is not None
            elif k == "duration":
                c["duration"] += 1
                c["duration_ok"] += A.find_seconds(A.spoken(val)) is not None
    return dict(c)


def cap(rows: list[dict], per_intent: int) -> list[dict]:
    """Train only: at most `per_intent` unsupported or answer rows per MASSIVE intent and language,
    so tool rows are not drowned out (validation and test keep everything)."""
    rnd = random.Random(7)
    rows = rows[:]
    rnd.shuffle(rows)
    n = Counter()
    out = []
    for r in rows:
        if r["src"].startswith("massive") and r["tool"] in ("unsupported", "answer"):
            k = (r["lang"], r["intent"])
            n[k] += 1
            if n[k] > per_intent:
                continue
        out.append(r)
    return out


def main():
    m = massive()
    m["train"] = cap(m["train"], 50)
    gen_tr = generated(1, 60, held=False)
    gen_va = generated(2, 4, held=False, fixed=False)   # fixed sentences would knock their train copies out
    gen_te = generated(3, 20, held=True)
    # Golden sets the app is scored on stay out of training.
    golden = {key(json.loads(l)["q"]) for f in ("commands", "heldout", "questions", "safety", "spoken", "hinglish", "gaps")
              for l in open(HERE / f"{f}.jsonl", encoding="utf-8")}
    splits = {"train": m["train"] + gen_tr, "validation": m["validation"] + gen_va, "test": m["test"] + gen_te}
    held_keys = {key(r["message"]) for s in ("validation", "test") for r in splits[s]} | golden
    seen = set()
    for s in ("test", "validation", "train"):
        keep = []
        for r in splits[s]:
            k = (key(r["message"]), r["answer"])
            if k in seen or (s == "train" and key(r["message"]) in held_keys):
                continue
            seen.add(k)
            keep.append(r)
        random.Random(0).shuffle(keep)
        splits[s] = keep
    for s in splits:                                   # one message, two answers: MASSIVE's noise
        answers: dict[str, set] = {}
        for r in splits[s]:
            answers.setdefault(key(r["message"]), set()).add(r["answer"])
        splits[s] = [r for r in splits[s] if len(answers[key(r["message"])]) == 1]
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for s, rows in splits.items():
        with open(OUT / f"toolcall_{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[s] = {"rows": len(rows), "by_src": dict(Counter(r["src"].split("-")[0] for r in rows)),
                    "by_lang": dict(Counter(r["lang"] for r in rows)), "by_tool": dict(Counter(r["tool"] for r in rows).most_common()),
                    "spans_parsed": span_checks(rows)}
    (HERE / "toolcall").mkdir(exist_ok=True)
    (HERE / "toolcall" / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    # A readable sample for review: a few rows per tool and source, from train.
    rnd = random.Random(5)
    lines = ["# Tool-call data: sample rows (train)", "", "Generated by `toolcall_data.py`; full files in `data/omni/`.", ""]
    for tool in TOOL_ARGS:
        lines.append(f"## {tool}")
        for src in ("massive", "gen"):
            pool = [r for r in splits["train"] if r["tool"] == tool and r["src"].startswith(src)]
            for r in rnd.sample(pool, min(4, len(pool))):
                lines.append(f"- `{r['message']}` → `{r['answer']}` ({r['src'].rsplit('-', 1)[0] if src == 'massive' else r['lang']})")
        lines.append("")
    (HERE / "toolcall" / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
