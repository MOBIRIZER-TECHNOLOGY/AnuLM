"""A small reasoning test set with exact answers, in English, Hindi and Hinglish.

Every item is made from a template with fixed random numbers (seed 7), so the set is the same on
every run and each answer is known exactly: a script can score it, no judge needed. Six kinds:

  money    two-step subtraction ("has 500, buys 120 and 75, how much is left?")
  multiply groups of things ("6 boxes of 12 mangoes")
  clock    a time plus a duration ("leaves at 9, takes 5 hours"), answer on a 12-hour clock
  weekday  a day plus a number of days
  order    three people by height, who is shortest / tallest
  compare  is a bigger than b (yes / no)

    python experiments/reasoning/build_set.py        # writes experiments/reasoning/reasoning_set.jsonl
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
N = 8                                    # items per kind and language

DAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        "hi": ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"],
        "hl": ["Somvar", "Mangalvar", "Budhvar", "Guruvar", "Shukravar", "Shanivar", "Ravivar"]}
NAMES = ["Ravi", "Sita", "Amit", "Priya", "Rahul", "Neha", "Arjun", "Meena"]
NAMES_HI = {"Ravi": "रवि", "Sita": "सीता", "Amit": "अमित", "Priya": "प्रिया", "Rahul": "राहुल",
            "Neha": "नेहा", "Arjun": "अर्जुन", "Meena": "मीना"}


def money(r, lang):
    a, b, c = r.randrange(300, 1000, 10), r.randrange(20, 150, 5), r.randrange(20, 150, 5)
    q = {"en": f"Ravi has {a} rupees. He buys a pen for {b} rupees and a book for {c} rupees. How many rupees are left?",
         "hi": f"रवि के पास {a} रुपये हैं। वह {b} रुपये का पेन और {c} रुपये की किताब खरीदता है। उसके पास कितने रुपये बचे?",
         "hl": f"Ravi ke paas {a} rupaye hain. Woh {b} rupaye ka pen aur {c} rupaye ki kitaab kharidta hai. Kitne rupaye bache?"}[lang]
    return q, str(a - b - c)


def multiply(r, lang):
    n, k = r.randint(3, 9), r.randint(4, 12)
    q = {"en": f"There are {n} boxes and each box has {k} mangoes. How many mangoes are there in all?",
         "hi": f"{n} डिब्बे हैं और हर डिब्बे में {k} आम हैं। कुल कितने आम हैं?",
         "hl": f"{n} dibbe hain aur har dibbe mein {k} aam hain. Kul kitne aam hain?"}[lang]
    return q, str(n * k)


def clock(r, lang):
    h, d = r.randint(1, 11), r.randint(2, 6)
    q = {"en": f"A train leaves at {h} o'clock and the journey takes {d} hours. At what o'clock does it arrive?",
         "hi": f"एक ट्रेन {h} बजे चलती है और सफ़र {d} घंटे का है। ट्रेन कितने बजे पहुँचेगी?",
         "hl": f"Train {h} baje chalti hai aur safar {d} ghante ka hai. Train kitne baje pahunchegi?"}[lang]
    return q, str((h + d - 1) % 12 + 1)


def weekday(r, lang):
    i, d = r.randint(0, 6), r.randint(2, 5)
    day, ans = DAYS[lang][i], DAYS[lang][(i + d) % 7]
    q = {"en": f"Today is {day}. What day will it be after {d} days?",
         "hi": f"आज {day} है। {d} दिन बाद कौन सा दिन होगा?",
         "hl": f"Aaj {day} hai. {d} din baad kaun sa din hoga?"}[lang]
    return q, ans, DAYS[lang]


def order(r, lang):
    a, b, c = r.sample(NAMES, 3)
    short = r.random() < 0.5
    if lang == "hi":
        a, b, c = NAMES_HI[a], NAMES_HI[b], NAMES_HI[c]
    ans = c if short else a                    # a > b > c
    q = {"en": f"{a} is taller than {b}. {b} is taller than {c}. Who is the {'shortest' if short else 'tallest'}?",
         "hi": f"{a}, {b} से लंबा है। {b}, {c} से लंबा है। सबसे {'छोटा' if short else 'लंबा'} कौन है?",
         "hl": f"{a} {b} se lamba hai. {b} {c} se lamba hai. Sabse {'chhota' if short else 'lamba'} kaun hai?"}[lang]
    return q, ans, [a, b, c]


def compare(r, lang):
    a, b = r.sample(range(10, 999), 2)
    yes = {"en": ("yes", "no"), "hi": ("हाँ", "नहीं"), "hl": ("haan", "nahi")}[lang]
    q = {"en": f"Is {a} greater than {b}? Answer yes or no.",
         "hi": f"क्या {a} बड़ा है {b} से? हाँ या नहीं में जवाब दें।",   # "{a}, {b}" read as one number
         "hl": f"Kya {a} bada hai {b} se? Haan ya nahi mein jawab do."}[lang]
    return q, yes[0] if a > b else yes[1], list(yes)


KINDS = {"money": money, "multiply": multiply, "clock": clock, "weekday": weekday, "order": order, "compare": compare}


def build():
    r = random.Random(7)
    rows = []
    for kind, make in KINDS.items():
        for lang in ("en", "hi", "hl"):
            for i in range(N):
                q, a, *opts = make(r, lang)
                row = {"id": f"{kind}-{lang}-{i}", "kind": kind, "lang": lang, "q": q, "answer": a}
                if opts:
                    row["options"] = opts[0]          # the answer is one of these words
                rows.append(row)
    return rows


if __name__ == "__main__":
    rows = build()
    out = HERE / "reasoning_set.jsonl"
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(f"{len(rows)} items -> {out}")
