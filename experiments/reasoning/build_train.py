"""Training data for short reasoning: word problems, clock and calendar sums, ordering, comparing.

Question/answer rows in the chat format (`{"question", "answer", "lang"}`), so omni_train reads them
as a text task: `--task reasoning=text:data/omni/reasoning_train.jsonl:<weight>:8`.

Every answer shows its one line of working and then the result, in the question's language, and is
computed here, never written by a model. Each row is checked twice before it is kept:
  * the test set's own grader (run_eval.grade) must accept the answer, and
  * it must not overlap the test set: no question equal to a test question, and no item with the
    same kind and the same numbers (or the same people/days) as a test item.
The phrasings are different from the test set's (build_set.py), so the test still measures
whether the skill carries over to new wording, not whether a template was learnt.

    python experiments/reasoning/build_train.py [--per 60]
      -> data/omni/reasoning_train.jsonl, data/omni/reasoning_validation.jsonl
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from build_set import DAYS, build as build_test     # noqa: E402
from run_eval import grade                           # noqa: E402

NAMES = ["Kavya", "Rohan", "Anjali", "Vikram", "Pooja", "Suresh", "Divya", "Manoj", "Asha", "Karan", "Lata", "Imran"]
NAMES_HI = {"Kavya": "काव्या", "Rohan": "रोहन", "Anjali": "अंजलि", "Vikram": "विक्रम", "Pooja": "पूजा", "Suresh": "सुरेश",
            "Divya": "दिव्या", "Manoj": "मनोज", "Asha": "आशा", "Karan": "करण", "Lata": "लता", "Imran": "इमरान"}
THINGS = {"en": [("pencils", "packets"), ("eggs", "trays"), ("bananas", "bunches"), ("chairs", "rows")],
          "hi": [("पेंसिल", "पैकेट"), ("अंडे", "ट्रे"), ("केले", "गुच्छे"), ("कुर्सियाँ", "कतारें")],
          "hl": [("pencil", "packet"), ("ande", "tray"), ("kele", "gucche"), ("kursiyan", "line")]}
END = {"en": ".", "hi": "।", "hl": "."}


def person(r, lang):
    n = r.choice(NAMES)
    return n, (NAMES_HI[n] if lang == "hi" else n)


# Each maker returns (question, answer text, key answer for the grader, options or None, numbers for the overlap check).
def money_left(r, lang):
    _, p = person(r, lang)
    a, b, c = r.randrange(200, 2000, 10), r.randrange(10, 200, 5), r.randrange(10, 200, 5)
    x = a - b - c
    q = r.choice({"en": [f"{p} had {a} rupees, spent {b} on vegetables and {c} on milk. How much money is left?",
                         f"With {a} rupees in the wallet, {p} pays {b} rupees and then {c} rupees. What remains?"],
                  "hi": [f"{p} के पास {a} रुपये थे। {b} रुपये सब्ज़ी पर और {c} रुपये दूध पर खर्च हुए। कितने रुपये बचे?",
                         f"{p} ने {a} रुपये में से पहले {b} और फिर {c} रुपये दिए। अब कितने बचे?"],
                  "hl": [f"{p} ke paas {a} rupaye the, {b} sabzi pe aur {c} doodh pe kharch hue. Kitne bache?",
                         f"{a} rupaye mein se {p} ne {b} aur {c} rupaye diye. Ab kitne bache?"]}[lang])
    a_txt = {"en": f"{a} - {b} - {c} = {x}. So {x} rupees are left.",
             "hi": f"{a} - {b} - {c} = {x}। इसलिए {x} रुपये बचे।",
             "hl": f"{a} - {b} - {c} = {x}. Toh {x} rupaye bache."}[lang]
    return q, a_txt, str(x), None, ("money", a, b, c)


def total_cost(r, lang):
    _, p = person(r, lang)
    n, k, m = r.randint(2, 9), r.randrange(5, 60, 5), r.randrange(10, 100, 5)
    x = n * k + m
    q = {"en": f"{p} buys {n} notebooks at {k} rupees each and a bag for {m} rupees. What is the total?",
         "hi": f"{p} {k} रुपये वाली {n} कॉपियाँ और {m} रुपये का बैग खरीदता है। कुल कितने रुपये हुए?",
         "hl": f"{p} {k} rupaye wali {n} copy aur {m} rupaye ka bag leta hai. Total kitna hua?"}[lang]
    a_txt = {"en": f"{n} x {k} = {n*k}, and {n*k} + {m} = {x}. The total is {x} rupees.",
             "hi": f"{n} x {k} = {n*k}, और {n*k} + {m} = {x}। कुल {x} रुपये हुए।",
             "hl": f"{n} x {k} = {n*k}, aur {n*k} + {m} = {x}. Total {x} rupaye hua."}[lang]
    return q, a_txt, str(x), None, ("total", n, k, m)


def groups(r, lang):
    thing, group = r.choice(THINGS[lang])
    n, k = r.randint(3, 12), r.randint(3, 15)
    x = n * k
    q = {"en": f"A shop has {n} {group} of {thing}, with {k} {thing} in each. How many {thing} are there?",
         "hi": f"दुकान में {thing} के {n} {group} हैं, हर एक में {k} {thing}। कुल कितने {thing} हैं?",
         "hl": f"Dukaan mein {thing} ke {n} {group} hain, har ek mein {k}. Total kitne {thing} hain?"}[lang]
    a_txt = {"en": f"{n} x {k} = {x}. There are {x} {thing}.",
             "hi": f"{n} x {k} = {x}। कुल {x} {thing} हैं।",
             "hl": f"{n} x {k} = {x}. Total {x} {thing} hain."}[lang]
    return q, a_txt, str(x), None, ("multiply", n, k)


def share(r, lang):
    k, n = r.randint(2, 8), r.randint(3, 15)
    x, total = n, n * k
    q = {"en": f"{total} sweets are shared equally among {k} children. How many does each child get?",
         "hi": f"{total} मिठाइयाँ {k} बच्चों में बराबर बाँटी गईं। हर बच्चे को कितनी मिलीं?",
         "hl": f"{total} mithaiyan {k} bachchon mein barabar baanti gayi. Har bachche ko kitni mili?"}[lang]
    a_txt = {"en": f"{total} / {k} = {x}. Each child gets {x}.",
             "hi": f"{total} / {k} = {x}। हर बच्चे को {x} मिलीं।",
             "hl": f"{total} / {k} = {x}. Har bachche ko {x} mili."}[lang]
    return q, a_txt, str(x), None, ("share", total, k)


def clock_after(r, lang):
    h, d = r.randint(1, 12), r.randint(1, 9)
    x = (h + d - 1) % 12 + 1
    q = {"en": f"The shop opens at {h} o'clock and stays open for {d} hours. At what o'clock does it close?",
         "hi": f"दुकान {h} बजे खुलती है और {d} घंटे खुली रहती है। वह कितने बजे बंद होगी?",
         "hl": f"Dukaan {h} baje khulti hai aur {d} ghante khuli rehti hai. Kitne baje band hogi?"}[lang]
    a_txt = {"en": f"{h} + {d} hours on a 12-hour clock is {x}. It closes at {x} o'clock.",
             "hi": f"{h} बजे के {d} घंटे बाद {x} बजते हैं। दुकान {x} बजे बंद होगी।",
             "hl": f"{h} baje ke {d} ghante baad {x} bajte hain. Dukaan {x} baje band hogi."}[lang]
    return q, a_txt, str(x), None, ("clock", h, d)


def clock_before(r, lang):
    h, d = r.randint(1, 12), r.randint(1, 6)
    x = (h - d - 1) % 12 + 1
    q = {"en": f"The bus reaches at {h} o'clock after a {d}-hour ride. At what o'clock did it start?",
         "hi": f"बस {d} घंटे के सफ़र के बाद {h} बजे पहुँची। वह कितने बजे चली थी?",
         "hl": f"Bus {d} ghante ke safar ke baad {h} baje pahunchi. Kitne baje chali thi?"}[lang]
    a_txt = {"en": f"{d} hours before {h} o'clock is {x} o'clock. It started at {x}.",
             "hi": f"{h} बजे से {d} घंटे पहले {x} बजे थे। बस {x} बजे चली थी।",
             "hl": f"{h} baje se {d} ghante pehle {x} baje the. Bus {x} baje chali thi."}[lang]
    return q, a_txt, str(x), None, ("clock-", h, d)


def weekday(r, lang):
    i, d = r.randint(0, 6), r.choice([-3, -2, -1, 1, 2, 3, 4, 5, 6, 8, 10])
    days = DAYS[lang]
    day, x = days[i], days[(i + d) % 7]
    after = d > 0
    q = {"en": f"If today is {day}, which day {'is it ' + str(d) + ' days from now' if after else 'was it ' + str(-d) + ' days ago'}?",
         "hi": f"अगर आज {day} है, तो {str(d) + ' दिन बाद' if after else str(-d) + ' दिन पहले'} कौन सा दिन {'होगा' if after else 'था'}?",
         "hl": f"Agar aaj {day} hai, toh {str(d) + ' din baad' if after else str(-d) + ' din pehle'} kaun sa din {'hoga' if after else 'tha'}?"}[lang]
    a_txt = {"en": f"Counting {abs(d)} days {'forward' if after else 'back'} from {day} gives {x}.",
             "hi": f"{day} से {abs(d)} दिन {'आगे' if after else 'पीछे'} गिनने पर {x} आता है।",
             "hl": f"{day} se {abs(d)} din {'aage' if after else 'peeche'} ginne par {x} aata hai."}[lang]
    return q, a_txt, x, days, ("weekday", i, d)


def ages(r, lang):
    names = r.sample(NAMES, 3)
    a, b, c = [NAMES_HI[n] if lang == "hi" else n for n in names]
    young = r.random() < 0.5
    x = c if young else a                      # a > b > c in age
    q = {"en": f"{a} is older than {b}, and {b} is older than {c}. Who is the {'youngest' if young else 'oldest'}?",
         "hi": f"{a}, {b} से बड़ा है और {b}, {c} से बड़ा है। सबसे {'छोटा' if young else 'बड़ा'} कौन है?",
         "hl": f"{a} {b} se bada hai aur {b} {c} se bada hai. Sabse {'chhota' if young else 'bada'} kaun hai?"}[lang]
    a_txt = {"en": f"{x} is the {'youngest' if young else 'oldest'}, because {a} > {b} > {c} in age.",
             "hi": f"{x} सबसे {'छोटा' if young else 'बड़ा'} है, क्योंकि उम्र में {a} > {b} > {c}।",
             "hl": f"{x} sabse {'chhota' if young else 'bada'} hai, kyunki umar mein {a} > {b} > {c}."}[lang]
    return q, a_txt, x, [a, b, c], ("order", *names)


def smaller(r, lang):
    a, b = r.sample(range(10, 9999), 2)
    yes = {"en": ("yes", "no"), "hi": ("हाँ", "नहीं"), "hl": ("haan", "nahi")}[lang]
    ok = a < b
    x = yes[0] if ok else yes[1]
    q = {"en": f"Is {a} smaller than {b}?",
         "hi": f"क्या {a}, {b} से छोटा है?",
         "hl": f"Kya {a} {b} se chhota hai?"}[lang]
    rel = "<" if a < b else ">"
    a_txt = {"en": f"{x.capitalize()}, because {a} {rel} {b}.",
             "hi": f"{x}, क्योंकि {a} {rel} {b}।",
             "hl": f"{x.capitalize()}, kyunki {a} {rel} {b}."}[lang]
    return q, a_txt, x, list(yes), ("compare", a, b)


KINDS = {"money": money_left, "total": total_cost, "multiply": groups, "share": share, "clock": clock_after,
         "clock_before": clock_before, "weekday": weekday, "order": ages, "compare": smaller}
GRADE_KIND = {"money": "money", "total": "money", "multiply": "multiply", "share": "multiply", "clock": "clock",
              "clock_before": "clock", "weekday": "weekday", "order": "order", "compare": "compare"}


def test_keys():
    """The test set's items as (kind, numbers or names), to keep training items off them."""
    keys = set()
    for t in build_test():
        nums = tuple(int(n) for n in re.findall(r"\d+", t["q"]))
        keys.add((t["kind"], nums))
        if t["kind"] in ("order", "weekday"):
            keys.add((t["kind"], t["q"]))
    return keys, {t["q"] for t in build_test()}


def build(per: int, seed: int = 11):
    r = random.Random(seed)
    keys, test_q = test_keys()
    seen, rows, dropped = set(), [], {"grader": 0, "test overlap": 0, "duplicate": 0}
    for kind, make in KINDS.items():
        for lang in ("en", "hi", "hl"):
            made = tries = 0
            while made < per and tries < per * 20:
                tries += 1
                q, a_txt, key, opts, sig = make(r, lang)
                nums = tuple(int(n) for n in re.findall(r"\d+", q))
                if q in test_q or (GRADE_KIND[kind], nums) in keys:
                    dropped["test overlap"] += 1
                    continue
                if q in seen:
                    dropped["duplicate"] += 1
                    continue
                g = {"kind": GRADE_KIND[kind], "answer": key, **({"options": opts} if opts else {})}
                if not grade(g, a_txt):
                    dropped["grader"] += 1
                    continue
                seen.add(q)
                rows.append({"question": q, "answer": a_txt, "lang": lang, "kind": kind, "key": key})
                made += 1
    r.shuffle(rows)
    return rows, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per", type=int, default=120, help="rows per kind and language")
    a = ap.parse_args()
    rows, dropped = build(a.per)
    n_val = max(len(rows) // 20, 1)
    out = ROOT / "data" / "omni"
    for name, part in (("reasoning_validation.jsonl", rows[:n_val]), ("reasoning_train.jsonl", rows[n_val:])):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part), encoding="utf-8")
        print(f"{len(part):5d} rows -> data/omni/{name}")
    print("dropped:", dropped)


if __name__ == "__main__":
    main()
