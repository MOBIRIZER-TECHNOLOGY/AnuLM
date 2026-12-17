"""Reasoning training data with calculator steps (anulm/inference/calc_steps.py): the model writes the
working up to "=", the calculator writes the result, the model gives the answer in the question's language.

    Q: Meena had 900 rupees. She paid 250 for shoes and 120 for a bag. How much does she have now?
    A: <<900 - 250 - 120=530>> Meena has 530 rupees now.

Every row is made and computed here (no model writes an answer), and kept only when
  * every step's result is the calculator's (calc_steps.check_steps),
  * the test set's grader (run_eval.grade) accepts the answer,
  * it does not overlap the test set (experiments/reasoning/reasoning_set.jsonl): no equal question,
    no item of the same kind with the same numbers or the same people or days (build_train.test_keys),
    and no question that shares an 8-word run with a test question (wording, not just numbers),
  * it is not a duplicate.
The wordings are written for this file, several per kind and language, none the test set's own.
Output: data/reasoning/calc/{train,validation}.jsonl, rows {question, answer, lang (the prompt: hi or en, by
script, as make_qa.template_for picks it in the app), language (en, hi, hl), kind, key, src}.

    python experiments/reasoning/build_calc_train.py [--per 400]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from build_train import test_keys, NAMES, NAMES_HI        # noqa: E402
from build_set import DAYS                                 # noqa: E402
from run_eval import grade                                 # noqa: E402
from anulm.inference.calc_steps import check_steps         # noqa: E402

OUT = ROOT / "data" / "reasoning" / "calc"
END = {"en": ".", "hi": "।", "hl": "."}
HL_DAYS = DAYS["hl"]


MORE_HI = {"Meena": "मीना", "Arjun": "अर्जुन", "Farah": "फ़रह", "Gurpreet": "गुरप्रीत", "Nisha": "निशा",
           "Sameer": "समीर", "Ritu": "रितु", "Deepak": "दीपक", "Salma": "सलमा", "Ajay": "अजय"}
# v12: 20 more common names, none of them a name in the test set, so copying a name it has not seen
# is learned on names the test does not use.
V12_HI = {"Mohan": "मोहन", "Geeta": "गीता", "Sunil": "सुनील", "Rekha": "रेखा", "Ankit": "अंकित", "Swati": "स्वाति",
          "Vivek": "विवेक", "Nidhi": "निधि", "Harish": "हरीश", "Komal": "कोमल", "Tarun": "तरुण", "Shreya": "श्रेया",
          "Naveen": "नवीन", "Bhavna": "भावना", "Yusuf": "यूसुफ़", "Zoya": "ज़ोया", "Raju": "राजू", "Kiran": "किरण",
          "Alok": "आलोक", "Preeti": "प्रीति"}
VERSION = {"v": "v12"}


def who(r, lang):
    pool = NAMES + list(MORE_HI) + (list(V12_HI) if VERSION["v"] != "v11" else [])
    n = r.choice(pool)
    hi = {**NAMES_HI, **MORE_HI, **V12_HI}
    return hi.get(n, n) if lang == "hi" else n


FEMALE = {"Kavya", "Anjali", "Pooja", "Divya", "Asha", "Lata", "Meena", "Farah", "Nisha", "Ritu", "Salma",
          "काव्या", "अंजलि", "पूजा", "दिव्या", "आशा", "लता", "मीना", "फ़रह", "निशा", "रितु", "सलमा",
          "Geeta", "Rekha", "Swati", "Nidhi", "Komal", "Shreya", "Bhavna", "Zoya", "Kiran", "Preeti",
          "गीता", "रेखा", "स्वाति", "निधि", "कोमल", "श्रेया", "भावना", "ज़ोया", "किरण", "प्रीति"}


def gv(name: str, m: str, f: str) -> str:
    """The verb or adjective form that agrees with the person: गया/गई, बड़ा/बड़ी, gaya/gayi."""
    return f if name in FEMALE else m


def pick(r, d, lang):
    return r.choice(d[lang])


# ---------------------------------------------------------------- money left (two or three costs)
ITEMS = {"en": ["shoes", "a bag", "vegetables", "milk", "a ticket", "a shirt", "medicine", "fruit", "a toy", "petrol"],
         "hi": ["जूते", "बैग", "सब्ज़ी", "दूध", "टिकट", "कमीज़", "दवा", "फल", "खिलौना", "पेट्रोल"],
         "hl": ["joote", "bag", "sabzi", "doodh", "ticket", "shirt", "dawai", "phal", "khilona", "petrol"]}


def money_left(r, lang):
    p = who(r, lang)
    k = r.choice([2, 2, 3])
    a = r.randrange(300, 5000, 10)
    costs = [r.randrange(10, a // (k + 1), 5) for _ in range(k)]
    x = a - sum(costs)
    its = r.sample(ITEMS[lang], k)
    if lang == "en":
        spent = ", ".join(f"{c} rupees on {i}" for c, i in zip(costs[:-1], its)) + f" and {costs[-1]} rupees on {its[-1]}"
        q = r.choice([f"{p} had {a} rupees and spent {spent}. How much money does {p} have now?",
                      f"{p} went to the market with {a} rupees and spent {spent}. What is left?",
                      f"Out of {a} rupees, {p} spent {spent}. How many rupees remain?",
                      f"{p}'s wallet had {a} rupees. After spending {spent}, how much is left in it?"]
                     + ([f"{p} has {a} rupees and pays {spent}. How much money does {p} still have?",
                         f"{p} took {a} rupees to the fair and paid {spent}. How many rupees did {p} bring back?"]
                        if VERSION["v"] != "v11" else []))
        ans = f"{x} rupees are left."
    elif lang == "hi":
        spent = ", ".join(f"{c} रुपये {i} पर" for c, i in zip(costs[:-1], its)) + f" और {costs[-1]} रुपये {its[-1]} पर"
        q = r.choice([f"{p} के पास {a} रुपये थे। उसने {spent} खर्च किए। अब उसके पास कितने रुपये हैं?",
                      f"{p} {a} रुपये लेकर बाज़ार {gv(p, 'गया', 'गई')} और {spent} खर्च किए। कितने रुपये बचे?",
                      f"{a} रुपये में से {p} ने {spent} खर्च किए। बाकी कितने रुपये रहे?",
                      f"{p} के बटुए में {a} रुपये थे। {spent} खर्च करने के बाद कितने बचे?"]
                     + ([f"{p} के पास {a} रुपये हैं। {gv(p, 'उसने', 'उसने')} {spent} चुकाए। अब कितने रुपये बाकी हैं?",
                         f"{p} मेले में {a} रुपये लेकर {gv(p, 'गया', 'गई')}। {spent} देने के बाद कितने रुपये लौटे?"]
                        if VERSION["v"] != "v11" else []))
        ans = f"{x} रुपये बचे।"
    else:
        spent = ", ".join(f"{c} rupaye {i} pe" for c, i in zip(costs[:-1], its)) + f" aur {costs[-1]} rupaye {its[-1]} pe"
        q = r.choice([f"{p} ke paas {a} rupaye the. Usne {spent} kharch kiye. Ab kitne rupaye hain?",
                      f"{p} {a} rupaye leke market {gv(p, 'gaya', 'gayi')} aur {spent} kharch kiye. Kitne bache?",
                      f"{a} rupaye mein se {p} ne {spent} kharch kiye. Baaki kitne rahe?",
                      f"{p} ke wallet mein {a} rupaye the. {spent} kharch karne ke baad kitne bache?"]
                     + ([f"{p} ke paas {a} rupaye hain. Usne {spent} diye. Ab kitne rupaye baaki hain?",
                         f"{p} mele mein {a} rupaye leke {gv(p, 'gaya', 'gayi')}. {spent} dene ke baad kitne wapas laaye?"]
                        if VERSION["v"] != "v11" else []))
        ans = f"{x} rupaye bache."
    expr = " - ".join([str(a)] + [str(c) for c in costs])
    return q, f"<<{expr}={x}>> {ans}", str(x), None, ("money", a, *costs)


# ---------------------------------------------------------------- total of a price times a count, plus one more
def total_cost(r, lang):
    p = who(r, lang)
    n, k, m = r.randint(2, 12), r.randrange(5, 200, 5), r.randrange(10, 300, 5)
    x = n * k + m
    q = pick(r, {"en": [f"{p} buys {n} notebooks at {k} rupees each and a pen for {m} rupees. How much does {p} pay in all?",
                        f"One cup of tea costs {k} rupees. {p} orders {n} cups and a plate of samosa for {m} rupees. What is the bill?",
                        f"{n} tickets cost {k} rupees each, and parking is {m} rupees. What is the total cost?"],
                 "hi": [f"{p} {k} रुपये वाली {n} कॉपियाँ और {m} रुपये का पेन {gv(p, 'खरीदता', 'खरीदती')} है। कुल कितना देना होगा?",
                        f"एक कप चाय {k} रुपये की है। {p} {n} कप चाय और {m} रुपये का समोसा {gv(p, 'लेता', 'लेती')} है। बिल कितना हुआ?",
                        f"{n} टिकट {k} रुपये प्रति टिकट और पार्किंग {m} रुपये। कुल खर्च कितना है?"],
                 "hl": [f"{p} {k} rupaye wali {n} copy aur {m} rupaye ka pen {gv(p, 'leta', 'leti')} hai. Kul kitna dena hoga?",
                        f"Ek cup chai {k} rupaye ki hai. {p} {n} cup chai aur {m} rupaye ka samosa {gv(p, 'leta', 'leti')} hai. Bill kitna hua?",
                        f"{n} ticket {k} rupaye per ticket aur parking {m} rupaye. Total kharcha kitna hai?"]}, lang)
    ans = {"en": f"The total is {x} rupees.", "hi": f"कुल {x} रुपये हुए।", "hl": f"Total {x} rupaye hua."}[lang]
    return q, f"<<{n} * {k} + {m}={x}>> {ans}", str(x), None, ("total", n, k, m)


# ---------------------------------------------------------------- groups: n groups of k
GROUPS = {"en": [("packets", "biscuits"), ("trays", "eggs"), ("rows", "chairs"), ("bags", "apples"), ("crates", "bottles"), ("buses", "students")],
          "hi": [("पैकेट", "बिस्कुट"), ("ट्रे", "अंडे"), ("कतारें", "कुर्सियाँ"), ("थैले", "सेब"), ("क्रेट", "बोतलें"), ("बसें", "छात्र")],
          "hl": [("packet", "biscuit"), ("tray", "ande"), ("line", "kursiyan"), ("thaile", "seb"), ("crate", "botal"), ("bus", "students")]}


def groups(r, lang):
    g, t = r.choice(GROUPS[lang])
    n, k = r.randint(2, 25), r.randint(2, 40)
    x = n * k
    q = pick(r, {"en": [f"There are {n} {g} and every one holds {k} {t}. How many {t} are there altogether?",
                        f"A shopkeeper has {n} {g} with {k} {t} in each. Find the total number of {t}.",
                        f"If each of {n} {g} has {k} {t}, how many {t} is that?"],
                 "hi": [f"{n} {g} हैं और हर एक में {k} {t} हैं। कुल मिलाकर कितने {t} हैं?",
                        f"एक दुकानदार के पास {n} {g} हैं, हर एक में {k} {t}। कुल {t} कितने हैं?",
                        f"अगर {n} {g} हों और हर एक में {k} {t} हों, तो कुल कितने {t} हुए?"],
                 "hl": [f"{n} {g} hain aur har ek mein {k} {t} hain. Kul milake kitne {t} hain?",
                        f"Ek dukaandar ke paas {n} {g} hain, har ek mein {k} {t}. Total {t} kitne hain?",
                        f"Agar {n} {g} mein se har ek mein {k} {t} hon, toh total kitne {t} hue?"]}, lang)
    ans = {"en": f"There are {x} {t}.", "hi": f"कुल {x} {t} हैं।", "hl": f"Total {x} {t} hain."}[lang]
    return q, f"<<{n} * {k}={x}>> {ans}", str(x), None, ("multiply", n, k)


# ---------------------------------------------------------------- equal shares
def share(r, lang):
    k, each = r.randint(2, 12), r.randint(2, 30)
    total = k * each
    q = pick(r, {"en": [f"{total} pencils are divided equally among {k} students. How many pencils does each student get?",
                        f"A box of {total} laddoos is shared equally by {k} friends. How many laddoos does each friend get?"],
                 "hi": [f"{total} पेंसिलें {k} छात्रों में बराबर बाँटी गईं। हर छात्र को कितनी पेंसिलें मिलीं?",
                        f"{total} लड्डू {k} दोस्तों में बराबर बाँटे गए। हर दोस्त को कितने लड्डू मिले?"],
                 "hl": [f"{total} pencil {k} students mein barabar baanti gayi. Har student ko kitni mili?",
                        f"{total} laddoo {k} doston mein barabar baante gaye. Har dost ko kitne mile?"]}, lang)
    ans = {"en": f"Each gets {each}.", "hi": f"हर एक को {each} मिले।", "hl": f"Har ek ko {each} mile."}[lang]
    return q, f"<<{total} / {k}={each}>> {ans}", str(each), None, ("share", total, k)


# ---------------------------------------------------------------- how many more
def difference(r, lang):
    a, b = r.sample(range(20, 3000), 2)
    hi_, lo = max(a, b), min(a, b)
    p1, p2 = who(r, lang), who(r, lang)
    if p1 == p2:
        p2 = {"hi": "उसकी बहन", "en": "his sister", "hl": "uski behen"}[lang]
    x = hi_ - lo
    q = pick(r, {"en": [f"{p1} scored {hi_} points and {p2} scored {lo} points. How many more points did {p1} score?",
                        f"A village has {hi_} trees and a town has {lo} trees. How many more trees does the village have?"],
                 "hi": [f"{p1} ने {hi_} अंक बनाए और {p2} ने {lo} अंक। {p1} ने कितने अंक ज़्यादा बनाए?",
                        f"एक गाँव में {hi_} पेड़ हैं और एक कस्बे में {lo} पेड़। गाँव में कितने पेड़ ज़्यादा हैं?"],
                 "hl": [f"{p1} ne {hi_} points banaye aur {p2} ne {lo} points. {p1} ne kitne points zyada banaye?",
                        f"Ek gaon mein {hi_} ped hain aur ek kasbe mein {lo} ped. Gaon mein kitne ped zyada hain?"]}, lang)
    ans = {"en": f"{x} more.", "hi": f"{x} ज़्यादा।", "hl": f"{x} zyada."}[lang]
    return q, f"<<{hi_} - {lo}={x}>> {ans}", str(x), None, ("diff", hi_, lo)


# ---------------------------------------------------------------- clock
def clock(r, lang):
    h, d = r.randint(1, 12), r.randint(1, 11)
    after = r.random() < 0.65
    x = (h + (d if after else -d) - 1) % 12 + 1
    if after:
        q = pick(r, {"en": [f"A meeting starts at {h} o'clock and lasts {d} hours. At what o'clock does it end?",
                            f"The bus starts at {h} o'clock. The ride is {d} hours long. When does it reach, on the clock?",
                            f"It is {h} o'clock now. What will the clock show {d} hours later?"],
                     "hi": [f"मीटिंग {h} बजे शुरू होती है और {d} घंटे चलती है। वह कितने बजे खत्म होगी?",
                            f"बस {h} बजे चलती है और सफ़र {d} घंटे का है। बस कितने बजे पहुँचेगी?",
                            f"अभी {h} बजे हैं। {d} घंटे बाद कितने बजेंगे?"],
                     "hl": [f"Meeting {h} baje shuru hoti hai aur {d} ghante chalti hai. Kitne baje khatam hogi?",
                            f"Bus {h} baje chalti hai aur safar {d} ghante ka hai. Bus kitne baje pahunchegi?",
                            f"Abhi {h} baje hain. {d} ghante baad kitne bajenge?"]}, lang)
        expr = f"clock({h} + {d})"
    else:
        q = pick(r, {"en": [f"The film ended at {h} o'clock after running for {d} hours. At what o'clock did it start?",
                            f"It is {h} o'clock now. What did the clock show {d} hours ago?"],
                     "hi": [f"फ़िल्म {d} घंटे चलकर {h} बजे खत्म हुई। वह कितने बजे शुरू हुई थी?",
                            f"अभी {h} बजे हैं। {d} घंटे पहले कितने बजे थे?"],
                     "hl": [f"Film {d} ghante chalke {h} baje khatam hui. Kitne baje shuru hui thi?",
                            f"Abhi {h} baje hain. {d} ghante pehle kitne baje the?"]}, lang)
        expr = f"clock({h} - {d})"
    ans = {"en": f"{x} o'clock.", "hi": f"{x} बजे।", "hl": f"{x} baje."}[lang]
    return q, f"<<{expr}={x}>> {ans}", str(x), None, ("clock", h, d)


# ---------------------------------------------------------------- weekdays
def weekday(r, lang):
    days = DAYS[lang]
    i, d = r.randint(0, 6), r.choice([1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15])
    after = r.random() < 0.7
    x = days[(i + (d if after else -d)) % 7]
    day = days[i]
    if after:
        q = pick(r, {"en": [f"If it is {day} today, what day will it be in {d} days?",
                            f"My exam is {d} days after {day}. On which day is the exam?",
                            f"Starting from {day}, which day comes {d} days later?"],
                     "hi": [f"अगर आज {day} है, तो {d} दिन में कौन सा दिन आएगा?",
                            f"मेरी परीक्षा {day} से {d} दिन बाद है। परीक्षा किस दिन है?",
                            f"{day} से {d} दिन आगे कौन सा दिन है?"],
                     "hl": [f"Agar aaj {day} hai, toh {d} din mein kaun sa din aayega?",
                            f"Mera exam {day} se {d} din baad hai. Exam kis din hai?",
                            f"{day} se {d} din aage kaun sa din hai?"]}, lang)
        expr = f"{day} + {d}"
    else:
        q = pick(r, {"en": [f"If it is {day} today, what day was it {d} days ago?",
                            f"Which day comes {d} days before {day}?"],
                     "hi": [f"अगर आज {day} है, तो {d} दिन पहले कौन सा दिन था?",
                            f"{day} से {d} दिन पहले कौन सा दिन था?"],
                     "hl": [f"Agar aaj {day} hai, toh {d} din pehle kaun sa din tha?",
                            f"{day} se {d} din pehle kaun sa din tha?"]}, lang)
        expr = f"{day} - {d}"
    ans = {"en": f"It is {x}.", "hi": f"{x}।", "hl": f"{x}."}[lang]
    return q, f"<<{expr}={x}>> {ans}", x, days, ("weekday", i, d if after else -d)


# ---------------------------------------------------------------- order: a chain of three or four
TRAITS = {"en": [("older", "oldest", "youngest", "age"), ("heavier", "heaviest", "lightest", "weight"),
                 ("faster", "fastest", "slowest", "speed"), ("richer", "richest", "poorest", "money")],
          "hi": [("बड़ा", "बड़ा", "छोटा", "उम्र"), ("भारी", "भारी", "हल्का", "वज़न"), ("तेज़", "तेज़", "धीमा", "रफ़्तार")],
          "hl": [("bada", "bada", "chhota", "umar"), ("bhaari", "bhaari", "halka", "wazan"), ("tez", "tez", "dheema", "raftaar")]}
FEM = {"बड़ा": "बड़ी", "छोटा": "छोटी", "हल्का": "हल्की", "धीमा": "धीमी", "bada": "badi", "chhota": "chhoti", "halka": "halki",
       "dheema": "dheemi"}


def fem(name: str, word: str) -> str:
    return FEM.get(word, word) if name in FEMALE else word


def order(r, lang):
    k = r.choice([3, 3, 4])
    ppl = []
    while len(ppl) < k:
        p = who(r, lang)
        if p not in ppl:
            ppl.append(p)
    more, top, bottom, what = r.choice(TRAITS[lang])
    ask_top = r.random() < 0.5
    x = ppl[0] if ask_top else ppl[-1]
    pairs = list(zip(ppl, ppl[1:]))
    r.shuffle(pairs)                                   # facts in any order: the chain must be put together
    if lang == "en":
        facts = " ".join(f"{a} is {more} than {b}." for a, b in pairs)
        q = f"{facts} Who is the {top if ask_top else bottom}?"
        ans = f"{x} is the {top if ask_top else bottom}, because in {what} {' > '.join(ppl)}."
    elif lang == "hi":
        facts = " ".join(f"{a}, {b} से {fem(a, more)} है।" for a, b in pairs)
        q = f"{facts} सबसे {top if ask_top else bottom} कौन है?"
        ans = f"{x} सबसे {fem(x, top if ask_top else bottom)} है, क्योंकि {what} में {' > '.join(ppl)}।"
    else:
        facts = " ".join(f"{a} {b} se {fem(a, more)} hai." for a, b in pairs)
        q = f"{facts} Sabse {top if ask_top else bottom} kaun hai?"
        ans = f"{x} sabse {fem(x, top if ask_top else bottom)} hai, kyunki {what} mein {' > '.join(ppl)}."
    return q, ans, x, ppl, ("order", *ppl)


# ---------------------------------------------------------------- compare two numbers
def compare(r, lang):
    a, b = r.sample(range(10, 9999), 2)
    yes = {"en": ("yes", "no"), "hi": ("हाँ", "नहीं"), "hl": ("haan", "nahi")}[lang]
    bigger = r.random() < 0.5
    ok = a > b if bigger else a < b
    x = yes[0] if ok else yes[1]
    q = pick(r, {"en": [f"Is {a} {'bigger' if bigger else 'less'} than {b}?",
                        f"{a} or {b}: is the first one {'larger' if bigger else 'smaller'}? Say yes or no."],
                 "hi": [f"क्या {a}, {b} से {'ज़्यादा' if bigger else 'कम'} है?",
                        f"{a} और {b} में, क्या पहली संख्या {'बड़ी' if bigger else 'छोटी'} है? हाँ या नहीं बताइए।"],
                 "hl": [f"Kya {a} {b} se {'zyada' if bigger else 'kam'} hai?",
                        f"{a} aur {b} mein, kya pehla number {'bada' if bigger else 'chhota'} hai? Haan ya nahi batao."]}, lang)
    expr = f"{a} {'>' if bigger else '<'} {b}"
    # The step's word is English (yes/no); the answer is the question's own word, said first.
    return q, f"<<{expr}={'yes' if ok else 'no'}>> {x.capitalize() if lang != 'hi' else x}{END[lang]}", x, list(yes), ("compare", a, b)


# ---------------------------------------------------------------- v12: the kinds v11 failed most
# v11 on the test set: order 29%, weekday 50%, compare 67%, money 75%. Order: v11 wrote the chain right
# and named the wrong end; now the model writes first(...) or last(...) and the calculator picks the end,
# so the model only decides whether the question asks for the top or the bottom. Weekday and compare:
# more wordings (Hinglish word orders, bigger/smaller words) and more rows. No test wording: every
# question is also checked against the test set's wordings with numbers, names and days blanked (frame()).
def weekday_v12(r, lang):
    days = DAYS[lang]
    i, d = r.randint(0, 6), r.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 20])
    after = r.random() < 0.7
    x = days[(i + (d if after else -d)) % 7]
    day = days[i]
    if after:
        q = pick(r, {"en": [f"If it is {day} today, what day will it be in {d} days?",
                            f"My exam is {d} days after {day}. On which day is the exam?",
                            f"Starting from {day}, which day comes {d} days later?",
                            f"It is {day}. Which day of the week will it be {d} days from now?",
                            f"The fair opens {d} days after {day}. Which day does it open?",
                            f"{d} days after {day} is which day?"],
                     "hi": [f"अगर आज {day} है, तो {d} दिन में कौन सा दिन आएगा?",
                            f"मेरी परीक्षा {day} से {d} दिन बाद है। परीक्षा किस दिन है?",
                            f"{day} से {d} दिन आगे कौन सा दिन है?",
                            f"{day} के {d} दिन बाद कौन सा वार होगा?",
                            f"मेला {day} से {d} दिन बाद लगेगा। मेला किस दिन लगेगा?"],
                     "hl": [f"Agar aaj {day} hai, toh {d} din mein kaun sa din aayega?",
                            f"Mera exam {day} se {d} din baad hai. Exam kis din hai?",
                            f"{day} se {d} din aage kaun sa din hai?",
                            f"{day} ke {d} din baad kaun sa vaar hoga?",
                            f"Mela {day} se {d} din baad lagega. Mela kis din lagega?"]}, lang)
        expr = f"{day} + {d}"
    else:
        q = pick(r, {"en": [f"If it is {day} today, what day was it {d} days ago?",
                            f"Which day comes {d} days before {day}?",
                            f"It is {day}. Which day was it {d} days back?"],
                     "hi": [f"अगर आज {day} है, तो {d} दिन पहले कौन सा दिन था?",
                            f"{day} से {d} दिन पहले कौन सा दिन था?",
                            f"{day} के {d} दिन पहले कौन सा वार था?"],
                     "hl": [f"Agar aaj {day} hai, toh {d} din pehle kaun sa din tha?",
                            f"{day} se {d} din pehle kaun sa din tha?",
                            f"{day} ke {d} din pehle kaun sa vaar tha?"]}, lang)
        expr = f"{day} - {d}"
    ans = {"en": f"It is {x}.", "hi": f"{x}।", "hl": f"{x}."}[lang]
    return q, f"<<{expr}={x}>> {ans}", x, days, ("weekday", i, d if after else -d)


# (comparative, word for the first of the chain, word for the last). The chain is written in the
# comparative's direction, so first() is the superlative of the comparative in the facts.
# No "taller/shorter" (लंबा, lamba): that is the test's own fact sentence.
TRAITS12 = {"en": [("older", "oldest", "youngest"), ("younger", "youngest", "oldest"), ("heavier", "heaviest", "lightest"),
                   ("lighter", "lightest", "heaviest"), ("faster", "fastest", "slowest"), ("slower", "slowest", "fastest"),
                   ("richer", "richest", "poorest"), ("stronger", "strongest", "weakest"), ("bigger", "biggest", "smallest")],
            "hi": [("बड़ा", "बड़ा", "छोटा"), ("छोटा", "छोटा", "बड़ा"), ("भारी", "भारी", "हल्का"), ("हल्का", "हल्का", "भारी"),
                   ("तेज़", "तेज़", "धीमा"), ("धीमा", "धीमा", "तेज़"), ("अमीर", "अमीर", "ग़रीब"), ("ताकतवर", "ताकतवर", "कमज़ोर")],
            "hl": [("bada", "bada", "chhota"), ("chhota", "chhota", "bada"), ("bhaari", "bhaari", "halka"), ("halka", "halka", "bhaari"),
                   ("tez", "tez", "dheema"), ("dheema", "dheema", "tez"), ("ameer", "ameer", "gareeb"), ("taakatwar", "taakatwar", "kamzor")]}
FEM.update({"हल्का": "हल्की", "धीमा": "धीमी", "halka": "halki", "dheema": "dheemi"})


def order_v12(r, lang):
    k = r.choice([3, 3, 3, 4])
    ppl = []
    while len(ppl) < k:
        p = who(r, lang)
        if p not in ppl:
            ppl.append(p)
    more, top, bottom = r.choice(TRAITS12[lang])
    ask_top = r.random() < 0.5
    x, fn, word = (ppl[0], "first", top) if ask_top else (ppl[-1], "last", bottom)
    pairs = list(zip(ppl, ppl[1:]))
    if r.random() < 0.5:
        r.shuffle(pairs)                               # facts in any order half the time
    if lang == "en":
        facts = " ".join(f"{a} is {more} than {b}." for a, b in pairs)
        q = f"{facts} " + r.choice([f"Who is the {word}?", f"Which of them is the {word}?", f"Who is {word} of all?"])
        ans = f"{x} is the {word}."
    elif lang == "hi":
        facts = " ".join(f"{a}, {b} से {fem(a, more)} है।" for a, b in pairs)
        q = f"{facts} " + r.choice([f"सबसे {word} कौन है?", f"इनमें सबसे {word} कौन है?"])
        ans = f"{x} सबसे {fem(x, word)} है।"
    else:
        facts = " ".join(f"{a} {b} se {fem(a, more)} hai." for a, b in pairs)
        q = f"{facts} " + r.choice([f"Sabse {word} kaun hai?", f"Inmein sabse {word} kaun hai?"])
        ans = f"{x} sabse {fem(x, word)} hai."
    return q, f"<<{fn}({' > '.join(ppl)})={x}>> {ans}", x, ppl, ("order", *ppl)


CMP_WORDS = {"en": {">": ["bigger", "greater", "larger", "more"], "<": ["smaller", "less", "lower"]},
             "hi": {">": ["ज़्यादा", "बड़ा", "अधिक"], "<": ["कम", "छोटा"]},
             "hl": {">": ["zyada", "bada", "adhik"], "<": ["kam", "chhota"]}}


def compare_v12(r, lang):
    a, b = r.sample(range(10, 9999), 2)
    yes = {"en": ("yes", "no"), "hi": ("हाँ", "नहीं"), "hl": ("haan", "nahi")}[lang]
    op = r.choice([">", "<"])
    w = r.choice(CMP_WORDS[lang][op])
    ok = a > b if op == ">" else a < b
    x = yes[0] if ok else yes[1]
    if lang == "en":
        q = r.choice([f"Is {a} {w} than {b}?", f"Tell me yes or no: is {a} {w} than {b}?",
                      f"Is the number {a} {w} than {b}? Reply yes or no.", f"{a} and {b}: is {a} the {w} one?"])
    elif lang == "hi":
        q = r.choice([f"क्या {a}, {b} से {w} है?", f"{a}, {b} से {w} है क्या?", f"क्या संख्या {a}, संख्या {b} से {w} है? हाँ या नहीं बताइए।",
                      f"हाँ या नहीं: {a} क्या {b} से {w} है?"])
    else:
        q = r.choice([f"Kya {a} {b} se {w} hai?", f"{a}, {b} se {w} hai kya?", f"Kya number {a}, number {b} se {w} hai? Haan ya nahi batao.",
                      f"Haan ya nahi: {a} kya {b} se {w} hai?"]
                     + ([f"Kya {a} {w} hai {b} se?"] if w != "bada" else []))   # not the test's "Kya a bada hai b se?"
    return q, f"<<{a} {op} {b}={'yes' if ok else 'no'}>> {x.capitalize() if lang != 'hi' else x}{END[lang]}", x, list(yes), ("compare", a, b)


KINDS = {"money": money_left, "total": total_cost, "multiply": groups, "share": share, "diff": difference,
         "clock": clock, "weekday": weekday, "order": order, "compare": compare}
GRADE_KIND = {"money": "money", "total": "money", "multiply": "multiply", "share": "multiply", "diff": "money",
              "clock": "clock", "weekday": "weekday", "order": "order", "compare": "compare"}


def runs(q: str, n: int = 8) -> set:
    w = re.findall(r"\w+", q.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def test_sigs() -> set:
    """Weekday and order test items by what makes them the same item: the start day and the count, the
    set of people. (build_train.test_keys keys them by their numbers alone, which for an order item is
    none at all and would keep every order item out.)"""
    sigs = set()
    for t in map(json.loads, open(HERE / "reasoning_set.jsonl", encoding="utf-8")):
        if t["kind"] == "weekday":
            day = next(d for d in t["options"] if d in t["q"])
            sigs.add(("weekday", day, int(re.findall(r"\d+", t["q"])[0])))
        elif t["kind"] == "order":
            sigs.add(("order", frozenset(t["options"])))
    return sigs


def sig_of(kind: str, sig: tuple, lang: str):
    if kind == "weekday":
        return ("weekday", DAYS[lang][sig[1]], abs(sig[2]))
    if kind == "order":
        return ("order", frozenset(sig[1:]))
    return None


V12_KINDS = {**KINDS, "weekday": weekday_v12, "order": order_v12, "compare": compare_v12}
V12_TIMES = {"order": 2.5, "weekday": 2.0, "compare": 2.0, "money": 2.0}    # rows per kind, times --per


# v15: v14 with calculator checks on validation (17 Dec) still missed order chains the model put together wrong
# (a person left out or written twice, 21 of 112; nearly all from facts given out of order or four people),
# Hinglish day names written as other words ("Shan invoice", "Rav@gmail") and digits copied wrong in money
# and total sums. So: order chains of 3-5 people with facts out of order 80% of the time, and more weekday,
# money and total rows. Same templates and checks as v12; a new seed; no question of calc_v12 (its validation
# set is the selection set).
def order_v15(r, lang):
    k = r.choice([3, 4, 4, 5])
    ppl = []
    while len(ppl) < k:
        p = who(r, lang)
        if p not in ppl:
            ppl.append(p)
    more, top, bottom = r.choice(TRAITS12[lang])
    ask_top = r.random() < 0.5
    x, fn, word = (ppl[0], "first", top) if ask_top else (ppl[-1], "last", bottom)
    pairs = list(zip(ppl, ppl[1:]))
    if r.random() < 0.8:
        r.shuffle(pairs)
    if lang == "en":
        facts = " ".join(f"{a} is {more} than {b}." for a, b in pairs)
        q = f"{facts} " + r.choice([f"Who is the {word}?", f"Which of them is the {word}?", f"Who is {word} of all?"])
        ans = f"{x} is the {word}."
    elif lang == "hi":
        facts = " ".join(f"{a}, {b} से {fem(a, more)} है।" for a, b in pairs)
        q = f"{facts} " + r.choice([f"सबसे {word} कौन है?", f"इनमें सबसे {word} कौन है?"])
        ans = f"{x} सबसे {fem(x, word)} है।"
    else:
        facts = " ".join(f"{a} {b} se {fem(a, more)} hai." for a, b in pairs)
        q = f"{facts} " + r.choice([f"Sabse {word} kaun hai?", f"Inmein sabse {word} kaun hai?"])
        ans = f"{x} sabse {fem(x, word)} hai."
    return q, f"<<{fn}({' > '.join(ppl)})={x}>> {ans}", x, ppl, ("order", *ppl)


V15_KINDS = {**V12_KINDS, "order": order_v15}
V15_TIMES = {"order": 3.0, "weekday": 2.5, "money": 2.5, "total": 1.5, "clock": 1.5, "compare": 1.0}


def frame(q: str) -> str:
    """A question's wording with numbers, names and days blanked: two questions with the same frame are the
    same template."""
    t = re.sub(r"[\d०-९]+", "N", q)
    for w in sorted(FRAME_WORDS, key=len, reverse=True):
        t = t.replace(w, "P")
    return re.sub(r"\s+", " ", t).strip().lower()


FRAME_WORDS = (set(NAMES) | set(NAMES_HI.values()) | set(MORE_HI) | set(MORE_HI.values()) | set(V12_HI) | set(V12_HI.values())
               | {d for ds in DAYS.values() for d in ds})


def build(per: int, seed: int = 1215, version: str = "v12"):
    VERSION["v"] = version
    r = random.Random(seed)
    keys, test_q = test_keys()
    sigs = test_sigs()
    test_runs = set().union(*(runs(q) for q in test_q))
    tests = [json.loads(l) for l in open(HERE / "reasoning_set.jsonl", encoding="utf-8")]
    FRAME_WORDS.update(o for t in tests for o in t.get("options", []) if t["kind"] == "order")
    test_frames = {frame(t["q"]) for t in tests}
    kinds = {"v11": KINDS, "v12": V12_KINDS, "v15": V15_KINDS}[version]
    times = V15_TIMES if version == "v15" else V12_TIMES
    rows, seen, drop = [], set(), Counter()
    if version == "v15":                       # calc_v12's questions: its validation set picks the models
        for f in ("train.jsonl", "validation.jsonl"):
            seen |= {json.loads(l)["question"] for l in open(OUT.parent / "calc_v12" / f, encoding="utf-8")}
    for kind, make in kinds.items():
        n_kind = per if version == "v11" else int(per * times.get(kind, 1))
        for lang in ("en", "hi", "hl"):
            made = tries = 0
            while made < n_kind and tries < n_kind * 30:
                tries += 1
                q, a, key, opts, sig = make(r, lang)
                nums = tuple(int(n) for n in re.findall(r"\d+", q))
                own = sig_of(kind, sig, lang)
                if q in test_q or (own in sigs if own else (GRADE_KIND[kind], nums) in keys):
                    drop["test overlap: same numbers or names"] += 1; continue
                if version != "v11" and frame(q) in test_frames:
                    drop["test overlap: same wording (numbers, names, days blanked)"] += 1; continue
                if runs(q) & test_runs:
                    drop["test overlap: shares an 8-word run"] += 1; continue
                if q in seen:
                    drop["duplicate (or a calc_v12 question)"] += 1; continue
                if not check_steps(a):
                    drop["a step's result is not the calculator's"] += 1; continue
                g = {"kind": GRADE_KIND[kind], "answer": key, **({"options": opts} if opts else {})}
                if not grade(g, a):
                    drop["the test grader rejects the answer"] += 1; continue
                seen.add(q)
                # "lang" picks the training prompt (make_qa.PROMPTS); the app picks it by script
                # (make_qa.template_for), so Hinglish, in Latin letters, gets the English prompt.
                rows.append({"question": q, "answer": a, "lang": "hi" if lang == "hi" else "en", "language": lang,
                             "kind": kind, "key": key, "src": "anulm_written", "gen": "build_calc_train"})
                made += 1
    r.shuffle(rows)
    return rows, drop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per", type=int, default=400, help="rows per kind and language (v12: weak kinds times V12_TIMES)")
    ap.add_argument("--version", default="v12", choices=["v11", "v12", "v15"], help="v11 rebuilds v11's data exactly")
    ap.add_argument("--seed", type=int, default=1215, help="v15 uses 1217")
    ap.add_argument("--out", default=None, help="output folder (default data/reasoning/calc for v11, calc_v12 for v12)")
    a = ap.parse_args()
    rows, drop = build(a.per, seed=a.seed, version=a.version)
    out = Path(a.out) if a.out else (OUT if a.version == "v11" else OUT.parent / f"calc_{a.version}")
    out.mkdir(parents=True, exist_ok=True)
    n_val = max(len(rows) // 25, 1)
    for name, part in (("validation.jsonl", rows[:n_val]), ("train.jsonl", rows[n_val:])):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part), encoding="utf-8")
        print(f"{len(part):6d} rows -> {out}/{name}")
    print("by kind:", dict(Counter(r['kind'] for r in rows)))
    print("dropped:", dict(drop))


if __name__ == "__main__":
    main()
