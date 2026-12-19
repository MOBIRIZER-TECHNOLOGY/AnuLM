"""Class 1-5 maths questions for the topics the local model could not write (own work, no model, no outside text).

qwen3 answered "Shapes", "Patterns" or "Bar graphs" prompts with more mango sums (REVIEW_class1_9_qa_v1.md), so these
34 topics are written here as templates in English and Hindi. Every number in an answer is computed; facts (shapes,
days, months, solids, nets) come from the small tables below. Same seed -> same file.

    python -X utf8 experiments/tutor/build_primary_maths_v1.py     -> data/edtech/primary_maths_v1/{train,validation}.jsonl
"""
from __future__ import annotations

import collections
import difflib
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "edtech" / "qa")]
import check_qa as cq                                    # noqa: E402
from anulm.data.licences import check_rows               # noqa: E402

OUT = ROOT / "data" / "edtech" / "primary_maths_v1"
SEED, PER_LANG = 1219, 10
PREFIX = "pm0105_"
NAMES = [("Rani", "रानी"), ("Aman", "अमन"), ("Salma", "सलमा"), ("Ravi", "रवि"), ("Pooja", "पूजा"), ("Imran", "इमरान"),
         ("Neha", "नेहा"), ("Golu", "गोलू")]
THINGS = [("marbles", "कंचे"), ("pencils", "पेंसिलें"), ("stickers", "स्टिकर"), ("buttons", "बटन"), ("shells", "सीपियाँ")]
DAYS = [("Sunday", "रविवार"), ("Monday", "सोमवार"), ("Tuesday", "मंगलवार"), ("Wednesday", "बुधवार"),
        ("Thursday", "गुरुवार"), ("Friday", "शुक्रवार"), ("Saturday", "शनिवार")]
MONTHS = [("January", "जनवरी", 31), ("February", "फ़रवरी", 28), ("March", "मार्च", 31), ("April", "अप्रैल", 30),
          ("May", "मई", 31), ("June", "जून", 30), ("July", "जुलाई", 31), ("August", "अगस्त", 31),
          ("September", "सितंबर", 30), ("October", "अक्टूबर", 31), ("November", "नवंबर", 30), ("December", "दिसंबर", 31)]
# English, Hindi, Hindi before a postposition (केला -> केले की पंक्ति)
FRUITS = [("mango", "आम", "आम"), ("banana", "केला", "केले"), ("apple", "सेब", "सेब"), ("guava", "अमरूद", "अमरूद"),
          ("orange", "संतरा", "संतरे")]

T = collections.defaultdict(list)          # topic id -> template functions and fact lists


def topic(tid):
    def deco(f):
        T[tid].append(f)
        return f
    return deco


def facts(tid, rows):
    """hand-written (en question, en answer, hi question, hi answer); each is used once"""
    T[tid].append([both(*r) for r in rows])


def both(eq, ea, hq, ha):
    return {"en": (eq, ea), "hi": (hq, ha)}


def lakh(n: int) -> str:
    """Indian commas: 1250000 -> 12,50,000"""
    s = str(n)
    head, tail, parts = s[:-3], s[-3:], []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + parts + [tail])


def factors(n):
    return [k for k in range(1, n + 1) if n % k == 0]


def js(xs):
    return ", ".join(map(str, xs))


def plus(xs):
    return " + ".join(map(str, xs))


# ---------------------------------------------------------------- Class 1
@topic("mat.01.01.04")
def after(r):
    n = r.randint(3, 98)
    return both(f"Which number comes just after {n}?", f"Count one more: {n}, {n+1}. Answer: {n+1}",
                f"{n} के ठीक बाद कौन-सी संख्या आती है?", f"एक आगे गिनो: {n}, {n+1}। उत्तर: {n+1}")


@topic("mat.01.01.04")
def before(r):
    n = r.randint(3, 98)
    return both(f"Which number comes just before {n}?", f"Count one back: {n}, {n-1}. Answer: {n-1}",
                f"{n} से ठीक पहले कौन-सी संख्या आती है?", f"एक पीछे गिनो: {n}, {n-1}। उत्तर: {n-1}")


@topic("mat.01.01.04")
def between(r):
    n = r.randint(3, 97)
    return both(f"Which number is between {n} and {n+2}?", f"Count: {n}, {n+1}, {n+2}. Answer: {n+1}",
                f"{n} और {n+2} के बीच कौन-सी संख्या है?", f"गिनो: {n}, {n+1}, {n+2}। उत्तर: {n+1}")


@topic("mat.01.01.05")
def more(r):
    a, b = r.sample(range(2, 60), 2)
    m, k = max(a, b), min(a, b)
    return both(f"Which number is more: {a} or {b}?", f"When we count, {m} comes after {k}. So {m} is more. Answer: {m}",
                f"कौन-सी संख्या ज़्यादा है: {a} या {b}?", f"गिनती में {m}, {k} के बाद आता है। इसलिए {m} ज़्यादा है। उत्तर: {m}")


@topic("mat.01.01.05")
def fewer(r):
    (p, ph), (q, qh) = r.sample(NAMES, 2)
    t, th = r.choice(THINGS)
    a, b = r.sample(range(2, 20), 2)
    w, wh = (p, ph) if a < b else (q, qh)
    m, k = max(a, b), min(a, b)
    return both(f"{p} has {a} {t} and {q} has {b} {t}. Who has fewer, and how many fewer?",
                f"{k} is less than {m}. {m} - {k} = {m-k}. Answer: {w} has {m-k} fewer",
                f"{ph} के पास {a} {th} हैं और {qh} के पास {b} {th} हैं। किसके पास कम हैं, और कितने कम?",
                f"{k}, {m} से कम है। {m} - {k} = {m-k}। उत्तर: {wh} के पास {m-k} कम")


facts("mat.01.03.01", [
    ("What shape is a chapati?", "A chapati is round, so it is a circle.",
     "रोटी का आकार कैसा होता है?", "रोटी गोल होती है, इसलिए उसका आकार वृत्त है।"),
    ("How many sides does a triangle have?", "Count the sides: 1, 2, 3. A triangle has 3 sides.",
     "त्रिभुज की कितनी भुजाएँ होती हैं?", "भुजाएँ गिनो: 1, 2, 3। त्रिभुज की 3 भुजाएँ होती हैं।"),
    ("How many corners does a square have?", "Count the corners: 1, 2, 3, 4. A square has 4 corners.",
     "वर्ग के कितने कोने होते हैं?", "कोने गिनो: 1, 2, 3, 4। वर्ग के 4 कोने होते हैं।"),
    ("Does a circle have any corners?", "No. A circle is round all the way, so it has 0 corners.",
     "क्या वृत्त में कोई कोना होता है?", "नहीं। वृत्त चारों ओर से गोल होता है, इसलिए उसमें 0 कोने होते हैं।"),
    ("Which shape has 4 equal sides: a square or a triangle?",
     "A triangle has only 3 sides. A square has 4 equal sides. Answer: square",
     "किस आकार की 4 बराबर भुजाएँ होती हैं: वर्ग या त्रिभुज?",
     "त्रिभुज की केवल 3 भुजाएँ होती हैं। वर्ग की 4 बराबर भुजाएँ होती हैं। उत्तर: वर्ग"),
    ("What shape is a page of a notebook that is taller than it is wide?",
     "It has 4 corners, 2 long sides and 2 short sides. It is a rectangle.",
     "कॉपी का पन्ना चौड़ाई से ज़्यादा लंबा है। उसका आकार कैसा है?",
     "उसके 4 कोने, 2 लंबी और 2 छोटी भुजाएँ होती हैं। वह आयत है।"),
    ("Can a ball roll? Why?", "Yes. A ball is round on every side, so it rolls.",
     "क्या गेंद लुढ़कती है? क्यों?", "हाँ। गेंद हर तरफ़ से गोल होती है, इसलिए लुढ़कती है।"),
    ("Which one slides but does not roll: a ball or a brick?",
     "A brick has flat sides, so it slides. A ball rolls. Answer: brick",
     "कौन-सी चीज़ खिसकती है पर लुढ़कती नहीं: गेंद या ईंट?",
     "ईंट की सतह चपटी होती है, इसलिए वह खिसकती है। गेंद लुढ़कती है। उत्तर: ईंट"),
    ("What shape does a samosa look like from the front?", "It has 3 sides and 3 corners. It looks like a triangle.",
     "सामने से देखने पर समोसा किस आकार जैसा लगता है?", "उसकी 3 भुजाएँ और 3 कोने दिखते हैं। वह त्रिभुज जैसा लगता है।"),
    ("What shape is the face of a one-rupee coin?", "The coin is round, so its face is a circle.",
     "एक रुपये के सिक्के का आकार कैसा होता है?", "सिक्का गोल होता है, इसलिए उसका आकार वृत्त है।")])

facts("mat.01.03.02", [
    ("A cat sits on a table and a ball lies under the table. Which one is on top?",
     "The cat is on the table, so it is on top. Answer: the cat",
     "बिल्ली मेज़ के ऊपर बैठी है और गेंद मेज़ के नीचे पड़ी है। ऊपर कौन है?", "मेज़ के ऊपर बिल्ली है। उत्तर: बिल्ली"),
    ("A pencil is in the box and an eraser is beside the box. Which one is inside?",
     "The pencil is in the box, so it is inside. Answer: the pencil",
     "पेंसिल डिब्बे में है और रबर डिब्बे के बाहर है। अंदर क्या है?", "डिब्बे में पेंसिल है, इसलिए वह अंदर है। उत्तर: पेंसिल"),
    ("Which one is at the bottom of a room: the roof or the floor?",
     "We stand on the floor, so it is at the bottom. Answer: the floor",
     "छत और फ़र्श में से कमरे में नीचे क्या होता है?", "हम फ़र्श पर खड़े होते हैं, इसलिए वह नीचे है। उत्तर: फ़र्श"),
    ("A bird was in its cage. It flew out. Is it inside or outside now?", "It has left the cage. Answer: outside",
     "चिड़िया पिंजरे में थी। वह उड़कर निकल गई। अब वह अंदर है या बाहर?", "वह पिंजरे से निकल गई है। उत्तर: बाहर"),
    ("A red book lies on top of a blue book. Which book is at the bottom?",
     "The red book is on top, so the blue one is under it. Answer: the blue book",
     "लाल किताब नीली किताब के ऊपर रखी है। नीचे कौन-सी किताब है?",
     "लाल किताब ऊपर है, इसलिए उसके नीचे नीली है। उत्तर: नीली किताब"),
    ("A fish is in the pond and a frog sits on the bank. Who is outside the water?",
     "The fish is in the water. The frog is on the bank. Answer: the frog",
     "मछली तालाब के पानी में है और मेंढक किनारे पर बैठा है। पानी के बाहर कौन है?",
     "मछली पानी के अंदर है। मेंढक किनारे पर है। उत्तर: मेंढक"),
    ("Where do you wear a cap: on your head or on your feet?", "A cap goes on the head, at the top of the body. Answer: on the head",
     "टोपी कहाँ पहनते हैं: सिर पर या पैरों में?", "सिर शरीर में सबसे ऊपर होता है, टोपी वहीं पहनते हैं। उत्तर: सिर पर"),
    ("Three boxes are in a pile: green on top, then yellow, then red. Which box is at the bottom?",
     "From top to bottom: green, yellow, red. Answer: red",
     "तीन डिब्बे एक के ऊपर एक रखे हैं: सबसे ऊपर हरा, फिर पीला, फिर लाल। सबसे नीचे कौन-सा है?",
     "ऊपर से नीचे: हरा, पीला, लाल। उत्तर: लाल")])

facts("mat.01.04.01", [
    ("Which is heavier: a brick or a feather?", "A brick is hard to lift and a feather is very light. Answer: the brick",
     "कौन ज़्यादा भारी है: ईंट या पंख?", "ईंट उठाने में भारी लगती है और पंख बहुत हल्का होता है। उत्तर: ईंट"),
    ("Which is lighter: a leaf or a bucket full of water?", "A leaf is so light that it can fly in the wind. Answer: the leaf",
     "कौन ज़्यादा हल्का है: पत्ता या पानी से भरी बाल्टी?", "पत्ता इतना हल्का है कि हवा में उड़ जाता है। उत्तर: पत्ता"),
    ("Which is longer: a train or a bus?", "A train has many coaches joined together. Answer: the train",
     "कौन ज़्यादा लंबी है: रेलगाड़ी या बस?", "रेलगाड़ी में बहुत सारे डिब्बे जुड़े होते हैं। उत्तर: रेलगाड़ी"),
    ("On a see-saw, Golu's side goes down and Neha's side goes up. Who is heavier?", "The heavier side goes down. Answer: Golu",
     "सी-सॉ झूले पर गोलू की तरफ़ नीचे और नेहा की तरफ़ ऊपर है। किसका वज़न ज़्यादा है?", "भारी तरफ़ नीचे जाती है। उत्तर: गोलू का")])


@topic("mat.01.04.01")
def ribbon(r):
    a, b = r.sample(range(3, 15), 2)
    c1, c2 = r.sample([("red", "लाल"), ("blue", "नीला"), ("green", "हरा"), ("yellow", "पीला")], 2)
    w, m, k = c1 if a > b else c2, max(a, b), min(a, b)
    return both(f"The {c1[0]} ribbon is {a} blocks long and the {c2[0]} ribbon is {b} blocks long. Which ribbon is longer?",
                f"{m} blocks is more than {k} blocks. Answer: the {w[0]} ribbon",
                f"{c1[1]} फ़ीता {a} गुटकों जितना लंबा है और {c2[1]} फ़ीता {b} गुटकों जितना। कौन-सा फ़ीता ज़्यादा लंबा है?",
                f"{m} गुटके, {k} गुटकों से ज़्यादा हैं। उत्तर: {w[1]} फ़ीता")


@topic("mat.01.04.02")
def coins(r):
    c = sorted(r.choices([1, 2, 5, 10], k=r.choice([2, 3])), reverse=True)
    show = ", ".join(f"₹{x}" for x in c)
    return both(f"You have these coins: {show}. How much money is it in all?", f"{plus(c)} = {sum(c)}. Answer: ₹{sum(c)}",
                f"तुम्हारे पास ये सिक्के हैं: {show}। कुल कितने रुपये हुए?", f"{plus(c)} = {sum(c)}। उत्तर: ₹{sum(c)}")


@topic("mat.01.04.02")
def how_many_coins(r):
    c, n = r.choice([(1, 5), (2, 5), (5, 2), (5, 4), (1, 10), (10, 2), (10, 5), (2, 10)])
    steps = js(range(c, c * n + 1, c))
    return both(f"How many ₹{c} coins make ₹{c*n}?", f"Count by {c}: {steps}. That is {n} coins. Answer: {n}",
                f"₹{c} के कितने सिक्के मिलकर ₹{c*n} बनाते हैं?", f"{c}-{c} करके गिनो: {steps}। ये {n} सिक्के हुए। उत्तर: {n}")


facts("mat.01.04.03", [
    ("How many days are there in a week?",
     "There are 7 days: Sunday, Monday, Tuesday, Wednesday, Thursday, Friday and Saturday.",
     "एक सप्ताह में कितने दिन होते हैं?",
     "एक सप्ताह में 7 दिन होते हैं: रविवार, सोमवार, मंगलवार, बुधवार, गुरुवार, शुक्रवार और शनिवार।")])


@topic("mat.01.04.03")
def day(r):
    i = r.randrange(7)
    (b, bh), (d, dh), (a, ah) = DAYS[i - 1], DAYS[i], DAYS[(i + 1) % 7]
    return r.choice([
        both(f"Which day comes after {d}?", f"The day after {d} is {a}.", f"{dh} के बाद कौन-सा दिन आता है?", f"{dh} के बाद {ah} आता है।"),
        both(f"Which day comes before {d}?", f"The day before {d} is {b}.", f"{dh} से पहले कौन-सा दिन आता है?", f"{dh} से पहले {bh} आता है।"),
        both(f"Today is {d}. What day was it yesterday, and what day will it be tomorrow?", f"Yesterday was {b} and tomorrow will be {a}.",
             f"आज {dh} है। बीते कल कौन-सा दिन था और आने वाले कल कौन-सा दिन होगा?", f"बीते कल {bh} था और आने वाले कल {ah} होगा।")])


@topic("mat.01.04.04")
def repeat(r):
    k = r.choice([2, 3])
    s = r.sample([("circle", "वृत्त"), ("square", "वर्ग"), ("triangle", "त्रिभुज"), ("star", "तारा")], k)
    n = 2 * k + r.randrange(k)
    part, w = [s[i % k] for i in range(n)], s[n % k]
    return both(f"What comes next in this pattern: {js(p[0] for p in part)}, ...?",
                f"The part that repeats is {js(p[0] for p in s)}. Answer: {w[0]}",
                f"इस पैटर्न में आगे क्या आएगा: {js(p[1] for p in part)}, ...?",
                f"बार-बार आने वाला हिस्सा है: {js(p[1] for p in s)}। उत्तर: {w[1]}")


@topic("mat.01.04.04")
def grow(r):
    d = r.choice([1, 2, 5, 10])
    a = r.randint(1, 9) if d < 5 else d
    x = [a + d * i for i in range(5)]
    return both(f"What number comes next: {js(x[:4])}, ...?", f"Each number is {d} more than the one before. {x[3]} + {d} = {x[4]}. Answer: {x[4]}",
                f"आगे कौन-सी संख्या आएगी: {js(x[:4])}, ...?", f"हर संख्या पिछली से {d} ज़्यादा है। {x[3]} + {d} = {x[4]}। उत्तर: {x[4]}")


# ---------------------------------------------------------------- Class 2
@topic("mat.02.01.01")
def hto(r):
    h, t, o = (r.randint(1, 9) for _ in range(3))
    n, e = 100 * h + 10 * t + o, plus([100 * h, 10 * t, o])
    return r.choice([
        both(f"How many hundreds, tens and ones are there in {n}?", f"{n} = {e}. Hundreds: {h}, tens: {t}, ones: {o}",
             f"{n} में कितने सैकड़े, दहाई और इकाई हैं?", f"{n} = {e}। सैकड़ा: {h}, दहाई: {t}, इकाई: {o}"),
        both(f"A number has {h} in the hundreds place, {t} in the tens place and {o} in the ones place. What is it?", f"{e} = {n}. Answer: {n}",
             f"एक संख्या में सैकड़े के स्थान पर {h}, दहाई पर {t} और इकाई पर {o} है। वह संख्या क्या है?", f"{e} = {n}। उत्तर: {n}")])


@topic("mat.02.01.02")
def odd_even(r):
    n = r.randint(11, 99)
    o, e = n % 10, n % 2 == 0
    return both(f"Is {n} odd or even?", f"The ones digit is {o}. Numbers ending in {'0, 2, 4, 6 or 8 are even' if e else '1, 3, 5, 7 or 9 are odd'}. Answer: {'even' if e else 'odd'}",
                f"{n} सम है या विषम?", f"इकाई का अंक {o} है। जिन संख्याओं के अंत में {'0, 2, 4, 6 या 8 हो, वे सम' if e else '1, 3, 5, 7 या 9 हो, वे विषम'} होती हैं। उत्तर: {'सम' if e else 'विषम'}")


@topic("mat.02.01.02")
def pairs(r):
    n = r.randint(6, 25)
    p = n // 2
    if n % 2:
        return both(f"{n} children stand in pairs. Is any child left without a partner?", f"{n} children make {p} pairs and 1 child is left. So {n} is odd. Answer: yes, 1 child",
                    f"{n} बच्चे दो-दो की जोड़ी में खड़े होते हैं। क्या कोई बच्चा अकेला बचता है?", f"{p} जोड़ियाँ बनती हैं और 1 बच्चा बचता है। इसलिए {n} विषम है। उत्तर: हाँ, 1 बच्चा")
    return both(f"{n} children stand in pairs. Is any child left without a partner?", f"{n} children make {p} pairs and nobody is left. So {n} is even. Answer: no",
                f"{n} बच्चे दो-दो की जोड़ी में खड़े होते हैं। क्या कोई बच्चा अकेला बचता है?", f"{p} जोड़ियाँ बनती हैं और कोई नहीं बचता। इसलिए {n} सम है। उत्तर: नहीं")


@topic("mat.02.03.01")
def repeated(r):
    n, k = r.randint(2, 6), r.randint(2, 9)
    c = r.choice([("plates", "plate", "laddoos", "थालियाँ", "थाली", "लड्डू"), ("bags", "bag", "books", "थैले", "थैले", "किताबें"),
                  ("rows", "row", "chairs", "कतारें", "कतार", "कुर्सियाँ")])
    return both(f"There are {n} {c[0]} with {k} {c[2]} in each {c[1]}. Add to find the total, then write it as multiplication.",
                f"{plus([k]*n)} = {n*k}. As multiplication: {n} × {k} = {n*k}. Answer: {n*k} {c[2]}",
                f"{n} {c[3]} हैं। हर {c[4]} में {k} {c[5]} हैं। जोड़कर कुल बताओ, फिर उसे गुणा में लिखो।",
                f"{plus([k]*n)} = {n*k}। गुणा में: {n} × {k} = {n*k}। उत्तर: {n*k} {c[5]}")


facts("mat.02.04.01", [
    ("Is the edge of a ruler straight or curved?", "We draw straight lines along it. Answer: straight",
     "स्केल (पैमाने) का किनारा सीधा होता है या घुमावदार?", "हम उसके सहारे सीधी रेखा खींचते हैं। उत्तर: सीधा"),
    ("Is the edge of a bangle straight or curved?", "A bangle is round, so its edge is curved.",
     "चूड़ी का किनारा सीधा होता है या घुमावदार?", "चूड़ी गोल होती है, इसलिए उसका किनारा घुमावदार होता है।"),
    ("How many straight lines do you need to draw a triangle?", "A triangle has 3 sides. Answer: 3 straight lines",
     "त्रिभुज बनाने के लिए कितनी सीधी रेखाएँ चाहिए?", "त्रिभुज की 3 भुजाएँ होती हैं। उत्तर: 3 सीधी रेखाएँ"),
    ("Which shape is drawn with a curved line: a circle or a square?", "A square has 4 straight sides. A circle has none. Answer: a circle",
     "कौन-सा आकार घुमावदार रेखा से बनता है: वृत्त या वर्ग?", "वर्ग की 4 सीधी भुजाएँ होती हैं, वृत्त की एक भी नहीं। उत्तर: वृत्त"),
    ("How are a square and a rectangle alike, and how are they different?",
     "Both have 4 sides and 4 square corners. All 4 sides of a square are equal. In a rectangle, only the opposite sides have to be equal.",
     "वर्ग और आयत में क्या एक जैसा है और क्या अलग?",
     "दोनों की 4 भुजाएँ और 4 सीधे कोने होते हैं। वर्ग की चारों भुजाएँ बराबर होती हैं। आयत में केवल आमने-सामने की भुजाओं का बराबर होना ज़रूरी है।"),
    ("Is a lamp post like a standing line or a sleeping line?", "It goes straight up, so it is like a standing line.",
     "बिजली का खंभा खड़ी रेखा जैसा है या पड़ी रेखा जैसा?", "वह सीधा ऊपर की ओर जाता है, इसलिए खड़ी रेखा जैसा है।"),
    ("You fold a square sheet from one corner to the opposite corner. What shape do you get?",
     "The fold makes a long side, and two sides of the square are left. That is 3 sides. Answer: a triangle",
     "वर्ग के आकार का काग़ज़ एक कोने से सामने वाले कोने तक मोड़ो। कौन-सा आकार बनेगा?",
     "मोड़ से एक लंबी भुजा बनती है और वर्ग की दो भुजाएँ रहती हैं। कुल 3 भुजाएँ हुईं। उत्तर: त्रिभुज"),
    ("You trace around a matchbox lying flat on paper. What shape do you get?", "It has 4 corners, 2 long sides and 2 short sides. Answer: a rectangle",
     "माचिस की डिब्बी काग़ज़ पर लिटाकर चारों ओर रेखा खींचो। कौन-सा आकार बनेगा?", "उसके 4 कोने, 2 लंबी और 2 छोटी भुजाएँ होंगी। उत्तर: आयत")])


@topic("mat.02.04.03")
def clock(r):
    h = r.randint(1, 12)
    return r.choice([
        both(f"The short hand points to {h} and the long hand points to 12. What time is it?", f"When the long hand is at 12, it is exactly the hour. Answer: {h} o'clock",
             f"घड़ी की छोटी सुई {h} पर और बड़ी सुई 12 पर है। कितने बजे हैं?", f"बड़ी सुई 12 पर हो तो पूरा घंटा होता है। उत्तर: {h} बजे"),
        both(f"The time is {h}:30. Which number does the long hand point to?", "In 30 minutes the long hand goes half way round the clock. Answer: 6",
             f"समय {h}:30 है। घड़ी की बड़ी सुई किस अंक पर है?", "30 मिनट में बड़ी सुई घड़ी का आधा चक्कर लगाती है। उत्तर: 6")])


@topic("mat.02.04.03")
def month(r):
    i = r.randrange(12)
    (m, mh, d), (a, ah, _) = MONTHS[i], MONTHS[(i + 1) % 12]
    x, xh = (" (29 in a leap year)", " (लीप वर्ष में 29)") if d == 28 else ("", "")
    return r.choice([
        both(f"Which month comes after {m}?", f"After {m} comes {a}.", f"{mh} के बाद कौन-सा महीना आता है?", f"{mh} के बाद {ah} आता है।"),
        both(f"How many days are there in {m}?", f"{m} has {d} days{x}.", f"{mh} में कितने दिन होते हैं?", f"{mh} में {d} दिन होते हैं{xh}।")])


@topic("mat.02.04.05")
def survey(r):
    fr, v = r.sample(FRUITS, 3), r.sample(range(2, 13), 3)
    e, h = js(f"{f[0]} {x}" for f, x in zip(fr, v)), js(f"{f[1]} {x}" for f, x in zip(fr, v))
    w = fr[v.index(max(v))]
    return r.choice([
        both(f"Each child chose one fruit. {e[0].upper()+e[1:]}. Which fruit was chosen the most?", f"The biggest number is {max(v)}. Answer: {w[0]}",
             f"हर बच्चे ने एक फल चुना। {h}। सबसे ज़्यादा कौन-सा फल चुना गया?", f"सबसे बड़ी संख्या {max(v)} है। उत्तर: {w[1]}"),
        both(f"Each child chose one fruit. {e[0].upper()+e[1:]}. How many children were there?", f"{plus(v)} = {sum(v)}. Answer: {sum(v)}",
             f"हर बच्चे ने एक फल चुना। {h}। कुल कितने बच्चे थे?", f"{plus(v)} = {sum(v)}। उत्तर: {sum(v)}")])


@topic("mat.02.04.05")
def missing(r):
    d, a, j = r.choice([2, 3, 5, 10]), r.randint(10, 40), r.randint(1, 3)
    x = [a + d * i for i in range(5)]
    show = js("__" if i == j else y for i, y in enumerate(x))
    return both(f"Find the missing number: {show}", f"The numbers go up by {d}. {x[j-1]} + {d} = {x[j]}. Answer: {x[j]}",
                f"छूटी हुई संख्या बताओ: {show}", f"हर बार {d} बढ़ता है। {x[j-1]} + {d} = {x[j]}। उत्तर: {x[j]}")


# ---------------------------------------------------------------- Class 3
PLACES = [("thousands", "हज़ार", 1000), ("hundreds", "सैकड़े", 100), ("tens", "दहाई", 10), ("ones", "इकाई", 1)]


@topic("mat.03.01.01")
def place_value(r):
    ds, i = r.sample(range(1, 10), 4), r.randrange(4)
    n, (p, ph, m) = int("".join(map(str, ds))), PLACES[i]
    v = ds[i] * m
    return both(f"What is the place value of {ds[i]} in {n}?", f"{ds[i]} is in the {p} place, so its value is {ds[i]} × {m} = {v}. Answer: {v}",
                f"{n} में {ds[i]} का स्थानीय मान क्या है?", f"{ds[i]}, {ph} के स्थान पर है। इसलिए उसका मान {ds[i]} × {m} = {v} है। उत्तर: {v}")


@topic("mat.03.01.01")
def expanded(r):
    ds = [r.randint(1, 9)] + [r.randint(0, 9) for _ in range(3)]
    n, e = int("".join(map(str, ds))), plus(d * m for d, (_, _, m) in zip(ds, PLACES) if d)
    return both(f"Write {n} in expanded form.", f"{n} = {e}", f"{n} को विस्तारित रूप में लिखो।", f"{n} = {e}")


@topic("mat.03.01.02")
def arrange(r):
    b, up = r.randint(1, 9) * 1000, r.random() < .5
    x = [b + y for y in r.sample(range(1, 999), 3)] if r.random() < .5 else r.sample(range(1000, 9999), 3)
    z = sorted(x, reverse=not up)
    return both(f"Arrange from {'smallest to greatest' if up else 'greatest to smallest'}: {js(x)}",
                f"Compare the thousands first, then the hundreds, tens and ones. Answer: {js(z)}",
                f"{'छोटी से बड़ी' if up else 'बड़ी से छोटी'} संख्या के क्रम में लिखो: {js(x)}",
                f"पहले हज़ार के अंकों की तुलना करो, फिर सैकड़े, दहाई और इकाई की। उत्तर: {js(z)}")


@topic("mat.03.01.02")
def make_number(r):
    ds = sorted(r.sample(range(1, 10), 3))
    g, s, sh = int("".join(map(str, ds[::-1]))), int("".join(map(str, ds))), js(r.sample(ds, 3))
    return both(f"Use the digits {sh} once each. What are the greatest and the smallest 3-digit numbers?",
                f"For the greatest, put the biggest digit first: {g}. For the smallest, put the smallest digit first: {s}. Answer: {g} and {s}",
                f"अंकों {sh} को एक-एक बार लेकर तीन अंकों की सबसे बड़ी और सबसे छोटी संख्या बनाओ।",
                f"सबसे बड़ी के लिए बड़ा अंक पहले रखो: {g}। सबसे छोटी के लिए छोटा अंक पहले रखो: {s}। उत्तर: {g} और {s}")


facts("mat.03.04.01", [
    ("How many faces, edges and corners does a cube have?", "A cube has 6 faces, 12 edges and 8 corners.",
     "घन के कितने फलक, किनारे और कोने होते हैं?", "घन के 6 फलक, 12 किनारे और 8 कोने होते हैं।"),
    ("What shape is each face of a cube?", "All 6 faces of a cube are equal squares.",
     "घन का हर फलक किस आकार का होता है?", "घन के सभी 6 फलक बराबर वर्ग होते हैं।"),
    ("Which solid shape is a brick?", "It has 6 rectangular faces, so it is a cuboid.",
     "ईंट किस ठोस आकार की होती है?", "उसके 6 आयताकार फलक होते हैं, इसलिए वह घनाभ है।"),
    ("Which solid shape is a round tin can, and what shape is its top?", "The can is a cylinder and its top is a circle.",
     "टिन का गोल डिब्बा किस ठोस आकार का होता है और उसका ऊपरी फलक कैसा है?", "डिब्बा बेलन है और उसका ऊपरी फलक वृत्त है।"),
    ("Does a ball (sphere) have any edges or corners?", "No. A sphere has one curved surface, with 0 edges and 0 corners.",
     "क्या गेंद (गोले) में कोई किनारा या कोना होता है?", "नहीं। गोले की एक ही घुमावदार सतह होती है। उसमें 0 किनारे और 0 कोने होते हैं।"),
    ("Is a square a flat shape or a solid shape?", "You can draw it on paper and it has no thickness. Answer: a flat shape",
     "वर्ग समतल आकार है या ठोस आकार?", "उसे काग़ज़ पर बना सकते हैं और उसकी मोटाई नहीं होती। उत्तर: समतल आकार"),
    ("A birthday cap has a pointed top and a round open end. Which solid shape is it like?", "It has one point and one circle, so it is like a cone.",
     "जन्मदिन की टोपी ऊपर से नुकीली और नीचे से गोल होती है। वह किस ठोस आकार जैसी है?", "उसमें एक नोक और एक वृत्त है, इसलिए वह शंकु जैसी है।"),
    ("How are a cube and a cuboid alike, and how are they different?",
     "Both have 6 faces, 12 edges and 8 corners. All the faces of a cube are equal squares. The faces of a cuboid are rectangles.",
     "घन और घनाभ में क्या एक जैसा है और क्या अलग?",
     "दोनों के 6 फलक, 12 किनारे और 8 कोने होते हैं। घन के सभी फलक बराबर वर्ग होते हैं। घनाभ के फलक आयत होते हैं।")])


@topic("mat.03.04.02")
def metres(r):
    m, c = r.randint(1, 9), r.randint(1, 19) * 5
    t = 100 * m + c
    return r.choice([
        both(f"Change {m} m {c} cm into centimetres.", f"1 m = 100 cm, so {m} m = {m*100} cm. {m*100} + {c} = {t}. Answer: {t} cm",
             f"{m} मीटर {c} सेंटीमीटर को सेंटीमीटर में बदलो।", f"1 मीटर = 100 सेंटीमीटर, इसलिए {m} मीटर = {m*100} सेंटीमीटर। {m*100} + {c} = {t}। उत्तर: {t} सेंटीमीटर"),
        both(f"How many metres and centimetres are there in {t} cm?", f"100 cm = 1 m. {t} = {m*100} + {c}. Answer: {m} m {c} cm",
             f"{t} सेंटीमीटर में कितने मीटर और कितने सेंटीमीटर होते हैं?", f"100 सेंटीमीटर = 1 मीटर। {t} = {m*100} + {c}। उत्तर: {m} मीटर {c} सेंटीमीटर")])


@topic("mat.03.04.06")
def rule(r):
    d, up = r.choice([3, 4, 6, 25, 50, 100]), r.random() < .6
    a = r.randint(1, 12) * d + r.choice([0, 0, 1, 2]) + (0 if up else 5 * d)
    s = 1 if up else -1
    x, g = [a + s * d * i for i in range(6)], "+" if up else "-"
    return both(f"Find the rule and the next two numbers: {js(x[:4])}, ...",
                f"Rule: {'add' if up else 'subtract'} {d} each time. {x[3]} {g} {d} = {x[4]} and {x[4]} {g} {d} = {x[5]}. Answer: {x[4]}, {x[5]}",
                f"नियम पहचानो और अगली दो संख्याएँ बताओ: {js(x[:4])}, ...",
                f"नियम: हर बार {d} {'जोड़ो' if up else 'घटाओ'}। {x[3]} {g} {d} = {x[4]} और {x[4]} {g} {d} = {x[5]}। उत्तर: {x[4]}, {x[5]}")


@topic("mat.03.04.07")
def pictograph(r):
    k, (a, b), v = r.choice([2, 5, 10]), r.sample(FRUITS, 2), r.sample(range(2, 9), 2)
    w, d = (a, b)[v[1] > v[0]], abs(v[0] - v[1])
    e = f"In a pictograph, one picture stands for {k} fruits. There are {v[0]} pictures in the {a[0]} row and {v[1]} in the {b[0]} row."
    h = f"एक चित्र-आलेख में एक चित्र {k} फलों को दिखाता है। {a[2]} की पंक्ति में {v[0]} और {b[2]} की पंक्ति में {v[1]} चित्र हैं।"
    return r.choice([
        both(f"{e} How many fruits does the {a[0]} row show?", f"{v[0]} pictures × {k} = {v[0]*k}. Answer: {v[0]*k}",
             f"{h} {a[2]} की पंक्ति कितने फल दिखाती है?", f"{v[0]} चित्र × {k} = {v[0]*k}। उत्तर: {v[0]*k}"),
        both(f"{e} Which row shows more fruits, and how many more?", f"The difference is {max(v)} - {min(v)} = {d} picture{'s' if d > 1 else ''}, and {d} × {k} = {d*k}. Answer: the {w[0]} row, {d*k} more",
             f"{h} कौन-सी पंक्ति ज़्यादा फल दिखाती है, और कितने ज़्यादा?", f"अंतर {max(v)} - {min(v)} = {d} चित्र का है, और {d} × {k} = {d*k}। उत्तर: {w[2]} की पंक्ति, {d*k} ज़्यादा")])


@topic("mat.03.04.07")
def draw_pictures(r):
    k, n = r.choice([2, 5, 10]), r.randint(3, 9)
    return both(f"You want to show {k*n} trees in a pictograph. One picture stands for {k} trees. How many pictures will you draw?", f"{k*n} ÷ {k} = {n}. Answer: {n} pictures",
                f"चित्र-आलेख में {k*n} पेड़ दिखाने हैं। एक चित्र {k} पेड़ों को दिखाता है। कितने चित्र बनाओगे?", f"{k*n} ÷ {k} = {n}। उत्तर: {n} चित्र")


# ---------------------------------------------------------------- Class 4
@topic("mat.04.02.03")
def all_factors(r):
    n = r.choice([6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24])
    fs = factors(n)
    pr = js(f"{a} × {n//a}" for a in fs if a * a <= n)
    return both(f"Write all the factors of {n}.", f"Find the pairs that multiply to {n}: {pr}. Answer: {js(fs)}",
                f"{n} के सभी गुणनखंड लिखो।", f"वे जोड़े ढूँढो जिनका गुणनफल {n} है: {pr}। उत्तर: {js(fs)}")


@topic("mat.04.02.03")
def multiples(r):
    n = r.randint(3, 12)
    x = js(n * i for i in range(1, 6))
    return both(f"Write the first five multiples of {n}.", f"Multiply {n} by 1, 2, 3, 4 and 5. Answer: {x}",
                f"{n} के पहले पाँच गुणज लिखो।", f"{n} को 1, 2, 3, 4 और 5 से गुणा करो। उत्तर: {x}")


@topic("mat.04.02.03")
def is_factor(r):
    a, n = r.randint(3, 9), r.randint(20, 60)
    q, m = divmod(n, a)
    return both(f"Is {a} a factor of {n}?", f"{n} ÷ {a} gives {q} and remainder {m}. Answer: {'no, because something is left over' if m else 'yes, because nothing is left over'}",
                f"क्या {a}, {n} का गुणनखंड है?", f"{n} ÷ {a} करने पर भागफल {q} और शेष {m} है। उत्तर: {'नहीं, क्योंकि कुछ शेष बचता है' if m else 'हाँ, क्योंकि कुछ शेष नहीं बचता'}")


def angle(d):
    if d < 90:
        return "an acute", "न्यून कोण", "less than 90°", "90° से कम"
    if d == 90:
        return "a right", "समकोण", "exactly 90°", "ठीक 90°"
    if d < 180:
        return "an obtuse", "अधिक कोण", "between 90° and 180°", "90° और 180° के बीच"
    return "a straight", "ऋजु कोण", "exactly 180°", "ठीक 180°"


@topic("mat.04.04.01")
def angle_kind(r):
    d = r.choice([r.randint(4, 17) * 5, r.randint(4, 17) * 5, 90, r.randint(19, 35) * 5, r.randint(19, 35) * 5, 180])
    e, h, we, wh = angle(d)
    return both(f"What kind of angle is {d}°?", f"{d}° is {we}. Answer: {e} angle", f"{d}° का कोण कैसा कोण है?", f"यह {wh} है। उत्तर: {h}")


facts("mat.04.04.01", [
    ("What is the difference between a line and a line segment?", "A line goes on for ever in both directions. A line segment has two end points, so we can measure its length.",
     "रेखा और रेखाखंड में क्या अंतर है?", "रेखा दोनों ओर बिना रुके बढ़ती जाती है। रेखाखंड के दो सिरे होते हैं, इसलिए उसकी लंबाई नाप सकते हैं।"),
    ("What are parallel lines? Give one example.", "Parallel lines stay the same distance apart and never meet, like the two rails of a straight railway track.",
     "समांतर रेखाएँ क्या होती हैं? एक उदाहरण दो।", "समांतर रेखाएँ हमेशा बराबर दूरी पर रहती हैं और कभी नहीं मिलतीं, जैसे सीधी रेल लाइन की दो पटरियाँ।"),
    ("What angle do the hands of a clock make at 3 o'clock?", "One hand points to 12 and the other to 3. That is a quarter turn. Answer: a right angle, 90°",
     "3 बजे घड़ी की सुइयाँ कौन-सा कोण बनाती हैं?", "एक सुई 12 पर और दूसरी 3 पर होती है। यह चौथाई चक्कर है। उत्तर: समकोण, 90°"),
    ("Where can you see right angles in your classroom?", "The corners of the door, the blackboard and a book are right angles.",
     "अपनी कक्षा में समकोण कहाँ-कहाँ दिखते हैं?", "दरवाज़े, ब्लैकबोर्ड और किताब के कोने समकोण होते हैं।")])

facts("mat.04.04.04", [
    ("How many lines of symmetry does a square have?", "It folds exactly top to bottom, side to side, and along its 2 diagonals. Answer: 4",
     "वर्ग में कितनी सममिति रेखाएँ होती हैं?", "उसे ऊपर-नीचे, दाएँ-बाएँ और 2 विकर्णों पर ठीक-ठीक मोड़ सकते हैं। उत्तर: 4"),
    ("How many lines of symmetry does a rectangle have, if it is not a square?", "It folds exactly top to bottom and side to side, but not along a diagonal. Answer: 2",
     "जो आयत वर्ग नहीं है, उसमें कितनी सममिति रेखाएँ होती हैं?", "वह ऊपर-नीचे और दाएँ-बाएँ ठीक मुड़ता है, पर विकर्ण पर नहीं। उत्तर: 2"),
    ("Does the letter A have a line of symmetry?", "Yes. If you fold A down the middle, the left half covers the right half.",
     "क्या अंग्रेज़ी के अक्षर A में सममिति रेखा होती है?", "हाँ। A को बीच से मोड़ने पर बायाँ आधा दाएँ आधे को ढक लेता है।"),
    ("Is the letter F symmetrical?", "No. No fold makes one half of F cover the other half.",
     "क्या अंग्रेज़ी का अक्षर F सममित है?", "नहीं। किसी भी तरह मोड़ने पर F का एक आधा दूसरे आधे को नहीं ढकता।"),
    ("What does it mean that a shape is symmetrical?", "You can fold it along a line so that the two halves match exactly. That line is called the line of symmetry.",
     "किसी आकृति के सममित होने का क्या मतलब है?", "उसे एक रेखा पर ऐसे मोड़ सकते हैं कि दोनों आधे ठीक-ठीक मिल जाएँ। उस रेखा को सममिति रेखा कहते हैं।"),
    ("How can you check whether a paper leaf is symmetrical?", "Fold it along the middle line. If both halves match exactly, it is symmetrical.",
     "काग़ज़ की पत्ती सममित है या नहीं, कैसे जाँचोगे?", "उसे बीच की रेखा पर मोड़ो। दोनों आधे ठीक-ठीक मिल जाएँ तो वह सममित है।")])


@topic("mat.04.04.04")
def sticks(r):
    a, d = r.randint(3, 6), r.randint(2, 5)
    x = [a + d * i for i in range(5)]
    return both(f"Four matchstick figures use {x[0]}, {x[1]}, {x[2]} and {x[3]} sticks. If the pattern goes on, how many sticks will the 5th figure use?",
                f"Each figure uses {d} more sticks. {x[3]} + {d} = {x[4]}. Answer: {x[4]}",
                f"तीलियों की चार आकृतियों में क्रम से {x[0]}, {x[1]}, {x[2]} और {x[3]} तीलियाँ लगीं। पैटर्न ऐसे ही बढ़े तो 5वीं आकृति में कितनी तीलियाँ लगेंगी?",
                f"हर आकृति में {d} तीलियाँ बढ़ती हैं। {x[3]} + {d} = {x[4]}। उत्तर: {x[4]}")


@topic("mat.04.05.01")
def units(r):
    b, s, bh, sh, k = r.choice([("kg", "g", "किलोग्राम", "ग्राम", 1000), ("km", "m", "किलोमीटर", "मीटर", 1000),
                                ("L", "mL", "लीटर", "मिलीलीटर", 1000), ("m", "cm", "मीटर", "सेंटीमीटर", 100)])
    n, e = r.randint(2, 9), r.randint(1, 9) * k // 10
    t = n * k + e
    return r.choice([
        both(f"Change {n} {b} {e} {s} into {s}.", f"1 {b} = {k} {s}, so {n} {b} = {n*k} {s}. {n*k} + {e} = {t}. Answer: {t} {s}",
             f"{n} {bh} {e} {sh} को {sh} में बदलो।", f"1 {bh} = {k} {sh}, इसलिए {n} {bh} = {n*k} {sh}। {n*k} + {e} = {t}। उत्तर: {t} {sh}"),
        both(f"Write {t} {s} in {b} and {s}.", f"{k} {s} = 1 {b}. {t} = {n*k} + {e}. Answer: {n} {b} {e} {s}",
             f"{t} {sh} को {bh} और {sh} में लिखो।", f"{k} {sh} = 1 {bh}। {t} = {n*k} + {e}। उत्तर: {n} {bh} {e} {sh}")])


@topic("mat.04.05.02")
def hours24(r):
    h, m = r.randint(13, 23), r.choice(["00", "10", "15", "30", "45"])
    p, part = h - 12, "दोपहर" if h < 16 else "शाम" if h < 20 else "रात"
    return r.choice([
        both(f"What is {h}:{m} on a 12-hour clock?", f"{h} is more than 12, so it is p.m. {h} - 12 = {p}. Answer: {p}:{m} p.m.",
             f"24 घंटे वाली घड़ी में {h}:{m} है। 12 घंटे वाली घड़ी में कितना समय होगा?", f"{h}, 12 से ज़्यादा है, इसलिए यह p.m. का समय है। {h} - 12 = {p}। उत्तर: {part} के {p}:{m}"),
        both(f"Write {p}:{m} p.m. in 24-hour time.", f"For p.m. times from 1 o'clock on, add 12 to the hour: {p} + 12 = {h}. Answer: {h}:{m}",
             f"{part} के {p}:{m} को 24 घंटे वाले समय में लिखो।", f"दोपहर 1 बजे से आगे के घंटों में 12 जोड़ो: {p} + 12 = {h}। उत्तर: {h}:{m}")])


@topic("mat.04.05.02")
def fair(r):
    m, mh, d = r.choice([x for x in MONTHS if x[2] > 28])
    a, n = r.randint(5, d - 8), r.randint(3, 7)
    z = a + n - 1
    return both(f"A fair starts on {a} {m} and lasts {n} days. What is its last date?", f"The first day counts too, so add {n} - 1 = {n-1}. {a} + {n-1} = {z}. Answer: {z} {m}",
                f"एक मेला {a} {mh} को शुरू होता है और {n} दिन चलता है। उसकी आख़िरी तारीख़ क्या होगी?", f"पहला दिन भी गिना जाता है, इसलिए {n} - 1 = {n-1} जोड़ो। {a} + {n-1} = {z}। उत्तर: {z} {mh}")


@topic("mat.04.05.03")
@topic("mat.05.04.02")
def bars(r):
    k, dd, v = r.choice([5, 10, 20]), r.sample(DAYS[1:], 3), r.sample(range(1, 10), 3)
    i, j, s = v.index(max(v)), v.index(min(v)), sum(v)
    g = v[i] - v[j]
    e = f"In a bar graph of books read, 1 unit stands for {k} books. The bars are: {js(f'{a} {x} units' if x > 1 else f'{a} 1 unit' for (a, _), x in zip(dd, v))}."
    h = f"पढ़ी गई किताबों के दंड-आलेख में 1 इकाई = {k} किताबें। दंडों की ऊँचाई है: {js(f'{b} {x} इकाई' for (_, b), x in zip(dd, v))}।"
    return r.choice([
        both(f"{e} How many books were read on {dd[0][0]}?", f"{v[0]} × {k} = {v[0]*k}. Answer: {v[0]*k} books",
             f"{h} {dd[0][1]} को कितनी किताबें पढ़ी गईं?", f"{v[0]} × {k} = {v[0]*k}। उत्तर: {v[0]*k} किताबें"),
        both(f"{e} On which day were the most books read, and how many?", f"The tallest bar is {dd[i][0]}. {v[i]} × {k} = {v[i]*k}. Answer: {dd[i][0]}, {v[i]*k} books",
             f"{h} सबसे ज़्यादा किताबें किस दिन पढ़ी गईं, और कितनी?", f"सबसे ऊँचा दंड {dd[i][1]} का है। {v[i]} × {k} = {v[i]*k}। उत्तर: {dd[i][1]}, {v[i]*k} किताबें"),
        both(f"{e} How many more books are shown by the tallest bar than by the shortest bar?", f"{v[i]} - {v[j]} = {g}, and {g} × {k} = {g*k}. Answer: {g*k} more",
             f"{h} सबसे ऊँचा दंड सबसे छोटे दंड से कितनी ज़्यादा किताबें दिखाता है?", f"{v[i]} - {v[j]} = {g}, और {g} × {k} = {g*k}। उत्तर: {g*k} ज़्यादा"),
        both(f"{e} How many books were read in all three days?", f"{plus(v)} = {s} units, and {s} × {k} = {s*k}. Answer: {s*k} books",
             f"{h} तीनों दिन मिलाकर कितनी किताबें पढ़ी गईं?", f"{plus(v)} = {s} इकाई, और {s} × {k} = {s*k}। उत्तर: {s*k} किताबें")])


# ---------------------------------------------------------------- Class 5
@topic("mat.05.01.01")
def commas(r):
    n = r.choice([r.randint(100000, 9999999), r.randint(10000000, 99999999)])
    cr, x = divmod(n, 10**7)
    la, x = divmod(x, 10**5)
    th, u = divmod(x, 1000)
    say = [js(f"{v} {w}".strip() for v, w in zip((cr, la, th, u), ws) if v) for ws in (("crore", "lakh", "thousand", ""), ("करोड़", "लाख", "हज़ार", ""))]
    return both(f"Put commas in {n} the Indian way and read it in lakhs and crores.", f"From the right, mark 3 digits, then 2 and 2. Answer: {lakh(n)}, read as {say[0]}",
                f"{n} में भारतीय पद्धति से अल्पविराम लगाओ और लाख-करोड़ में पढ़ो।", f"दाईं ओर से पहले 3 अंक, फिर 2-2 अंक अलग करो। उत्तर: {lakh(n)}, यानी {say[1]}")


facts("mat.05.01.01", [
    ("How many thousands make one lakh?", "1 lakh = 1,00,000 and 1,00,000 ÷ 1,000 = 100. Answer: 100 thousands",
     "कितने हज़ार मिलकर एक लाख बनते हैं?", "1 लाख = 1,00,000 और 1,00,000 ÷ 1,000 = 100। उत्तर: 100 हज़ार"),
    ("How many lakhs make one crore?", "1 crore = 1,00,00,000 and 1,00,00,000 ÷ 1,00,000 = 100. Answer: 100 lakhs",
     "कितने लाख मिलकर एक करोड़ बनते हैं?", "1 करोड़ = 1,00,00,000 और 1,00,00,000 ÷ 1,00,000 = 100। उत्तर: 100 लाख"),
    ("What is the greatest 5-digit number, and what comes just after it?", "The greatest 5-digit number is 99,999. 99,999 + 1 = 1,00,000, which is one lakh.",
     "5 अंकों की सबसे बड़ी संख्या क्या है, और उसके ठीक बाद क्या आता है?", "5 अंकों की सबसे बड़ी संख्या 99,999 है। 99,999 + 1 = 1,00,000, यानी एक लाख।")])


@topic("mat.05.01.02")
def divisible(r):
    k = r.choice([2, 3, 5, 9, 10])
    n = k * r.randint(12, 90) + (0 if r.random() < .5 else r.randint(1, k - 1))
    y, o, s = n % k == 0, n % 10, sum(map(int, str(n)))
    if k in (3, 9):
        e = f"Add the digits: {plus(str(n))} = {s}. {s} {'is' if y else 'is not'} divisible by {k}."
        h = f"अंकों को जोड़ो: {plus(str(n))} = {s}। {s}, {k} से विभाज्य {'है' if y else 'नहीं है'}।"
    else:
        w, wh = {2: ("0, 2, 4, 6 or 8", "0, 2, 4, 6 या 8"), 5: ("0 or 5", "0 या 5"), 10: ("0", "0")}[k]
        e, h = f"The last digit must be {w}. Here it is {o}.", f"आख़िरी अंक {wh} होना चाहिए। यहाँ वह {o} है।"
    return both(f"Without dividing, tell whether {n} is divisible by {k}.", f"{e} Answer: {'yes' if y else 'no'}",
                f"भाग दिए बिना बताओ कि {n}, {k} से विभाज्य है या नहीं।", f"{h} उत्तर: {'हाँ' if y else 'नहीं'}")


@topic("mat.05.01.02")
def prime(r):
    n = r.randint(5, 50)
    fs = factors(n)
    p = len(fs) == 2
    return both(f"Is {n} a prime number?", f"The factors of {n} are {js(fs)}. {'There are only two, 1 and the number itself. Answer: yes' if p else 'There are more than two. Answer: no'}",
                f"क्या {n} अभाज्य संख्या है?", f"{n} के गुणनखंड हैं: {js(fs)}। {'ये केवल दो हैं: 1 और वह संख्या स्वयं। उत्तर: हाँ' if p else 'ये दो से ज़्यादा हैं। उत्तर: नहीं'}")


@topic("mat.05.01.03")
def common_factors(r):
    g, (x, y) = r.randint(2, 8), r.choice([(2, 3), (1, 2), (3, 4), (2, 5), (3, 5)])
    a, b = g * x, g * y
    c = factors(math.gcd(a, b))
    return both(f"What are the common factors of {a} and {b}? Which is the greatest?",
                f"Factors of {a}: {js(factors(a))}. Factors of {b}: {js(factors(b))}. Common factors: {js(c)}. Answer: the greatest is {c[-1]}",
                f"{a} और {b} के सार्व गुणनखंड कौन-से हैं? सबसे बड़ा कौन-सा है?",
                f"{a} के गुणनखंड: {js(factors(a))}। {b} के गुणनखंड: {js(factors(b))}। सार्व गुणनखंड: {js(c)}। उत्तर: सबसे बड़ा {c[-1]} है")


@topic("mat.05.01.03")
def bells(r):
    a, b = r.choice([(2, 3), (3, 4), (4, 6), (6, 8), (5, 10), (4, 5), (6, 9), (3, 5), (8, 12), (10, 15)])
    z = a * b // math.gcd(a, b)
    return both(f"One bell rings every {a} minutes and another every {b} minutes. They ring together now. After how many minutes will they ring together again?",
                f"Multiples of {a}: {js(range(a, z+1, a))}. Multiples of {b}: {js(range(b, z+1, b))}. The first common multiple is {z}. Answer: {z} minutes",
                f"एक घंटी हर {a} मिनट पर और दूसरी हर {b} मिनट पर बजती है। अभी दोनों साथ बजीं। कितने मिनट बाद वे फिर साथ बजेंगी?",
                f"{a} के गुणज: {js(range(a, z+1, a))}। {b} के गुणज: {js(range(b, z+1, b))}। पहला सार्व गुणज {z} है। उत्तर: {z} मिनट")


@topic("mat.05.03.01")
def other_part(r):
    w, n, nh = r.choice([(90, "right angle", "समकोण"), (180, "straight angle", "ऋजु कोण")])
    a = r.randint(2, w // 5 - 2) * 5
    return both(f"A {n} is cut into two parts. One part is {a}°. How big is the other part?", f"A {n} is {w}°. {w} - {a} = {w-a}. Answer: {w-a}°",
                f"एक {nh} को दो भागों में बाँटा गया। एक भाग {a}° का है। दूसरा भाग कितने अंश का है?", f"{nh} {w}° का होता है। {w} - {a} = {w-a}। उत्तर: {w-a}°")


@topic("mat.05.03.01")
def hands(r):
    h = r.choice([1, 2, 4, 5])
    e, eh, _, _ = angle(h * 30)
    return both(f"What angle do the hands of a clock make at {h} o'clock, and what kind of angle is it?",
                f"From one number to the next is 360° ÷ 12 = 30°. {h} × 30° = {h*30}°. Answer: {h*30}°, {e} angle",
                f"{h} बजे घड़ी की सुइयों के बीच कितने अंश का कोण बनता है, और वह कैसा कोण है?",
                f"एक अंक से अगले अंक तक 360° ÷ 12 = 30° होता है। {h} × 30° = {h*30}°। उत्तर: {h*30}°, {eh}")


facts("mat.05.03.01", [
    ("How do you measure an angle with a protractor?",
     "Put the centre of the protractor on the corner of the angle. Put the 0° line along one arm. Read where the other arm crosses, on the scale that starts from 0.",
     "चाँदे से कोण कैसे नापते हैं?",
     "चाँदे का केंद्र कोण के शीर्ष पर रखो। 0° की रेखा को एक भुजा पर रखो। दूसरी भुजा जहाँ पड़े, उसे उस पैमाने पर पढ़ो जो 0 से शुरू होता है।")])


@topic("mat.05.03.03")
def cubes(r):
    a, b, h = r.randint(2, 8), r.randint(2, 6), r.randint(2, 5)
    v = a * b * h
    return both(f"A box is filled with 1 cm cubes. One layer has {a} rows of {b} cubes, and there are {h} layers. What is the volume of the box?",
                f"One layer: {a} × {b} = {a*b} cubes. {h} layers: {a*b} × {h} = {v} cubes. Answer: {v} cubic cm",
                f"एक डिब्बा 1 सेमी भुजा वाले घनों से भरा है। एक परत में {a} कतारें हैं, हर कतार में {b} घन हैं, और कुल {h} परतें हैं। डिब्बे का आयतन कितना है?",
                f"एक परत: {a} × {b} = {a*b} घन। {h} परतें: {a*b} × {h} = {v} घन। उत्तर: {v} घन सेमी")


facts("mat.05.03.04", [
    ("How many squares are there in the net of a cube?", "A cube has 6 equal faces, so its net has 6 equal squares.",
     "घन के जाल (नेट) में कितने वर्ग होते हैं?", "घन के 6 बराबर फलक होते हैं, इसलिए उसके जाल में 6 बराबर वर्ग होते हैं।"),
    ("A net has two circles and one rectangle. Which solid does it make?", "The rectangle rolls into the curved side and the circles close the two ends. Answer: a cylinder",
     "एक जाल (नेट) में दो वृत्त और एक आयत है। उससे कौन-सा ठोस बनेगा?", "आयत मुड़कर घुमावदार सतह बनाता है और दोनों वृत्त सिरों को बंद करते हैं। उत्तर: बेलन"),
    ("A net has 6 rectangles in three matching pairs. Which solid does it make?", "In a cuboid the opposite faces match, which gives 3 pairs. Answer: a cuboid",
     "एक जाल (नेट) में 6 आयत हैं, जिनके तीन बराबर जोड़े हैं। उससे कौन-सा ठोस बनेगा?", "घनाभ के आमने-सामने के फलक बराबर होते हैं, यानी 3 जोड़े। उत्तर: घनाभ"),
    ("What is the net of a solid shape?", "A net is a flat shape that folds up to make the solid. If you open out a cardboard box, you get its net.",
     "किसी ठोस आकृति का जाल (नेट) क्या होता है?", "जाल वह समतल आकृति है जिसे मोड़ने पर ठोस बन जाता है। गत्ते का डिब्बा खोलकर फैलाओ तो उसका जाल मिलता है।"),
    ("Can 5 equal squares joined together fold into a closed cube?", "No. A closed cube needs 6 faces. With 5 squares one side stays open.",
     "क्या जुड़े हुए 5 बराबर वर्गों को मोड़कर बंद घन बन सकता है?", "नहीं। बंद घन के लिए 6 फलक चाहिए। 5 वर्गों से एक तरफ़ खुली रह जाती है।")])


@topic("mat.05.03.04")
def dice(r):
    n = r.randint(1, 6)
    return both(f"On a dice, opposite faces add up to 7. If the top shows {n}, what is on the bottom?", f"7 - {n} = {7-n}. Answer: {7-n}",
                f"पासे के आमने-सामने के फलकों का जोड़ 7 होता है। ऊपर {n} है तो नीचे क्या होगा?", f"7 - {n} = {7-n}। उत्तर: {7-n}")


@topic("mat.05.03.05")
def times(r):
    a, k = r.choice([(1, 2), (3, 2), (5, 2), (2, 3), (1, 3), (1, 4), (2, 10), (7, 2)])
    x = [a * k**i for i in range(5)]
    return both(f"Find the rule and the next number: {js(x[:4])}, ...", f"Each number is {k} times the one before. {x[3]} × {k} = {x[4]}. Answer: {x[4]}",
                f"नियम बताओ और अगली संख्या लिखो: {js(x[:4])}, ...", f"हर संख्या पिछली को {k} से गुणा करने पर मिलती है। {x[3]} × {k} = {x[4]}। उत्तर: {x[4]}")


facts("mat.05.03.05", [
    ("What are the next two numbers: 1, 4, 9, 16, ...?", "These are 1 × 1, 2 × 2, 3 × 3 and 4 × 4. Next are 5 × 5 = 25 and 6 × 6 = 36. Answer: 25, 36",
     "अगली दो संख्याएँ क्या हैं: 1, 4, 9, 16, ...?", "ये 1 × 1, 2 × 2, 3 × 3 और 4 × 4 हैं। आगे 5 × 5 = 25 और 6 × 6 = 36। उत्तर: 25, 36"),
    ("What are the next two numbers: 1, 3, 6, 10, ...?", "We add 2, then 3, then 4. Next add 5 and 6: 10 + 5 = 15 and 15 + 6 = 21. Answer: 15, 21",
     "अगली दो संख्याएँ क्या हैं: 1, 3, 6, 10, ...?", "पहले 2, फिर 3, फिर 4 जोड़ा गया। अब 5 और 6 जोड़ो: 10 + 5 = 15 और 15 + 6 = 21। उत्तर: 15, 21"),
    ("How many lines of symmetry does a triangle with three equal sides have?", "There is one from each corner to the middle of the opposite side. Answer: 3",
     "तीन बराबर भुजाओं वाले त्रिभुज में कितनी सममिति रेखाएँ होती हैं?", "हर कोने से सामने की भुजा के बीच तक एक रेखा होती है। उत्तर: 3"),
    ("How many lines of symmetry does a circle have?", "Every line through the centre cuts it into two matching halves, so there are too many to count.",
     "वृत्त में कितनी सममिति रेखाएँ होती हैं?", "केंद्र से जाने वाली हर रेखा उसे दो एक जैसे भागों में बाँटती है, इसलिए वे अनगिनत हैं।"),
    ("Does a square look the same after a quarter turn?", "Yes. All its sides and corners are equal, so it looks the same after every quarter turn.",
     "क्या चौथाई चक्कर घुमाने के बाद वर्ग वैसा ही दिखता है?", "हाँ। उसकी सभी भुजाएँ और कोने बराबर हैं, इसलिए हर चौथाई चक्कर के बाद वह वैसा ही दिखता है।")])


@topic("mat.05.04.02")
def marks(r):
    (p, ph), (q, qh) = r.sample(NAMES, 2)
    a, b, c, d = (x * 5 for x in r.sample(range(4, 20), 4))
    s, t = a + b, c + d
    e = f"Marks table. {p}: maths {a}, Hindi {b}. {q}: maths {c}, Hindi {d}."
    h = f"अंकों की तालिका। {ph}: गणित {a}, हिंदी {b}। {qh}: गणित {c}, हिंदी {d}।"
    if s == t or r.random() < .4:
        return both(f"{e} What is {p}'s total?", f"{a} + {b} = {s}. Answer: {s}", f"{h} {ph} के कुल अंक कितने हैं?", f"{a} + {b} = {s}। उत्तर: {s}")
    w, g = (p, ph) if s > t else (q, qh), abs(s - t)
    return both(f"{e} Who has the higher total, and by how much?", f"{p}: {a} + {b} = {s}. {q}: {c} + {d} = {t}. {max(s, t)} - {min(s, t)} = {g}. Answer: {w[0]}, by {g} marks",
                f"{h} किसके कुल अंक ज़्यादा हैं, और कितने?", f"{ph}: {a} + {b} = {s}। {qh}: {c} + {d} = {t}। {max(s, t)} - {min(s, t)} = {g}। उत्तर: {w[1]}, {g} अंक ज़्यादा")


# ---------------------------------------------------------------- build
def build() -> list[dict]:
    rows, seen = [], set()
    for tid in sorted(T):
        c = int(tid.split(".")[1])
        fixed = [x for src in T[tid] if isinstance(src, list) for x in src]
        made = [f for f in T[tid] if callable(f)]
        for lang in ("en", "hi"):
            r = random.Random(f"{SEED}:{tid}:{lang}")        # its own numbers per language, not translated pairs
            got = []

            def add(q, a):
                if cq.norm(q) not in seen:
                    seen.add(cq.norm(q))
                    got.append((q, a))
            for x in fixed:
                add(*x[lang])
            for i in range(400 if made else 0):
                if len(got) >= max(PER_LANG, len(fixed) + 2):
                    break
                add(*made[i % len(made)](r)[lang])
            rows += [{"question": q, "answer": a, "lang": lang, "class": c, "class_id": f"cbse-{c}", "class_ids": [f"cbse-{c}", f"bseb-{c}"],
                      "topic_id": tid, "subject": "maths", "kind": "short", "src": "anulm_written", "generator": "template", "verified": None,
                      "id": PREFIX + hashlib.sha256((tid + lang + q).encode()).hexdigest()[:12]} for q, a in got]
    return rows


def eval_filter(rows: list[dict]) -> list[dict]:
    """the same test as finish() in gen_class10_12_qa_v1.py: exact, near (>= 0.85) or a shared 8-word run"""
    ev, files = cq.eval_strings()
    evn = [cq.norm(e) for e in ev]
    evset, idx, hit, keep, why = set(evn), collections.defaultdict(set), set(), [], collections.Counter()
    for i, e in enumerate(evn):
        w = e.split()
        for k in range(len(w) - 3):
            idx[tuple(w[k:k + 4])].add(i)
    runs = cq.row_runs(rows, cq.EVAL_RUN)
    firsts = {g[0] for g in runs}
    for e in evn:
        for g in cq.found_runs(e.split(), cq.EVAL_RUN, runs, firsts):
            hit.update(x for x, _ in runs[g])
    for r in rows:
        nq = cq.norm(r["question"])
        w = nq.split()
        cand = collections.Counter(j for g in {tuple(w[k:k + 4]) for k in range(len(w) - 3)} for j in idx.get(g, ()))
        near = any(c >= 2 and difflib.SequenceMatcher(None, nq, evn[j]).ratio() >= .85 for j, c in cand.items())
        reason = "exact" if nq in evset else "8-word run" if r["id"] in hit else "near duplicate" if near else None
        if reason:
            why[reason] += 1
            print(f"  eval overlap ({reason}): {r['topic_id']} {r['lang']}")
        else:
            keep.append(r)
    print(f"eval check: {len(ev):,} strings from {len(files)} files; dropped {dict(why) or 0}")
    return keep


def main():
    rows = eval_filter(build())
    bad = check_rows(rows)
    assert not bad, bad[:5]
    OUT.mkdir(parents=True, exist_ok=True)
    val = [r for r in rows if int(r["id"][len(PREFIX):], 16) % 25 == 0]
    held = {r["id"] for r in val}
    for name, part in (("train", [r for r in rows if r["id"] not in held]), ("validation", val)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
    c = collections.Counter((r["topic_id"], r["lang"]) for r in rows)
    print(f"rows {len(rows)} (train {len(rows) - len(val)}, validation {len(val)}); topics {len({r['topic_id'] for r in rows})}")
    print("by class:", dict(collections.Counter(r["class"] for r in rows)), "| fewest:", sorted((n, *k) for k, n in c.items())[:6])


if __name__ == "__main__":
    main()
