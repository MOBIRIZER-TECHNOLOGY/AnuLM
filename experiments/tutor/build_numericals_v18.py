"""Class 9-10 maths and science numericals with calculator steps, in English, Hindi and Hinglish.

    python -X utf8 experiments/tutor/build_numericals_v18.py [--per 120]
        -> data/edtech/numericals_v18/{train,validation}.jsonl

The study tutor so far was trained on Class 6 only (tutor_v14). This set adds the Class 9-10 board numericals
a child in Bihar meets: arithmetic progressions, pair of linear equations (cross multiplication), polynomials,
coordinate geometry, statistics, probability, mensuration (pi = 22/7), interest; motion, force, work, energy,
pressure, density (Class 9 physics), electricity and lenses (Class 10), molar mass and moles (Class 9 chemistry).

How a row is made (no model writes anything):
  * the numbers are drawn so the answer is exact (r a multiple of 7 with pi = 22/7, and so on);
  * the answer names the formula, then the working as calculator steps `<<expr=result>>`
    (anulm/inference/calc_steps.py, the same steps the phone's CalcSteps.kt runs), then the answer with its unit;
  * every step's result is the calculator's (check_steps) and the final value is recomputed here from the
    drawn numbers by a second, independent formula (`key`), and must match;
  * no unary minus inside a step (the phone parser is kept to binary operators);
  * wordings are written here for this file, several per kind and language; no textbook text.
Rows: {question, answer, lang (prompt language: hi for Devanagari, else en), language (en, hi, hl), kind,
subject, class, key, src: anulm_written, id}. validation = 1 bucket in 25 by id hash (selection only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from anulm.inference.calc_steps import check_steps, evaluate   # noqa: E402

OUT = ROOT / "data" / "edtech" / "numericals_v18"
SEED = 1818

NAMES_EN = ["Ravi", "Sita", "Aman", "Pooja", "Rahul", "Neha", "Arjun", "Kavya", "Imran", "Salma", "Vikas", "Anjali"]
NAMES_HI = ["रवि", "सीता", "अमन", "पूजा", "राहुल", "नेहा", "अर्जुन", "काव्या", "इमरान", "सलमा", "विकास", "अंजलि"]


def num(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:.4f}".rstrip("0").rstrip(".")


def step(expr: str) -> tuple[str, str]:
    """`<<expr=result>>` with the calculator's own result."""
    r = evaluate(expr)
    return f"<<{expr}={r}>>", r


def nice(v, places: int = 2) -> bool:
    return abs(round(float(v), places) - float(v)) < 1e-9


def pick(r, xs):
    return xs[r.randrange(len(xs))]


# --------------------------------------------------------------------------------------------- maths
def ap_nth(r, L):
    a, d, n = r.randint(1, 40), r.randint(2, 12), r.randint(8, 40)
    key = a + (n - 1) * d
    s, v = step(f"{a} + ({n} - 1) * {d}")
    q = {"en": [f"The first term of an AP is {a} and the common difference is {d}. Find its {n}th term.",
                f"An arithmetic progression starts {a}, {a + d}, {a + 2 * d}, ... What is its {n}th term?"],
         "hi": [f"किसी समांतर श्रेढ़ी का पहला पद {a} और सार्व अंतर {d} है। इसका {n}वाँ पद ज्ञात कीजिए।",
                f"समांतर श्रेढ़ी {a}, {a + d}, {a + 2 * d}, ... का {n}वाँ पद क्या होगा?"],
         "hl": [f"Ek AP ka pehla pad {a} hai aur common difference {d} hai. Iska {n}va pad nikalo.",
                f"AP {a}, {a + d}, {a + 2 * d}, ... ka {n}va pad kya hoga?"]}[L]
    a_ = {"en": f"nth term = a + (n - 1)d. {s} The {n}th term is {v}.",
          "hi": f"nवाँ पद = a + (n - 1)d. {s} {n}वाँ पद {v} है।",
          "hl": f"nva pad = a + (n - 1)d. {s} {n}va pad {v} hai."}[L]
    return pick(r, q), a_, key, "maths", 10


def ap_sum(r, L):
    a, d, n = r.randint(1, 30), r.randint(1, 10), r.randint(6, 30)
    key = F(n, 2) * (2 * a + (n - 1) * d)
    s, v = step(f"{n} * (2 * {a} + ({n} - 1) * {d}) / 2")
    q = {"en": [f"Find the sum of the first {n} terms of the AP {a}, {a + d}, {a + 2 * d}, ...",
                f"An AP has first term {a} and common difference {d}. What is the sum of its first {n} terms?"],
         "hi": [f"समांतर श्रेढ़ी {a}, {a + d}, {a + 2 * d}, ... के पहले {n} पदों का योगफल ज्ञात कीजिए।",
                f"एक समांतर श्रेढ़ी का पहला पद {a} और सार्व अंतर {d} है। इसके पहले {n} पदों का योग कितना है?"],
         "hl": [f"AP {a}, {a + d}, {a + 2 * d}, ... ke pehle {n} padon ka yog nikalo.",
                f"Ek AP ka pehla pad {a} aur common difference {d} hai. Pehle {n} padon ka sum kitna hoga?"]}[L]
    a_ = {"en": f"Sum of n terms = n/2 × (2a + (n - 1)d). {s} The sum is {v}.",
          "hi": f"n पदों का योग = n/2 × (2a + (n - 1)d). {s} योगफल {v} है।",
          "hl": f"n padon ka yog = n/2 × (2a + (n - 1)d). {s} Yog {v} hai."}[L]
    return pick(r, q), a_, key, "maths", 10


def ap_which(r, L):
    a, d, n = r.randint(2, 30), r.randint(2, 9), r.randint(10, 60)
    t = a + (n - 1) * d
    s, v = step(f"({t} - {a}) / {d} + 1")
    q = {"en": [f"Which term of the AP {a}, {a + d}, {a + 2 * d}, ... is {t}?"],
         "hi": [f"समांतर श्रेढ़ी {a}, {a + d}, {a + 2 * d}, ... का कौन-सा पद {t} है?"],
         "hl": [f"AP {a}, {a + d}, {a + 2 * d}, ... ka kaun sa pad {t} hai?"]}[L]
    a_ = {"en": f"a + (n - 1)d = {t}, so n = (term - a)/d + 1. {s} {t} is the {v}th term.",
          "hi": f"a + (n - 1)d = {t}, इसलिए n = (पद - a)/d + 1. {s} {t} इसका {v}वाँ पद है।",
          "hl": f"a + (n - 1)d = {t}, isliye n = (pad - a)/d + 1. {s} {t} iska {v}va pad hai."}[L]
    return pick(r, q), a_, n, "maths", 10


def poly(a, b, c):
    t = [f"{'' if a == 1 else a}x²"]
    t.append(f"{'+' if b > 0 else '-'} {'' if abs(b) == 1 else abs(b)}x") if b else None
    t.append(f"{'+' if c > 0 else '-'} {abs(c)}") if c else None
    return " ".join(t)


def poly_value(r, L):
    a, b, c, k = r.randint(1, 6), r.choice([-9, -7, -5, -4, -3, -2, 2, 3, 4, 5, 7]), r.randint(-12, 15), r.randint(1, 9)
    if c == 0:
        c = 4
    key = a * k * k + b * k + c
    e = f"{a} * {k} * {k} {'+' if b > 0 else '-'} {abs(b)} * {k} {'+' if c > 0 else '-'} {abs(c)}"
    s, v = step(e)
    p = poly(a, b, c)
    q = {"en": [f"If p(x) = {p}, find p({k}).", f"Find the value of the polynomial {p} at x = {k}."],
         "hi": [f"यदि p(x) = {p} है, तो p({k}) ज्ञात कीजिए।", f"x = {k} पर बहुपद {p} का मान ज्ञात कीजिए।"],
         "hl": [f"Agar p(x) = {p} hai, to p({k}) nikalo.", f"x = {k} par polynomial {p} ki value kya hai?"]}[L]
    a_ = {"en": f"Put x = {k}. {s} p({k}) = {v}.", "hi": f"x = {k} रखने पर: {s} p({k}) = {v}.",
          "hl": f"x = {k} rakhne par: {s} p({k}) = {v}."}[L]
    return pick(r, q), a_, key, "maths", 9


def zeros_sum_product(r, L):
    a = r.choice([1, 2, 3, 4])
    z1, z2 = r.randint(1, 9), r.randint(1, 9)
    b, c = -a * (z1 + z2), a * z1 * z2
    s1, v1 = step(f"{-b} / {a}")
    s2, v2 = step(f"{c} / {a}")
    p = poly(a, b, c)
    q = {"en": [f"Find the sum and the product of the zeros of {p}."],
         "hi": [f"द्विघात बहुपद {p} के शून्यकों का योग और गुणनफल ज्ञात कीजिए।"],
         "hl": [f"Quadratic polynomial {p} ke zeros ka sum aur product nikalo."]}[L]
    a_ = {"en": f"For ax² + bx + c, sum of zeros = -b/a and product = c/a. Sum: {s1} Product: {s2} The sum is {v1} and the product is {v2}.",
          "hi": f"ax² + bx + c में शून्यकों का योग = -b/a और गुणनफल = c/a. योग: {s1} गुणनफल: {s2} योग {v1} और गुणनफल {v2} है।",
          "hl": f"ax² + bx + c mein zeros ka sum = -b/a aur product = c/a. Sum: {s1} Product: {s2} Sum {v1} aur product {v2} hai."}[L]
    return pick(r, q), a_, f"{z1 + z2},{z1 * z2}", "maths", 10


def eq(a, b, c):
    return f"{'' if a == 1 else a}x {'+' if b > 0 else '-'} {'' if abs(b) == 1 else abs(b)}y = {c}"


def cross_mult(r, L):
    """Positive coefficients only, so no step holds a negative number; the drawn x, y are the key."""
    x, y = r.randint(1, 9), r.randint(1, 9)
    a1, b1, a2, b2 = (r.randint(1, 7) for _ in range(4))
    den = a1 * b2 - a2 * b1
    if den <= 0:
        return None
    c1, c2 = a1 * x + b1 * y, a2 * x + b2 * y
    sx, vx = step(f"({c1} * {b2} - {c2} * {b1}) / ({a1} * {b2} - {a2} * {b1})")
    sy, vy = step(f"({a1} * {c2} - {a2} * {c1}) / ({a1} * {b2} - {a2} * {b1})")
    E1, E2 = eq(a1, b1, c1), eq(a2, b2, c2)
    q = {"en": [f"Solve by cross multiplication: {E1} and {E2}.", f"Find x and y: {E1}, {E2}."],
         "hi": [f"वज्र-गुणन विधि से हल कीजिए: {E1} और {E2}.", f"समीकरण युग्म {E1}, {E2} से x और y ज्ञात कीजिए।"],
         "hl": [f"Cross multiplication se solve karo: {E1} aur {E2}.", f"{E1} aur {E2} se x aur y nikalo."]}[L]
    rule = "x = (c1b2 - c2b1)/(a1b2 - a2b1), y = (a1c2 - a2c1)/(a1b2 - a2b1)."
    a_ = {"en": f"{rule} {sx} {sy} So x = {vx} and y = {vy}.",
          "hi": f"{rule} {sx} {sy} अतः x = {vx} और y = {vy}.",
          "hl": f"{rule} {sx} {sy} Isliye x = {vx} aur y = {vy}."}[L]
    return pick(r, q), a_, f"{x},{y}", "maths", 10


def midpoint(r, L):
    x1, y1, x2, y2 = (r.randint(0, 20) for _ in range(4))
    if (x1 + x2) % 2 or (y1 + y2) % 2 or (x1, y1) == (x2, y2):
        return None
    sx, vx = step(f"({x1} + {x2}) / 2")
    sy, vy = step(f"({y1} + {y2}) / 2")
    q = {"en": [f"Find the midpoint of the line segment joining A({x1}, {y1}) and B({x2}, {y2})."],
         "hi": [f"बिंदुओं A({x1}, {y1}) और B({x2}, {y2}) को मिलाने वाले रेखाखंड का मध्य-बिंदु ज्ञात कीजिए।"],
         "hl": [f"A({x1}, {y1}) aur B({x2}, {y2}) ko jodne wale line segment ka midpoint nikalo."]}[L]
    a_ = {"en": f"Midpoint = ((x1 + x2)/2, (y1 + y2)/2). {sx} {sy} The midpoint is ({vx}, {vy}).",
          "hi": f"मध्य-बिंदु = ((x1 + x2)/2, (y1 + y2)/2). {sx} {sy} मध्य-बिंदु ({vx}, {vy}) है।",
          "hl": f"Midpoint = ((x1 + x2)/2, (y1 + y2)/2). {sx} {sy} Midpoint ({vx}, {vy}) hai."}[L]
    return pick(r, q), a_, f"{(x1 + x2) // 2},{(y1 + y2) // 2}", "maths", 10


def section(r, L):
    m, n = r.randint(1, 4), r.randint(1, 4)
    x1, y1, x2, y2 = (r.randint(0, 15) for _ in range(4))
    px, py = F(m * x2 + n * x1, m + n), F(m * y2 + n * y1, m + n)
    if px.denominator != 1 or py.denominator != 1 or m == n:
        return None
    sx, vx = step(f"({m} * {x2} + {n} * {x1}) / ({m} + {n})")
    sy, vy = step(f"({m} * {y2} + {n} * {y1}) / ({m} + {n})")
    q = {"en": [f"Find the point that divides the line segment joining A({x1}, {y1}) and B({x2}, {y2}) internally in the ratio {m} : {n}."],
         "hi": [f"A({x1}, {y1}) और B({x2}, {y2}) को मिलाने वाले रेखाखंड को {m} : {n} के अनुपात में अंतः विभाजित करने वाला बिंदु ज्ञात कीजिए।"],
         "hl": [f"A({x1}, {y1}) aur B({x2}, {y2}) wale line segment ko {m} : {n} mein andar se baantne wala point nikalo."]}[L]
    a_ = {"en": f"Section formula: ((m x2 + n x1)/(m + n), (m y2 + n y1)/(m + n)). {sx} {sy} The point is ({vx}, {vy}).",
          "hi": f"विभाजन सूत्र: ((m x2 + n x1)/(m + n), (m y2 + n y1)/(m + n)). {sx} {sy} बिंदु ({vx}, {vy}) है।",
          "hl": f"Section formula: ((m x2 + n x1)/(m + n), (m y2 + n y1)/(m + n)). {sx} {sy} Point ({vx}, {vy}) hai."}[L]
    return pick(r, q), a_, f"{px},{py}", "maths", 10


def mean(r, L):
    k = r.randint(5, 8)
    xs = [r.randint(10, 99) for _ in range(k)]
    if not nice(F(sum(xs), k)):
        return None
    s, v = step(f"({' + '.join(map(str, xs))}) / {k}")
    who_en = pick(r, NAMES_EN)
    data = ", ".join(map(str, xs))
    q = {"en": [f"Find the mean of {data}.", f"{who_en}'s marks in {k} tests are {data}. What are the average marks?"],
         "hi": [f"{data} का माध्य ज्ञात कीजिए।", f"{k} परीक्षाओं में {pick(r, NAMES_HI)} के अंक {data} हैं। औसत अंक कितने हैं?"],
         "hl": [f"{data} ka mean nikalo.", f"{k} tests mein {who_en} ke marks {data} hain. Average marks kitne hain?"]}[L]
    a_ = {"en": f"Mean = sum of the values ÷ number of values. {s} The mean is {v}.",
          "hi": f"माध्य = सभी मानों का योग ÷ मानों की संख्या. {s} माध्य {v} है।",
          "hl": f"Mean = sabhi values ka yog ÷ values ki sankhya. {s} Mean {v} hai."}[L]
    return pick(r, q), a_, F(sum(xs), k), "maths", 9


def grouped_mean(r, L):
    k = r.randint(3, 5)
    w = r.choice([10, 20])
    lo = r.choice([0, 10, 20])
    cls = [(lo + i * w, lo + (i + 1) * w) for i in range(k)]
    xs = [(a + b) // 2 for a, b in cls]
    fs = [r.randint(2, 15) for _ in range(k)]
    if not nice(F(sum(f * x for f, x in zip(fs, xs)), sum(fs))):
        return None
    s1, v1 = step(" + ".join(f"{f} * {x}" for f, x in zip(fs, xs)))
    s2, v2 = step(" + ".join(map(str, fs)))
    s3, v3 = step(f"{v1} / {v2}")
    tab = "; ".join(f"{a}-{b}: {f}" for (a, b), f in zip(cls, fs))
    q = {"en": [f"Find the mean of this grouped data (class: frequency): {tab}."],
         "hi": [f"निम्न वर्गीकृत आँकड़ों का माध्य ज्ञात कीजिए (वर्ग: बारंबारता): {tab}."],
         "hl": [f"Is grouped data ka mean nikalo (class: frequency): {tab}."]}[L]
    mids = ", ".join(map(str, xs))
    a_ = {"en": f"Class marks are {mids}. Mean = Σfx ÷ Σf. Σfx: {s1} Σf: {s2} {s3} The mean is {v3}.",
          "hi": f"वर्ग चिह्न {mids} हैं। माध्य = Σfx ÷ Σf. Σfx: {s1} Σf: {s2} {s3} माध्य {v3} है।",
          "hl": f"Class marks {mids} hain. Mean = Σfx ÷ Σf. Σfx: {s1} Σf: {s2} {s3} Mean {v3} hai."}[L]
    return pick(r, q), a_, F(sum(f * x for f, x in zip(fs, xs)), sum(fs)), "maths", 10


def probability(r, L):
    a, b, c = r.randint(1, 12), r.randint(1, 12), r.randint(0, 10)
    t = a + b + c
    if not nice(F(a, t), 4):
        return None
    s, v = step(f"{a} / ({a} + {b} + {c})" if c else f"{a} / ({a} + {b})")
    if c:
        q = {"en": [f"A bag has {a} red, {b} blue and {c} green balls. One ball is drawn at random. What is the probability that it is red?"],
             "hi": [f"एक थैले में {a} लाल, {b} नीली और {c} हरी गेंदें हैं। यादृच्छया एक गेंद निकाली जाती है। उसके लाल होने की प्रायिकता क्या है?"],
             "hl": [f"Ek bag mein {a} laal, {b} neeli aur {c} hari balls hain. Ek ball random nikali. Laal hone ki probability kya hai?"]}[L]
    else:
        q = {"en": [f"A box has {a} good pens and {b} broken pens. One pen is taken out at random. Find the probability that it is good."],
             "hi": [f"एक डिब्बे में {a} अच्छे और {b} खराब पेन हैं। यादृच्छया एक पेन निकाला जाता है। उसके अच्छा होने की प्रायिकता ज्ञात कीजिए।"],
             "hl": [f"Ek dibbe mein {a} achhe aur {b} kharab pen hain. Ek pen random nikala. Achha hone ki probability kya hai?"]}[L]
    a_ = {"en": f"P = favourable outcomes ÷ total outcomes = {a}/{t}. {s} The probability is {v}.",
          "hi": f"प्रायिकता = अनुकूल परिणाम ÷ कुल परिणाम = {a}/{t}. {s} प्रायिकता {v} है।",
          "hl": f"Probability = favourable ÷ total = {a}/{t}. {s} Probability {v} hai."}[L]
    return pick(r, q), a_, F(a, t), "maths", 10


SOLIDS = {"cyl_vol": ("22 / 7 * {r} * {r} * {h}", lambda r, h: F(22, 7) * r * r * h, "πr²h"),
          "cone_vol": ("22 / 7 * {r} * {r} * {h} / 3", lambda r, h: F(22, 7) * r * r * h / 3, "1/3 πr²h"),
          "cyl_csa": ("2 * 22 / 7 * {r} * {h}", lambda r, h: 2 * F(22, 7) * r * h, "2πrh"),
          "sphere_vol": ("4 / 3 * 22 / 7 * {r} * {r} * {r}", lambda r, h: F(4, 3) * F(22, 7) * r ** 3, "4/3 πr³")}
SOLID_WORDS = {"cyl_vol": ("the volume of a cylinder", "बेलन का आयतन", "cylinder ka volume", "cm³"),
               "cone_vol": ("the volume of a cone", "शंकु का आयतन", "cone ka volume", "cm³"),
               "cyl_csa": ("the curved surface area of a cylinder", "बेलन का वक्र पृष्ठीय क्षेत्रफल", "cylinder ka curved surface area", "cm²"),
               "sphere_vol": ("the volume of a sphere", "गोले का आयतन", "sphere ka volume", "cm³")}


def solid(kind):
    def gen(r, L):
        rad, h = 7 * r.randint(1, 4), r.randint(2, 30)
        e, f, name = SOLIDS[kind]
        key = f(rad, h)
        if key.denominator != 1:
            return None
        s, v = step(e.format(r=rad, h=h))
        en, hi, hl, unit = SOLID_WORDS[kind]
        hh = "" if kind == "sphere_vol" else f", height {h} cm"
        hh_hi = "" if kind == "sphere_vol" else f" और ऊँचाई {h} cm"
        hh_hl = "" if kind == "sphere_vol" else f" aur height {h} cm"
        q = {"en": [f"Find {en} with radius {rad} cm{hh}. (Take π = 22/7.)"],
             "hi": [f"त्रिज्या {rad} cm{hh_hi} वाले {hi.split(' का ')[0]} का {hi.split(' का ')[1]} ज्ञात कीजिए। (π = 22/7 लीजिए)"],
             "hl": [f"Radius {rad} cm{hh_hl} wale {hl} nikalo. (π = 22/7 lo)"]}[L]
        a_ = {"en": f"Formula: {name}. {s} The answer is {v} {unit}.",
              "hi": f"सूत्र: {name}. {s} उत्तर {v} {unit} है।",
              "hl": f"Formula: {name}. {s} Answer {v} {unit} hai."}[L]
        return pick(r, q), a_, key, "maths", 10 if kind != "cyl_csa" else 9
    return gen


def simple_interest(r, L):
    p, rt, t = 100 * r.randint(5, 200), r.choice([4, 5, 6, 8, 10, 12]), r.randint(1, 6)
    key = F(p * rt * t, 100)
    s, v = step(f"{p} * {rt} * {t} / 100")
    nm = pick(r, NAMES_EN)
    q = {"en": [f"{nm} deposits {p} rupees at {rt}% simple interest per year. What is the interest after {t} years?"],
         "hi": [f"{pick(r, NAMES_HI)} ने {p} रुपये {rt}% वार्षिक साधारण ब्याज पर जमा किए। {t} वर्ष बाद ब्याज कितना होगा?"],
         "hl": [f"{nm} ne {p} rupaye {rt}% saal ke simple interest par jama kiye. {t} saal baad interest kitna hoga?"]}[L]
    a_ = {"en": f"SI = P × R × T ÷ 100. {s} The interest is {v} rupees.",
          "hi": f"साधारण ब्याज = मूलधन × दर × समय ÷ 100. {s} ब्याज {v} रुपये होगा।",
          "hl": f"SI = P × R × T ÷ 100. {s} Interest {v} rupaye hoga."}[L]
    return pick(r, q), a_, key, "maths", 8


def compound_interest(r, L):
    rt = r.choice([5, 10, 20])
    p = {5: 400, 10: 100, 20: 25}[rt] * r.randint(5, 100)
    amt = F(p) * F(100 + rt, 100) ** 2
    s1, v1 = step(f"{p} * (100 + {rt}) / 100 * (100 + {rt}) / 100")
    s2, v2 = step(f"{v1} - {p}")
    q = {"en": [f"Find the compound interest on {p} rupees for 2 years at {rt}% per year, compounded yearly."],
         "hi": [f"{p} रुपये पर {rt}% वार्षिक दर से 2 वर्ष का चक्रवृद्धि ब्याज ज्ञात कीजिए (ब्याज वार्षिक संयोजित)।"],
         "hl": [f"{p} rupaye par {rt}% saalana dar se 2 saal ka compound interest nikalo."]}[L]
    a_ = {"en": f"A = P(1 + R/100)², CI = A - P. {s1} {s2} The compound interest is {v2} rupees.",
          "hi": f"मिश्रधन = P(1 + R/100)², चक्रवृद्धि ब्याज = मिश्रधन - मूलधन. {s1} {s2} चक्रवृद्धि ब्याज {v2} रुपये है।",
          "hl": f"A = P(1 + R/100)², CI = A - P. {s1} {s2} Compound interest {v2} rupaye hai."}[L]
    return pick(r, q), a_, amt - p, "maths", 8


# -------------------------------------------------------------------------------------------- science
def phys(kind, expr, key, en, hi, hl, ans, cls=9):
    """A one-step physics numerical. expr/key take the drawn values; en/hi/hl are question wordings, ans the
    (formula, unit) pair per language."""
    def gen(r, L):
        vals = DRAW[kind](r)
        if vals is None:
            return None
        k = key(**vals)
        if not nice(k):
            return None
        s, v = step(expr.format(**vals))
        q = {"en": en, "hi": hi, "hl": hl}[L]
        f, unit, say = ans[L]
        return pick(r, q).format(**vals), f"{f} {s} {say.format(v=v, unit=unit)}", k, "science", cls
    return gen


DRAW = {
    "speed": lambda r: {"d": r.choice([60, 90, 120, 150, 180, 240, 300, 360]), "t": r.choice([2, 3, 4, 5, 6])},
    "accel": lambda r: (lambda u, t: {"u": u, "v": u + t * r.randint(1, 5), "t": t})(r.randint(0, 20), r.randint(2, 10)),
    "dist_acc": lambda r: {"u": r.randint(0, 10), "a": r.choice([2, 4]), "t": r.randint(2, 10)},
    "force": lambda r: {"m": r.randint(2, 60), "a": r.randint(1, 12)},
    "work": lambda r: {"f": r.randint(5, 200), "s": r.randint(2, 30)},
    "power": lambda r: (lambda t: {"w": t * r.randint(10, 200), "t": t})(r.randint(2, 20)),
    "ke": lambda r: {"m": 2 * r.randint(1, 30), "v": r.randint(2, 20)},
    "pe": lambda r: {"m": r.randint(1, 50), "h": r.randint(2, 40)},
    "momentum": lambda r: {"m": r.randint(1, 80), "v": r.randint(2, 25)},
    "density": lambda r: (lambda vol: {"mass": vol * r.choice([2, 3, 5, 8, 10, 11, 19]), "vol": vol})(r.randint(2, 40)),
    "pressure": lambda r: (lambda a: {"f": a * r.randint(10, 500), "a": a})(r.choice([2, 4, 5, 10, 20])),
    "ohm_v": lambda r: {"i": r.randint(1, 10), "res": r.randint(2, 50)},
    "ohm_i": lambda r: (lambda res: {"v": res * r.randint(1, 10), "res": res})(r.randint(2, 40)),
    "series": lambda r: {"r1": r.randint(1, 30), "r2": r.randint(1, 30), "r3": r.randint(1, 30)},
    "parallel": lambda r: (lambda a, b: {"r1": a, "r2": b} if (a * b) % (a + b) == 0 else None)(r.choice([2, 3, 4, 6, 8, 10, 12, 15, 20, 30]), r.choice([2, 3, 4, 6, 8, 10, 12, 15, 20, 30, 60])),
    "elec_power": lambda r: {"v": r.choice([6, 12, 110, 220, 230]), "i": r.randint(1, 10)},
    "energy_kwh": lambda r: {"p": r.choice([40, 60, 100, 200, 500, 1000, 1500, 2000]), "h": r.randint(1, 10), "d": r.choice([1, 7, 10, 30])},
}
F_ = F
PHYS = {
    "speed": phys("speed", "{d} / {t}", lambda d, t: F_(d, t),
                  ["A bus covers {d} km in {t} hours. What is its average speed?"],
                  ["एक बस {t} घंटे में {d} km चलती है। उसकी औसत चाल क्या है?"],
                  ["Ek bus {t} ghante mein {d} km chalti hai. Uski average speed kya hai?"],
                  {"en": ("Speed = distance ÷ time.", "km/h", "The average speed is {v} {unit}."),
                   "hi": ("चाल = दूरी ÷ समय.", "km/h", "औसत चाल {v} {unit} है।"),
                   "hl": ("Speed = distance ÷ time.", "km/h", "Average speed {v} {unit} hai.")}),
    "accel": phys("accel", "({v} - {u}) / {t}", lambda u, v, t: F_(v - u, t),
                  ["A car's velocity changes from {u} m/s to {v} m/s in {t} s. Find its acceleration."],
                  ["एक कार का वेग {t} s में {u} m/s से {v} m/s हो जाता है। उसका त्वरण ज्ञात कीजिए।"],
                  ["Ek car ki velocity {t} s mein {u} m/s se {v} m/s ho jaati hai. Acceleration nikalo."],
                  {"en": ("a = (v - u) ÷ t.", "m/s²", "The acceleration is {v} {unit}."),
                   "hi": ("त्वरण = (v - u) ÷ t.", "m/s²", "त्वरण {v} {unit} है।"),
                   "hl": ("a = (v - u) ÷ t.", "m/s²", "Acceleration {v} {unit} hai.")}),
    "dist_acc": phys("dist_acc", "{u} * {t} + {a} * {t} * {t} / 2", lambda u, a, t: u * t + F_(a * t * t, 2),
                     ["A body starts with velocity {u} m/s and moves with uniform acceleration {a} m/s² for {t} s. How far does it go?"],
                     ["एक वस्तु {u} m/s के प्रारंभिक वेग से चलकर {t} s तक {a} m/s² के एकसमान त्वरण से चलती है। वह कितनी दूरी तय करती है?"],
                     ["Ek body {u} m/s se chalna shuru karti hai aur {t} s tak {a} m/s² ke uniform acceleration se chalti hai. Kitni doori tay karti hai?"],
                     {"en": ("s = ut + ½at².", "m", "It covers {v} {unit}."),
                      "hi": ("s = ut + ½at².", "m", "वस्तु {v} {unit} दूरी तय करती है।"),
                      "hl": ("s = ut + ½at².", "m", "Woh {v} {unit} doori tay karti hai.")}),
    "force": phys("force", "{m} * {a}", lambda m, a: m * a,
                  ["What force gives a mass of {m} kg an acceleration of {a} m/s²?"],
                  ["{m} kg द्रव्यमान की वस्तु में {a} m/s² का त्वरण उत्पन्न करने के लिए कितना बल चाहिए?"],
                  ["{m} kg mass mein {a} m/s² acceleration ke liye kitna force chahiye?"],
                  {"en": ("F = m × a.", "N", "The force is {v} {unit}."),
                   "hi": ("बल = द्रव्यमान × त्वरण.", "N", "बल {v} {unit} है।"),
                   "hl": ("F = m × a.", "N", "Force {v} {unit} hai.")}),
    "work": phys("work", "{f} * {s}", lambda f, s: f * s,
                 ["A force of {f} N moves a box {s} m in the direction of the force. How much work is done?"],
                 ["{f} N का बल एक बक्से को बल की दिशा में {s} m खिसकाता है। कितना कार्य हुआ?"],
                 ["{f} N ka force ek box ko force ki direction mein {s} m khiskata hai. Kitna work hua?"],
                 {"en": ("W = F × s.", "J", "The work done is {v} {unit}."),
                  "hi": ("कार्य = बल × विस्थापन.", "J", "किया गया कार्य {v} {unit} है।"),
                  "hl": ("W = F × s.", "J", "Work {v} {unit} hua.")}),
    "power": phys("power", "{w} / {t}", lambda w, t: F_(w, t),
                  ["A motor does {w} J of work in {t} s. What is its power?"],
                  ["एक मोटर {t} s में {w} J कार्य करती है। उसकी शक्ति क्या है?"],
                  ["Ek motor {t} s mein {w} J work karti hai. Uski power kya hai?"],
                  {"en": ("P = W ÷ t.", "W", "The power is {v} {unit}."),
                   "hi": ("शक्ति = कार्य ÷ समय.", "W", "शक्ति {v} {unit} है।"),
                   "hl": ("P = W ÷ t.", "W", "Power {v} {unit} hai.")}),
    "ke": phys("ke", "{m} * {v} * {v} / 2", lambda m, v: F_(m * v * v, 2),
               ["Find the kinetic energy of an object of mass {m} kg moving at {v} m/s."],
               ["{v} m/s से चल रही {m} kg द्रव्यमान की वस्तु की गतिज ऊर्जा ज्ञात कीजिए।"],
               ["{v} m/s se chal rahi {m} kg mass wali object ki kinetic energy nikalo."],
               {"en": ("KE = ½mv².", "J", "The kinetic energy is {v} {unit}."),
                "hi": ("गतिज ऊर्जा = ½mv².", "J", "गतिज ऊर्जा {v} {unit} है।"),
                "hl": ("KE = ½mv².", "J", "Kinetic energy {v} {unit} hai.")}),
    "pe": phys("pe", "{m} * 10 * {h}", lambda m, h: m * 10 * h,
               ["A {m} kg box is lifted to a height of {h} m. Find its potential energy. (g = 10 m/s²)"],
               ["{m} kg के बक्से को {h} m ऊँचाई तक उठाया जाता है। उसकी स्थितिज ऊर्जा ज्ञात कीजिए। (g = 10 m/s²)"],
               ["{m} kg ka box {h} m upar uthaya gaya. Uski potential energy nikalo. (g = 10 m/s²)"],
               {"en": ("PE = mgh.", "J", "The potential energy is {v} {unit}."),
                "hi": ("स्थितिज ऊर्जा = mgh.", "J", "स्थितिज ऊर्जा {v} {unit} है।"),
                "hl": ("PE = mgh.", "J", "Potential energy {v} {unit} hai.")}),
    "momentum": phys("momentum", "{m} * {v}", lambda m, v: m * v,
                     ["Find the momentum of a {m} kg object moving at {v} m/s."],
                     ["{v} m/s के वेग से चल रही {m} kg की वस्तु का संवेग ज्ञात कीजिए।"],
                     ["{v} m/s se chal rahi {m} kg ki object ka momentum nikalo."],
                     {"en": ("p = m × v.", "kg m/s", "The momentum is {v} {unit}."),
                      "hi": ("संवेग = द्रव्यमान × वेग.", "kg m/s", "संवेग {v} {unit} है।"),
                      "hl": ("p = m × v.", "kg m/s", "Momentum {v} {unit} hai.")}),
    "density": phys("density", "{mass} / {vol}", lambda mass, vol: F_(mass, vol),
                    ["A metal block has mass {mass} g and volume {vol} cm³. What is its density?"],
                    ["एक धातु के टुकड़े का द्रव्यमान {mass} g और आयतन {vol} cm³ है। उसका घनत्व क्या है?"],
                    ["Ek metal block ka mass {mass} g aur volume {vol} cm³ hai. Uski density kya hai?"],
                    {"en": ("Density = mass ÷ volume.", "g/cm³", "The density is {v} {unit}."),
                     "hi": ("घनत्व = द्रव्यमान ÷ आयतन.", "g/cm³", "घनत्व {v} {unit} है।"),
                     "hl": ("Density = mass ÷ volume.", "g/cm³", "Density {v} {unit} hai.")}),
    "pressure": phys("pressure", "{f} / {a}", lambda f, a: F_(f, a),
                     ["A force of {f} N acts on an area of {a} m². Find the pressure."],
                     ["{a} m² क्षेत्रफल पर {f} N का बल लगता है। दाब ज्ञात कीजिए।"],
                     ["{a} m² area par {f} N ka force lagta hai. Pressure nikalo."],
                     {"en": ("Pressure = force ÷ area.", "Pa", "The pressure is {v} {unit}."),
                      "hi": ("दाब = बल ÷ क्षेत्रफल.", "Pa", "दाब {v} {unit} है।"),
                      "hl": ("Pressure = force ÷ area.", "Pa", "Pressure {v} {unit} hai.")}),
    "ohm_v": phys("ohm_v", "{i} * {res}", lambda i, res: i * res,
                  ["A current of {i} A flows through a resistor of {res} Ω. What is the potential difference across it?"],
                  ["{res} Ω के प्रतिरोध से {i} A की धारा बहती है। इसके सिरों के बीच विभवांतर कितना है?"],
                  ["{res} Ω ke resistor se {i} A current behta hai. Uske across potential difference kitna hai?"],
                  {"en": ("Ohm's law: V = I × R.", "V", "The potential difference is {v} {unit}."),
                   "hi": ("ओम का नियम: V = I × R.", "V", "विभवांतर {v} {unit} है।"),
                   "hl": ("Ohm's law: V = I × R.", "V", "Potential difference {v} {unit} hai.")}, 10),
    "ohm_i": phys("ohm_i", "{v} / {res}", lambda v, res: F_(v, res),
                  ["A {v} V battery is connected to a {res} Ω resistor. How much current flows?"],
                  ["{v} V की बैटरी को {res} Ω के प्रतिरोध से जोड़ा गया है। कितनी धारा बहेगी?"],
                  ["{v} V ki battery {res} Ω ke resistor se judi hai. Kitna current behega?"],
                  {"en": ("Ohm's law: I = V ÷ R.", "A", "The current is {v} {unit}."),
                   "hi": ("ओम का नियम: I = V ÷ R.", "A", "धारा {v} {unit} है।"),
                   "hl": ("Ohm's law: I = V ÷ R.", "A", "Current {v} {unit} hai.")}, 10),
    "series": phys("series", "{r1} + {r2} + {r3}", lambda r1, r2, r3: r1 + r2 + r3,
                   ["Resistors of {r1} Ω, {r2} Ω and {r3} Ω are joined in series. Find the total resistance."],
                   ["{r1} Ω, {r2} Ω और {r3} Ω के प्रतिरोध श्रेणीक्रम में जोड़े गए हैं। कुल प्रतिरोध ज्ञात कीजिए।"],
                   ["{r1} Ω, {r2} Ω aur {r3} Ω ke resistors series mein jode gaye. Total resistance nikalo."],
                   {"en": ("In series, R = R1 + R2 + R3.", "Ω", "The total resistance is {v} {unit}."),
                    "hi": ("श्रेणीक्रम में R = R1 + R2 + R3.", "Ω", "कुल प्रतिरोध {v} {unit} है।"),
                    "hl": ("Series mein R = R1 + R2 + R3.", "Ω", "Total resistance {v} {unit} hai.")}, 10),
    "parallel": phys("parallel", "{r1} * {r2} / ({r1} + {r2})", lambda r1, r2: F_(r1 * r2, r1 + r2),
                     ["Two resistors of {r1} Ω and {r2} Ω are joined in parallel. Find the equivalent resistance."],
                     ["{r1} Ω और {r2} Ω के दो प्रतिरोध पार्श्वक्रम में जोड़े गए हैं। तुल्य प्रतिरोध ज्ञात कीजिए।"],
                     ["{r1} Ω aur {r2} Ω ke do resistors parallel mein jode gaye. Equivalent resistance nikalo."],
                     {"en": ("For two in parallel, R = R1 × R2 ÷ (R1 + R2).", "Ω", "The equivalent resistance is {v} {unit}."),
                      "hi": ("दो पार्श्वक्रम प्रतिरोधों के लिए R = R1 × R2 ÷ (R1 + R2).", "Ω", "तुल्य प्रतिरोध {v} {unit} है।"),
                      "hl": ("Do parallel resistors ke liye R = R1 × R2 ÷ (R1 + R2).", "Ω", "Equivalent resistance {v} {unit} hai.")}, 10),
    "elec_power": phys("elec_power", "{v} * {i}", lambda v, i: v * i,
                       ["An appliance runs on {v} V and draws {i} A. What is its power?"],
                       ["एक उपकरण {v} V पर चलता है और {i} A धारा लेता है। उसकी शक्ति क्या है?"],
                       ["Ek appliance {v} V par chalta hai aur {i} A current leta hai. Uski power kya hai?"],
                       {"en": ("P = V × I.", "W", "The power is {v} {unit}."),
                        "hi": ("शक्ति = V × I.", "W", "शक्ति {v} {unit} है।"),
                        "hl": ("P = V × I.", "W", "Power {v} {unit} hai.")}, 10),
    "energy_kwh": phys("energy_kwh", "{p} * {h} * {d} / 1000", lambda p, h, d: F_(p * h * d, 1000),
                       ["An electric appliance of {p} W is used {h} hours a day for {d} days. How many units (kWh) of energy does it use?"],
                       ["{p} W का एक बिजली उपकरण प्रतिदिन {h} घंटे, {d} दिन तक चलता है। कितनी यूनिट (kWh) ऊर्जा खर्च होगी?"],
                       ["{p} W ka ek bijli ka appliance roz {h} ghante, {d} din tak chalta hai. Kitni unit (kWh) energy lagegi?"],
                       {"en": ("Energy (kWh) = power (W) × hours ÷ 1000.", "kWh", "It uses {v} {unit}."),
                        "hi": ("ऊर्जा (kWh) = शक्ति (W) × घंटे ÷ 1000.", "kWh", "{v} {unit} ऊर्जा खर्च होगी।"),
                        "hl": ("Energy (kWh) = power (W) × hours ÷ 1000.", "kWh", "{v} {unit} energy lagegi.")}, 10),
}


def lens_power(r, L):
    f, kind = r.choice([10, 20, 25, 40, 50, 100, 200]), r.choice(["convex", "concave"])
    s, v = step(f"100 / {f}")
    sign = "" if kind == "convex" else "-"
    k = F(100, f) * (1 if kind == "convex" else -1)
    hi_kind = {"convex": "उत्तल", "concave": "अवतल"}[kind]
    q = {"en": [f"Find the power of a {kind} lens of focal length {f} cm."],
         "hi": [f"{f} cm फोकस दूरी वाले {hi_kind} लेंस की क्षमता ज्ञात कीजिए।"],
         "hl": [f"{f} cm focal length wale {kind} lens ki power nikalo."]}[L]
    tail = {"convex": {"en": "A convex lens has positive power", "hi": "उत्तल लेंस की क्षमता धनात्मक होती है",
                       "hl": "Convex lens ki power positive hoti hai"},
            "concave": {"en": "A concave lens has negative power", "hi": "अवतल लेंस की क्षमता ऋणात्मक होती है",
                        "hl": "Concave lens ki power negative hoti hai"}}[kind][L]
    a_ = {"en": f"P = 100 ÷ f (f in cm). {s} {tail}, so P = {sign}{v} D.",
          "hi": f"P = 100 ÷ f (f cm में). {s} {tail}, इसलिए P = {sign}{v} D.",
          "hl": f"P = 100 ÷ f (f cm mein). {s} {tail}, isliye P = {sign}{v} D."}[L]
    return pick(r, q), a_, k, "science", 10


ATOMS = {"H": 1, "C": 12, "N": 14, "O": 16, "Na": 23, "Mg": 24, "S": 32, "Cl": 35.5, "Ca": 40, "K": 39}
COMPOUNDS = [("H2O", {"H": 2, "O": 1}), ("CO2", {"C": 1, "O": 2}), ("NaCl", {"Na": 1, "Cl": 1}), ("NH3", {"N": 1, "H": 3}),
             ("CH4", {"C": 1, "H": 4}), ("H2SO4", {"H": 2, "S": 1, "O": 4}), ("CaCO3", {"Ca": 1, "C": 1, "O": 3}),
             ("MgO", {"Mg": 1, "O": 1}), ("HCl", {"H": 1, "Cl": 1}), ("NaOH", {"Na": 1, "O": 1, "H": 1}),
             ("KCl", {"K": 1, "Cl": 1}), ("C2H6", {"C": 2, "H": 6}), ("HNO3", {"H": 1, "N": 1, "O": 3}), ("SO2", {"S": 1, "O": 2})]


def mm_expr(c):
    return " + ".join(f"{n} * {num(ATOMS[a])}" if n > 1 else num(ATOMS[a]) for a, n in c.items())


def molar_mass(r, L):
    f, c = pick(r, COMPOUNDS)
    s, v = step(mm_expr(c))
    given = ", ".join(f"{a} = {num(ATOMS[a])}" for a in c)
    q = {"en": [f"Find the molecular mass of {f}. ({given} u)"],
         "hi": [f"{f} का आण्विक द्रव्यमान ज्ञात कीजिए। ({given} u)"],
         "hl": [f"{f} ka molecular mass nikalo. ({given} u)"]}[L]
    a_ = {"en": f"Add the atomic masses of all atoms. {s} The molecular mass of {f} is {v} u.",
          "hi": f"सभी परमाणुओं के परमाणु द्रव्यमान जोड़िए। {s} {f} का आण्विक द्रव्यमान {v} u है।",
          "hl": f"Sabhi atoms ke atomic mass jodo. {s} {f} ka molecular mass {v} u hai."}[L]
    return pick(r, q), a_, sum(F(ATOMS[a]).limit_denominator(2) * n for a, n in c.items()), "science", 9


def moles(r, L):
    f, c = pick(r, COMPOUNDS)
    m = sum(F(ATOMS[a]).limit_denominator(2) * n for a, n in c.items())
    n = r.choice([F(1, 2), 1, 2, 3, 4, 5, F(1, 4), 10])
    mass = m * n
    if not nice(mass, 2):
        return None
    s1, v1 = step(mm_expr(c))
    s2, v2 = step(f"{num(mass)} / {v1}")
    given = ", ".join(f"{a} = {num(ATOMS[a])}" for a in c)
    q = {"en": [f"How many moles are there in {num(mass)} g of {f}? ({given} u)"],
         "hi": [f"{num(mass)} g {f} में कितने मोल हैं? ({given} u)"],
         "hl": [f"{num(mass)} g {f} mein kitne mole hain? ({given} u)"]}[L]
    a_ = {"en": f"Molar mass of {f}: {s1} Moles = mass ÷ molar mass. {s2} There are {v2} moles.",
          "hi": f"{f} का मोलर द्रव्यमान: {s1} मोल = द्रव्यमान ÷ मोलर द्रव्यमान. {s2} {v2} मोल हैं।",
          "hl": f"{f} ka molar mass: {s1} Mole = mass ÷ molar mass. {s2} {v2} mole hain."}[L]
    return pick(r, q), a_, n, "science", 9


KINDS = {"ap_nth": ap_nth, "ap_sum": ap_sum, "ap_which": ap_which, "poly_value": poly_value,
         "zeros": zeros_sum_product, "cross_mult": cross_mult, "midpoint": midpoint, "section": section,
         "mean": mean, "grouped_mean": grouped_mean, "probability": probability,
         **{k: solid(k) for k in SOLIDS}, "simple_interest": simple_interest, "compound_interest": compound_interest,
         **PHYS, "lens_power": lens_power, "molar_mass": molar_mass, "moles": moles}


# ------------------------------------------------------------------------------------------ checks
def key_text(k) -> str:
    if isinstance(k, str):
        return k
    return num(float(k))


def final_numbers(ans: str) -> list[str]:
    tail = re.split(r">>", ans)[-1]
    return [x.replace(",", "") for x in re.findall(r"-?\d+(?:\.\d+)?", tail)]


def eval_texts() -> list[str]:
    """Every eval / test question we may read for a leak check (the private eval is checked by hash in
    anulm.data.licences, never opened)."""
    pats = ["experiments/reasoning/reasoning_set.jsonl", "mobile/eval/*.jsonl", "data/omni/*_test.jsonl",
            "data/omni/multiquery_eval_*.jsonl", "data/omni/multistep_reworded*.jsonl",
            "edtech/packs/class10_maths_hi/questions.jsonl"]
    out = []
    for p in pats:
        for f in ROOT.glob(p):
            for l in open(f, encoding="utf-8"):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                for k in ("question", "q", "text", "input", "command", "prompt"):
                    if isinstance(r.get(k), str):
                        out.append(r[k])
    return out


def words(t: str) -> list[str]:
    return re.findall(r"[^\s.,!?;:()\"।]+", t.lower())     # not \w: that splits Hindi words at vowel signs


def runs(t: str, n: int = 8) -> set:
    w = words(t)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def build(per: int, seed: int = SEED):
    r = random.Random(seed)
    rows, seen, stats = [], set(), Counter()
    for kind, gen in KINDS.items():
        for L in ("en", "hi", "hl"):
            got, tries = 0, 0
            while got < per and tries < per * 60:
                tries += 1
                out = gen(r, L)
                if out is None:
                    continue
                q, a, key, subject, cls = out
                if q in seen:
                    stats["dup"] += 1
                    continue
                if not check_steps(a):
                    stats["bad_step"] += 1
                    continue
                kt = key_text(key)
                want = kt.split(",")
                fin = final_numbers(a)
                if not all(w in fin for w in want):
                    raise AssertionError(f"{kind}/{L}: key {kt} not in the answer's last part: {a}")
                seen.add(q)
                rid = f"num18_{kind}_{L}_{got:04d}"
                rows.append({"question": q, "answer": a, "lang": "hi" if L == "hi" else "en", "language": L,
                             "kind": kind, "subject": subject, "class": cls, "key": kt, "src": "anulm_written", "id": rid})
                got += 1
            stats[f"short_{kind}_{L}"] += per - got if got < per else 0
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=120, help="rows per kind and language")
    a = ap.parse_args()
    rows, stats = build(a.per)
    ev = eval_texts()
    ev_exact = {" ".join(words(t)) for t in ev}
    ev_runs = set().union(*(runs(t) for t in ev))
    keep, leaks = [], Counter()
    for row in rows:
        if " ".join(words(row["question"])) in ev_exact:
            leaks["exact"] += 1
            continue
        if runs(row["question"]) & ev_runs:
            leaks["8-word run"] += 1
            continue
        keep.append(row)
    val = [x for x in keep if int(hashlib.sha256(x["id"].encode()).hexdigest()[:8], 16) % 25 == 0]
    tr = [x for x in keep if x not in val]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", tr), ("validation", val)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for x in part:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"eval texts checked: {len(ev):,}; dropped as leaks: {dict(leaks)}; skipped in building: "
          f"{ {k: v for k, v in stats.items() if v} }")
    print(f"train {len(tr):,}, validation {len(val):,} -> {OUT}")
    print("by language:", dict(Counter(x["language"] for x in keep)), "by subject:", dict(Counter(x["subject"] for x in keep)),
          "by class:", dict(Counter(x["class"] for x in keep)))


if __name__ == "__main__":
    main()
