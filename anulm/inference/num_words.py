"""Number words in a sum -> digits: "बारह आम थे, पाँच खा लिए, कितने बचे?" -> "12 आम थे, 5 खा लिए, कितने बचे?".

The model learnt word problems with digits only, and the app sends a question to the calculator steps when it sees two numbers.
Only "how many / how much" questions are changed, only when fewer than two numbers are in digits already ("दस बजे 29 डिग्री, 32 और") and two are there
afterwards. "one / एक / ek" alone stays a word, and so does
"दो / do" when it is the verb "give". Twin: NumWords.kt (tests/num_words.jsonl checks both).
"""
from __future__ import annotations

import re

_HI = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
       "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
       "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर "
       "पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे "
       "छियानबे सत्तानबे अट्ठानबे निन्यानबे").split()
_EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_RO = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "panch": 5, "paanch": 5, "chhe": 6, "chhah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10,
       "gyarah": 11, "barah": 12, "baarah": 12, "terah": 13, "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19, "bees": 20,
       "pachees": 25, "pachis": 25, "tees": 30, "chalis": 40, "chaalis": 40, "pachas": 50, "pachaas": 50, "sattar": 70, "assi": 80, "nabbe": 90}
_SCALE = {"hundred": 100, "thousand": 1000, "सौ": 100, "हज़ार": 1000, "sau": 100, "hazar": 1000, "hazaar": 1000}


def _soft(w: str) -> str:
    """One spelling: no nukta, chandrabindu as anusvara, छः as छह."""
    w = w.lower().replace("\u0958", "क").replace("\u095b", "ज").replace("\u095c", "ड").replace("\u095d", "ढ").replace("\u093c", "").replace("ँ", "ं")
    return "छह" if w in ("छः", "छे") else w


_VAL = {_soft(w): i for i, w in enumerate(_HI)} | {w: i for i, w in enumerate(_EN)}
_SC = {_soft(w): v for w, v in _SCALE.items()}
_ASK = re.compile(r"कितन|\bkitn|\bhow (?:many|much)\b", re.I)
_ROMAN = re.compile(r"\bkitn", re.I)
_TOK = re.compile(r"[A-Za-z]+|[\u0900-\u0963\u0970-\u097f]+|[0-9०-९]+")
_ONE = ("one", "एक", "ek")
_GIVE = {"कर", "बता", "दे", "लिख", "लगा", "करा", "kar", "bata", "de", "likh", "laga"}


def _value(ws: list[str], val: dict[str, int]) -> int | None:
    """"दो सौ पचास" -> 250, "twenty five" -> 25; None when the words are not one number."""
    total = cur = 0
    last = ""
    for w in ws:
        if w == "and":
            if last != "s":
                return None
        elif w in _SC:
            if last == "s" and _SC[w] == 100 or (cur == 0 and last):
                return None
            cur = (cur or 1) * _SC[w]
            if _SC[w] == 1000:
                total, cur = total + cur, 0
            last = "s"
        elif w in _TENS:
            if last in ("u", "t"):
                return None
            cur, last = cur + _TENS[w], "t"
        else:
            if last == "u" or last == "t" and not 0 < val[w] < 10:
                return None
            cur, last = cur + val[w], "u"
    return None if ws[-1] == "and" else total + cur


def to_digits(q: str) -> str:
    """q with its number words as digits, if it asks for a number and then holds at least two; else q unchanged."""
    if not _ASK.search(q) or len(re.findall(r"[0-9०-९]+", q)) >= 2:
        return q
    val = _VAL | (_RO if _ROMAN.search(q) else {})
    toks = list(_TOK.finditer(q))
    out, at, i = [], 0, 0
    while i < len(toks):
        j = i
        while j < len(toks) and ((w := _soft(toks[j].group())) in val or w in _SC or w in _TENS or (w == "and" and j > i)):
            if j > i and not re.fullmatch(r"\s+|-", q[toks[j - 1].end():toks[j].start()]):
                break
            if w in _ONE and j > i and _soft(toks[j - 1].group()) not in (*_TENS, *_SC, "and"):
                break                                                   # "पंद्रह एक जगह": "one" belongs to the next word
            j += 1
        while j > i and toks[j - 1].group().lower() == "and":
            j -= 1
        if j == i:
            i += 1
            continue
        ws = [_soft(t.group()) for t in toks[i:j]]
        a, b = toks[i].start(), toks[j - 1].end()
        v = _value(ws, val)
        keep = v is None or "-" in q[a:b] and not any(w in _TENS for w in ws) or len(ws) == 1 and (
            ws[0] in _ONE or ws[0] in ("दो", "do") and (
                not re.match(r"\s+[\w\u0900-\u0963]", q[b:]) or i > 0 and _soft(toks[i - 1].group()) in _GIVE))
        if not keep:
            out += [q[at:a], str(v)]
            at = b
        i = j
    new = "".join(out) + q[at:]
    return new if len(re.findall(r"[0-9०-९]+", new)) >= 2 else q
