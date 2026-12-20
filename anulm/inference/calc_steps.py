"""Calculator steps inside a reasoning answer, as GSM8K writes them: `<<710 - 40 - 80=590>>`.

The model writes the working up to "=", the calculator writes the result and ">>", the model goes on
and gives the answer in the question's language. The model chooses the numbers and the operation (the
reasoning); the sum itself is exact, as on the phone, whose calculator tool does the same. A 400M model
learns the format but not the arithmetic (logs/reasoning/probe.log: "8 x 11 = 122"), so the arithmetic is
the calculator's.

What a step may hold:
  numbers with + - * x × / ( )            710 - 40 - 80, 5 * 12, 96 / 8
  clock(h)                                 the hour on a 12-hour clock: clock(10 + 2) = 12, clock(5 - 7) = 10
  <day> + n, <day> - n                     Friday + 2 = Sunday, शुक्रवार + 2 = रविवार, Somvar + 4 = Shukravar
  a > b, a < b, a >= b, a <= b              454 > 902 = no   (no "=" comparison: "=" ends the step)
  first(A > B > C), last(A > B > C)        an order the model put together from the facts; the calculator
                                           picks its top or bottom: last(Ravi > Sita > Rahul) = Rahul

Mirrored in the app's CalcSteps.kt.
"""
import re
from collections import Counter

DAYS = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "hi": ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"],
    "hl": ["Somvar", "Mangalvar", "Budhvar", "Guruvar", "Shukravar", "Shanivar", "Ravivar"],
}
DEV = str.maketrans("०१२३४५६७८९", "0123456789")
OPEN, CLOSE = "<<", ">>"


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.4f}".rstrip("0").rstrip(".")


def _arith(e: str) -> float:
    e = e.translate(DEV).replace("×", "*").replace("x", "*").replace("X", "*").replace("÷", "/").replace(",", "")
    if not re.fullmatch(r"[\d\s.+\-*/()]+", e) or not e.strip():
        raise ValueError(f"not a sum: {e!r}")
    if "**" in e or "//" in e or re.search(r"[\d.)]\s*\(|\(\s*\)", e):   # a power, "5(3)", "()": not a sum as the calculator reads it
        raise ValueError(f"not a sum: {e!r}")
    return float(eval(e, {"__builtins__": {}}, {}))      # noqa: S307  only digits, spaces and + - * / ( ) . reach here


def evaluate(expr: str) -> str:
    """The result text for one step, or raises ValueError when the step is not one the calculator reads."""
    e = expr.strip()
    m = re.fullmatch(r"(first|last)\((.+)\)", e)
    if m:
        names = [n.strip() for n in m.group(2).split(">")]
        if len(names) < 2 or not all(names) or len(set(names)) != len(names):
            raise ValueError(f"not an order: {e!r}")
        return names[0] if m.group(1) == "first" else names[-1]
    m = re.fullmatch(r"clock\((.+)\)", e)
    if m:
        return _num((int(round(_arith(m.group(1)))) - 1) % 12 + 1)
    for lang, days in DAYS.items():
        for i, d in enumerate(days):
            m = re.fullmatch(re.escape(d) + r"\s*([+-])\s*([\d०-९]+)", e, re.I)
            if m:
                n = int(m.group(2).translate(DEV))
                return days[(i + (n if m.group(1) == "+" else -n)) % 7]
    m = re.fullmatch(r"(.+?)\s*(>|<)\s*(.+)", e)
    if m:
        a, op, b = _arith(m.group(1)), m.group(2), _arith(m.group(3))
        ok = a > b if op == ">" else a < b
        return "yes" if ok else "no"
    return _num(_arith(e))


def open_step(text: str) -> str | None:
    """The expression of a step the text has opened and not yet closed ("... <<710 - 40 - 80="), else None."""
    i = text.rfind(OPEN)
    if i < 0 or CLOSE in text[i:] or not text.endswith("="):
        return None
    return text[i + 2:-1]


def check_steps(text: str) -> bool:
    """True when every closed step in text has the result the calculator gives (for training data)."""
    for m in re.finditer(r"<<([^=]+?)=([^=<>]+)>>", text):
        try:
            if evaluate(m.group(1)) != m.group(2).strip():
                return False
        except (ValueError, SyntaxError, ZeroDivisionError):
            return False
    return True


def order_names(question: str) -> list[str]:
    """The people an order question compares, read from its facts: each fact's first word and the word after
    "than" (English) or before "से" / "se" (Hindi, Hinglish). "किरण, सलमा से भारी है।" -> किरण, सलमा."""
    names: list[str] = []
    for sent in re.split(r"[.।?!]", question):
        words = re.findall(r"[\w\u0900-\u097F]+", sent)
        if len(words) < 3 or not {"than", "se", "से"} & {w.lower() for w in words}:
            continue
        found = [words[0]]
        for i, w in enumerate(words):
            if w.lower() == "than" and i + 1 < len(words):
                found.append(words[i + 1])
            if w in ("से", "se") and i > 0:
                found.append(words[i - 1])
        names += [n for n in found if n not in names]
    return names


def _dist(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca.lower() != cb.lower()))
    return row[-1]


def _stem(w: str) -> str:
    """One trait word, comparative or superlative, either gender: heavier / heaviest -> heavi, बड़ा / बड़ी -> बड़,
    chhota / chhoti -> chhot."""
    w = w.lower()
    for suf in ("est", "er", "ा", "ी", "े", "a", "i", "e"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[: -len(suf)]
    return w


def order_end(question: str) -> str | None:
    """Which end of the chain an order question asks for, when the facts all use one trait word and the chain
    is written as they are (a > b for "a is heavier than b"): "first" when the question asks for the most of
    that same word ("heaviest", "सबसे भारी"), "last" when it asks for another word, the opposite ("lightest").
    None when it cannot tell (no facts, mixed words, no asked word)."""
    facts, asked = set(), None
    for sent in re.split(r"[.।?!]", question):
        words = re.findall(r"[\w\u0900-\u097F]+", sent)
        low = [w.lower() for w in words]
        for i, w in enumerate(low):
            if w == "than" and i > 0:
                facts.add(_stem(low[i - 1]))
            elif w in ("से", "se") and i + 1 < len(low):
                facts.add(_stem(low[i + 1]))
            elif w in ("सबसे", "sabse") and i + 1 < len(low):
                asked = _stem(low[i + 1])
            elif w.endswith("est") and len(w) > 4:
                asked = _stem(w)
    if len(facts) != 1 or not asked:
        return None
    return "first" if asked in facts else "last"


def order_chain(question: str) -> list[str] | None:
    """The whole chain an order question's facts make, when they use one trait word and link every person into
    one line: "Raju is lighter than Suresh. Alok is lighter than Raju." -> [Alok, Raju, Suresh] (a > b written
    as the facts read: "a is lighter than b" puts a first). None when the facts branch, loop or mix words."""
    pairs, traits = [], set()
    for sent in re.split(r"[.।?!]", question):
        words = re.findall(r"[\w\u0900-\u097F]+", sent)
        low = [w.lower() for w in words]
        if len(words) < 3 or low[0] in ("who", "kaun", "कौन", "सबसे", "sabse", "inmein", "इनमें"):
            continue
        for i, w in enumerate(low):
            if w == "than" and 0 < i < len(words) - 1:
                pairs.append((words[0], words[i + 1])); traits.add(_stem(low[i - 1]))
            elif w in ("से", "se") and i > 0 and i + 1 < len(low):
                pairs.append((words[0], words[i - 1])); traits.add(_stem(low[i + 1]))
    if not pairs or len(traits) != 1:
        return None
    nxt = {}
    for a, b in pairs:
        if a == b or a in nxt:
            return None
        nxt[a] = b
    heads = set(nxt) - set(nxt.values())
    if len(heads) != 1:
        return None
    chain = [heads.pop()]
    while chain[-1] in nxt and len(chain) <= len(pairs):
        chain.append(nxt[chain[-1]])
    return chain if len(chain) == len(pairs) + 1 and len(set(chain)) == len(chain) else None


def order_step(question: str) -> str | None:
    """The order step a question's facts fix on their own ("last(अजय > स्वाति > गीता)"), when they make one line
    and say which end is asked for; else None."""
    chain = order_chain(question)
    end = order_end(question) if chain else None
    return f"{end}({' > '.join(chain)})" if chain and end else None


def snap_order(expr: str, question: str) -> str:
    """An order step checked against its question: each name it misspelt put back to the nearest name in the
    question ("last(भावना > सुरेश > दीपूर्वा)" -> "last(भावना > सुरेश > दीपक)"), and the end it picks set by the
    question's words (order_end). The model's chain is kept as written. Other steps are returned unchanged."""
    forced = order_step(question) if re.match(r"\s*(first|last)\s*\(", expr) else None
    if forced:                                  # the facts make one line: the calculator's chain is that line
        return forced                           # (also when the model's own chain is garbled past reading)
    m = re.fullmatch(r"\s*(first|last)\((.+)\)\s*", expr)
    names = order_names(question) if m else []
    if not names:
        return expr
    fixed = [n if n in names else min(names, key=lambda k: _dist(n, k)) for n in (x.strip() for x in m.group(2).split(">"))]
    return f"{order_end(question) or m.group(1)}({' > '.join(fixed)})"


def _named_day(question: str) -> str | None:
    """The one weekday a question names (in any of the three spellings), else None."""
    named = {d for days in DAYS.values() for d in days if re.search(re.escape(d), question, re.I)}
    return named.pop() if len(named) == 1 else None


def snap_day(expr: str, question: str) -> str:
    """A weekday step that starts from a day the question never names, put back to the one day it names:
    "Wednesday + 9" for "Today is Thursday ... after 9 days" -> "Thursday + 9"; a misspelt day that starts like
    it, "Gurvar + 20" / "Shan invoice + 8" for Guruvar / Shanivar, too. Unchanged otherwise."""
    m = re.fullmatch(r"\s*([^\d+\-()<>=]+?)\s*([+-]\s*[\d०-९]+)\s*", expr)
    day = _named_day(question)
    if not m or not day:
        return expr
    head = m.group(1)
    is_day = any(head.lower() == d.lower() for days in DAYS.values() for d in days)
    if head.lower() == day.lower() or (not is_day and head[:3].lower() != day[:3].lower()):
        return expr
    return f"{day} {m.group(2)}"


LATER = re.compile(r"\b(after|later|from now|baad|aage|mein|pahunch\w*)\b|बाद|आगे|में|पहुँच|पहुंच", re.I)
EARLIER = re.compile(r"\b(before|ago|pehle|peeche|shuru)\b|पहले|पीछे|शुरू", re.I)


def _sign(expr: str, question: str) -> str | None:
    """The direction of a rebuilt step: the question's words (baad / pehle, later / ago) when they say one,
    else the one operator the broken step wrote."""
    later, earlier = bool(LATER.search(question)), bool(EARLIER.search(question))
    if later != earlier:
        return "+" if later else "-"
    plus, minus = "+" in expr, "-" in expr
    return "+" if plus and not minus else "-" if minus and not plus else None


def rebuild_broken(expr: str, question: str) -> str:
    """A weekday or clock step the calculator cannot read ("Rav@gmail(20 - 2)" for "Ravivar ke 20 din baad",
    "clock(12 - 10:)", "clock3: 9") rebuilt from the question: its one named day or clock hour, its one other
    number, and the direction the question's words give (baad / pehle, later / ago; else the step's own). A step the
    calculator reads is returned unchanged, and so is one the question cannot rebuild."""
    try:
        evaluate(expr)
        return expr
    except (ValueError, SyntaxError, ZeroDivisionError):
        pass
    nums = _nums(question)
    day = _named_day(question)
    head = re.sub(r"[^\w\u0900-\u097F]", "", expr)[:3].lower()
    if day and len(nums) == 1 and head and head == day[:3].lower():
        sign = _sign(re.sub(r"[\d०-९]", "", expr), question)
        return f"{day} {sign} {nums[0]}" if sign else expr
    if expr.strip().lower().startswith("clock") and len(nums) == 2:
        hour = re.search(r"([\d०-९]+)\s*(baje|बजे|o'?clock)", question, re.I)
        if not hour:
            return expr
        h = hour.group(1).translate(DEV)
        rest = list((Counter(nums) - Counter([h])).elements())
        sign = _sign(re.sub(r"[\d०-९:]", "", expr), question)
        return f"clock({h} {sign} {rest[0]})" if sign and len(rest) == 1 else expr
    return expr


def _nums(t: str) -> list[str]:
    return [n.translate(DEV) for n in re.findall(r"[\d०-९]+", t)]


def snap_numbers(expr: str, question: str) -> str:
    """A clock or weekday step uses only the question's own numbers (the hours, the days); a number it made up
    ("clock(7 + 2)" for "7 o'clock ... 8 hours later") is put back to the one question number it left unused.
    Sums are not touched: their steps may use a result of an earlier step."""
    m = re.fullmatch(r"\s*clock\((.+)\)\s*", expr)
    day = re.fullmatch(r"\s*(\S+)\s*[+-]\s*[\d०-९]+\s*", expr) if not m else None
    if not m and not (day and any(day.group(1).lower() == d.lower() for v in DAYS.values() for d in v)):
        return expr
    q = _nums(question)
    used = _nums(expr)
    stray = list((Counter(used) - Counter(q)).elements())
    left = list((Counter(q) - Counter(used)).elements())
    if len(stray) != 1 or len(left) != 1:
        return expr
    k = [x.start() for x in re.finditer(r"[\d०-९]+", expr) if x.group().translate(DEV) == stray[0]][-1]   # the later one: the start is copied first
    return expr[:k] + left[0] + expr[k + len(re.match(r"[\d०-९]+", expr[k:]).group()):]


# Numbers that are right in a step without being in the question: double, days in a week, minutes, percent ...
KNOWN = {"2", "7", "10", "12", "24", "30", "60", "100", "365", "1000"}


def snap_sum(expr: str, question: str) -> str:
    """The first step of a sum uses the question's own numbers; a number the model copied wrong ("4920 - 1123"
    for 1255, "6 * 120" for 140) is put back to the unused question number of the same length that differs from
    it in the fewest places (and at least one digit agrees, in place). A number with no such partner (60 for
    minutes in an hour, a 2 for "double") is kept: it is the model's own. A question number copied twice, when
    the step has as many numbers as the question and one question number is left unused ("6 * 6" for 6 rows
    of 8), becomes that unused number; so does a number from nowhere ("131 - 77 + 163" for 68), unless it is one
    of KNOWN."""
    if not re.fullmatch(r"[\d०-९\s.+\-*/x×÷()<>,]+", expr) or not re.search(r"[\d०-९]", expr):
        return expr
    q, used = _nums(question), _nums(expr)
    left = list((Counter(q) - Counter(used)).elements())
    extra = Counter(used) - Counter(q)
    if not extra or not left:
        return expr
    dup = len(used) == len(q) and len(left) == 1                  # "6 * 6" for 6 rows of 8: a number copied twice
    spots = list(re.finditer(r"[\d०-९]+", expr))
    out = expr
    for sp in reversed(spots):                                   # later copies first, as in snap_numbers
        n = sp.group().translate(DEV)
        if extra[n] <= 0:
            continue
        same = [c for c in left if len(c) == len(n)]
        diff = lambda c: sum(a != b for a, b in zip(c, n))
        best = min(same, key=lambda c: (diff(c), abs(int(c) - int(n))), default=None)
        twice = dup and bool(left) and (n in q or n not in KNOWN)
        if twice:
            best = left[0]                # the repeat, or a number from nowhere, takes the one number left unused
        if best is None or (not twice and diff(best) >= len(n)):
            continue
        extra[n] -= 1
        left.remove(best)
        out = out[:sp.start()] + best + out[sp.end():]
    return out


MORE = re.compile(r"\b(more|greater|larger|bigger|higher|zyada|jyada|adhik|bada|badi)\b|अधिक|ज़्यादा|ज्यादा|बड़ा|बड़ी", re.I)
LESS = re.compile(r"\b(less|smaller|lower|fewer|kam|chhota|chhoti)\b|कम|छोटा|छोटी", re.I)


def snap_compare(expr: str, question: str) -> str:
    """A yes/no comparison step written as the question asks it: the question's two numbers in its order and
    the sign its word gives ("Kya 9559, 7438 se zyada hai?" -> "9559 > 7438"; "kam" / "chhota" / "smaller" ->
    "<"). Unchanged when the step is not a comparison, or the question has other than two numbers or both or
    neither kind of word."""
    if not re.fullmatch(r"\s*[\d०-९,.]+\s*[<>]\s*[\d०-९,.]+\s*", expr):
        return expr
    q = _nums(question)
    more, less = bool(MORE.search(question)), bool(LESS.search(question))
    if len(q) != 2 or more == less:
        return expr
    return f"{q[0]} {'>' if more else '<'} {q[1]}"


LEFT = re.compile(r"\b(left|remain\w*|bache|bacha|bachi|baaki|baki)\b|बच|बाकी|बाक़ी", re.I)
GAIN = re.compile(r"\b(earn\w*|gets?|got|gives?|gave|receiv\w*|adds?|added|more|plus|mile|mila|mili|kamaye|kamaya)\b|मिल|कमा|और दिए|जोड़", re.I)


def fill_left(expr: str, question: str) -> str:
    """The first step of a "how much is left" question takes away every amount the question names: a step that
    stopped early ("450 - 120" for 450 rupees, 120 on a bag and 75 on a book) gets the unused question numbers
    taken away too ("450 - 120 - 75"). Only when the step subtracts question numbers alone, starts from the
    largest, and the question has no word that adds (earns, gets, more, mile ...)."""
    if not re.fullmatch(r"\s*[\d०-९]+(\s*-\s*[\d०-९]+)+\s*", expr) or not LEFT.search(question) or GAIN.search(question):
        return expr
    q, used = _nums(question), _nums(expr)
    left = list((Counter(q) - Counter(used)).elements())
    if not left or Counter(used) - Counter(q) or int(used[0]) != max(int(n) for n in q):
        return expr
    return expr.rstrip() + "".join(f" - {n}" for n in left)


def check_step(expr: str, question: str, first: bool = False) -> str:
    """A step checked against its question before the calculator runs it: snap_order, snap_day, snap_numbers,
    rebuild_broken, snap_compare, and for the answer's first step (later steps may use earlier results) snap_sum
    and fill_left."""
    e = snap_compare(rebuild_broken(snap_numbers(snap_day(snap_order(expr, question), question), question), question), question)
    return fill_left(snap_sum(e, question), question) if first else e


def generate(cont, prompt: str, max_steps: int = 4, question: str = "") -> str:
    """Run cont(text) -> the model's continuation of text (it should stop at the first "=" of an open step
    or at the end of the answer); fill each step's result in. Returns the whole answer after prompt.
    With the question, each step is checked against it first (check_step)."""
    out = ""
    for _ in range(max_steps + 1):
        piece = cont(prompt + out)
        # Keep only up to the first step's "=": the model's own result for it is never used.
        m = re.search(r"<<(?:(?!<<|>>)[^=\n])*=", piece)
        if not m:
            # A first step opened and never closed ("<<last(अजय > स्वाती > "मैं" और ..."): an order question whose
            # facts fix the step gets that step, and the model goes on from its result.
            k = piece.find("<<")
            forced = order_step(question) if question and k >= 0 and CLOSE not in out else None
            if not forced:
                return out + piece
            out += piece[:k] + "<<" + forced + "=" + evaluate(forced) + CLOSE
            continue
        out += piece[: m.end()]
        step = open_step(out) or ""
        if question:
            fixed = check_step(step, question, first=CLOSE not in out)
            out = out[: len(out) - len(step) - 1] + fixed + "="
            step = fixed
        try:
            res = evaluate(step)
        except (ValueError, SyntaxError, ZeroDivisionError):
            res = "?"
        out += res + CLOSE
    return out


_NUM = re.compile(r"-?[\d०-९][\d०-९,]*(?:\.\d+)?")
_ALL_DAYS = [d for v in DAYS.values() for d in v]


def copy_final(text: str) -> str:
    """The answer after the last step states that step's result, as the calculator gave it.

    A small model often writes the right step and then retypes the result wrong ("<<23 * 37=851>> 891 eggs")
    or wanders off ("<<Friday + 4=Tuesday>> It is p.m."). So: keep the first sentence after the last step;
    put the result in place of its first number (number results) or its first day / order name (word results);
    end the sentence at the result if a list follows ("12, 13, 14, ..."); write the result alone when the
    sentence never states it. yes/no and unreadable ("?") steps are left as they are. Mirrored in CalcSteps.kt.
    """
    steps = list(re.finditer(r"<<(.*?)=([^>]*)>>", text))
    if not steps:
        return text
    expr, res = steps[-1].group(1), steps[-1].group(2).strip()
    if res in ("?", "yes", "no", ""):
        return text
    cut = steps[-1].end()
    head, tail = text[:cut], _first_sentence(text[cut:])
    if re.fullmatch(r"-?\d+(?:\.\d+)?", res):
        n = _NUM.search(tail)
        if n and n.group().translate(DEV).replace(",", "") != res:
            rest = re.match(r"\s+([\d०-९]+)", tail[n.end():])              # "1 15" for 115: both halves go
            split = rest and (n.group() + rest.group(1)).translate(DEV) == res
            tail = tail[:n.start()] + res + tail[n.end() + (rest.end() if split else 0):]
    else:
        m = re.fullmatch(r"(?:first|last)\((.+)\)", expr.strip())
        words = _ALL_DAYS if res in _ALL_DAYS else ([w.strip() for w in m.group(1).split(">")] if m else [res])
        pat = re.compile("|".join(re.escape(w) for w in sorted(words, key=len, reverse=True) if w), re.I)
        w = pat.search(tail)
        if w and w.group() != res:
            tail = tail[:w.start()] + res + tail[w.end():]
    return head + _state(tail, res)


def _first_sentence(t: str) -> str:
    m = re.search(r"[।!?]|\.(?=\s|$)|\n", t)
    if not m:
        return t
    return t[:m.start()] if m.group() == "\n" else t[:m.end()]


def _state(t: str, res: str) -> str:
    k = t.find(res)
    if k < 0:
        return " " + res + "."
    end = re.search(r"[,;]", t[k + len(res):])
    return t[:k + len(res) + end.start()] + "." if end else t
