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
    return float(eval(e, {"__builtins__": {}}, {}))      # only digits, spaces and + - * / ( ) . reach here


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


def snap_order(expr: str, question: str) -> str:
    """An order step checked against its question: each name it misspelt put back to the nearest name in the
    question ("last(भावना > सुरेश > दीपूर्वा)" -> "last(भावना > सुरेश > दीपक)"), and the end it picks set by the
    question's words (order_end). The model's chain is kept as written. Other steps are returned unchanged."""
    m = re.fullmatch(r"\s*(first|last)\((.+)\)\s*", expr)
    names = order_names(question) if m else []
    if not names:
        return expr
    fixed = [n if n in names else min(names, key=lambda k: _dist(n, k)) for n in (x.strip() for x in m.group(2).split(">"))]
    return f"{order_end(question) or m.group(1)}({' > '.join(fixed)})"


def snap_day(expr: str, question: str) -> str:
    """A weekday step that starts from a day the question never names, put back to the one day it names
    ("Today is Thursday ... after 9 days": "Wednesday + 9" -> "Thursday + 9"). Unchanged otherwise."""
    for days in DAYS.values():
        for d in days:
            m = re.fullmatch(r"\s*" + re.escape(d) + r"(\s*[+-]\s*[\d०-९]+\s*)", expr, re.I)
            if not m:
                continue
            named = {x for x in days if re.search(re.escape(x), question, re.I)}
            if d.lower() in {x.lower() for x in named} or len(named) != 1:
                return expr
            return named.pop() + m.group(1)
    return expr


def check_step(expr: str, question: str) -> str:
    """A step checked against its question before the calculator runs it: snap_order, then snap_day."""
    return snap_day(snap_order(expr, question), question)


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
            return out + piece
        out += piece[: m.end()]
        step = open_step(out) or ""
        if question:
            fixed = check_step(step, question)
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
            tail = tail[:n.start()] + res + tail[n.end():]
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
