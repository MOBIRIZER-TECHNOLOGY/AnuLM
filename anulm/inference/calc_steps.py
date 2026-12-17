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


def generate(cont, prompt: str, max_steps: int = 4) -> str:
    """Run cont(text) -> the model's continuation of text (it should stop at the first "=" of an open step
    or at the end of the answer); fill each step's result in. Returns the whole answer after prompt."""
    out = ""
    for _ in range(max_steps + 1):
        piece = cont(prompt + out)
        # Keep only up to the first step's "=": the model's own result for it is never used.
        m = re.search(r"<<(?:(?!<<|>>)[^=\n])*=", piece)
        if not m:
            return out + piece
        out += piece[: m.end()]
        try:
            res = evaluate(open_step(out) or "")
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
