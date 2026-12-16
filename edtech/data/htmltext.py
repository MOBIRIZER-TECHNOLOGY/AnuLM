"""HTML / XHTML (with MathML) to plain study text, using only the standard library.

- Block elements become paragraph breaks; h1-h6 become "## title" lines; list items start with "- ";
  table rows become "cell | cell".
- MathML becomes readable inline text: fractions a/b, powers x^2, roots √(x), sub-scripts x_1.
- Elements matching a skip rule (scripts, styles, exercises, figure credits, ...) are dropped whole.

Downloaded HTML is untrusted: it is only tokenised here, nothing in it is executed or fetched.
"""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
        "track", "wbr", "mspace", "none", "mprescripts", "maligngroup", "malignmark"}
BLOCK = {"p", "div", "section", "article", "li", "ul", "ol", "table", "tr", "thead", "tbody", "figure",
         "figcaption", "blockquote", "pre", "dl", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6", "header",
         "footer", "aside", "caption", "body", "br", "hr"}
HEAD = {"h1", "h2", "h3", "h4", "h5", "h6"}
INVISIBLE = {"⁡": "", "⁢": "", "⁣": ",", "⁤": "+", " ": " "}


def _local(tag: str) -> str:
    return tag.split(":", 1)[-1].lower()


class _M:
    __slots__ = ("tag", "attrs", "kids")

    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.kids = tag, attrs, []


def _atom(s: str) -> bool:
    # a plain number, or one name with no digits in it ("x", "sin"); "5xy" is wrapped: (5xy)/(15x)
    return bool(re.fullmatch(r"−?\d+([.,]\d+)?|[^\W\d_]+", s))


def _wrap(s: str) -> str:
    s = s.strip()
    return s if _atom(s) or (s.startswith("(") and s.endswith(")")) else f"({s})"


def math_text(n) -> str:
    if isinstance(n, str):
        t = n
        for a, b in INVISIBLE.items():
            t = t.replace(a, b)
        return t
    t, k = n.tag, n.kids
    parts = [math_text(c) for c in k]
    els = [c for c in k if not isinstance(c, str)]
    sub = [math_text(c) for c in els]
    if t == "mo":
        s = "".join(parts).strip()
        for a, b in INVISIBLE.items():
            s = s.replace(a, b)
        if s in {"=", "+", "−", "-", "×", "÷", "<", ">", "≤", "≥", "≠", "≈", "±", "→", "⇒", "·", "⋅"}:
            return f" {s} "
        return s
    if t in {"mtext", "ms"}:
        w = "".join(parts).strip()
        return f" {w} " if re.search(r"[A-Za-z\u0900-\u097F]{2,}", w) else w
    if t in {"mi", "mn"}:
        return "".join(parts)
    if t == "mfrac" and len(sub) >= 2:
        return f"{_wrap(sub[0])}/{_wrap(sub[1])}"
    if t == "msup" and len(sub) >= 2:
        return f"{_wrap(sub[0]) if len(sub[0].strip()) > 1 and not _atom(sub[0].strip()) else sub[0].strip()}^{_wrap(sub[1])}"
    if t == "msub" and len(sub) >= 2:
        return f"{sub[0].strip()}_{_wrap(sub[1])}"
    if t == "msubsup" and len(sub) >= 3:
        return f"{sub[0].strip()}_{_wrap(sub[1])}^{_wrap(sub[2])}"
    if t == "msqrt":
        return f"√{_wrap(''.join(sub))}"
    if t == "mroot" and len(sub) >= 2:
        return f"{sub[1].strip()}√{_wrap(sub[0])}"
    if t in {"mover", "munder", "munderover"} and sub:
        base = sub[0].strip()
        acc = "".join(sub[1:]).strip()
        if acc in {"¯", "‾", "_", "―", "—"}:
            return f"{base}̅" if len(base) == 1 else f"overline({base})"
        if acc in {"→", "⇀"}:
            return f"vector {base}"
        return f"{base} {acc}".strip()
    if t == "mfenced":
        o, c = n.attrs.get("open", "("), n.attrs.get("close", ")")
        sep = n.attrs.get("separators", ",")
        return o + (sep[:1] + " ").join(s.strip() for s in sub) + c
    if t == "mtable":
        return "; ".join(s.strip() for s in sub if s.strip())
    if t in {"mtr", "mlabeledtr"}:
        return "  ".join(s.strip() for s in sub if s.strip())
    if t in {"annotation", "annotation-xml"}:
        return ""
    if t == "semantics":
        return sub[0] if sub else ""
    return "".join(parts)


class HtmlText(HTMLParser):
    def __init__(self, skip=None):
        super().__init__(convert_charrefs=True)
        self.skip = skip or (lambda tag, attrs, ctx: False)
        self.ctx: list[tuple[str, dict]] = []  # open (non-skipped, non-math) elements, for skip rules
        self.out: list[str] = []
        self.skip_depth = 0       # >0 while inside a skipped element
        self.stack: list[str] = []
        self.math: list[_M] = []  # open MathML nodes
        self.head = 0
        self.li = 0

    # --- helpers
    def _emit(self, s: str):
        if self.skip_depth:
            return
        if self.math:
            self.math[-1].kids.append(s)
        else:
            self.out.append(s)

    def _block(self):
        if not self.skip_depth and not self.math:
            self.out.append("\n\n")

    # --- parser callbacks
    def handle_starttag(self, tag, attrs):
        t = _local(tag)
        a = {k.split(":")[-1]: (v or "") for k, v in attrs}
        void = t in VOID
        if self.skip_depth:
            if not void:
                self.skip_depth += 1
            return
        if t in {"script", "style", "head", "noscript", "svg", "object", "iframe", "button", "nav", "form",
                 "select", "textarea"} or self.skip(t, a, self.ctx):
            if not void:
                self.skip_depth = 1
            return
        if t == "math" or self.math:
            if t == "math":
                self.math.append(_M("math", a))
            else:
                node = _M(t, a)
                self.math[-1].kids.append(node)
                if not void:
                    self.math.append(node)
            return
        if t == "img":
            return
        if t in BLOCK:
            self._block()
        if t in HEAD:
            self.out.append("## ")
            self.head += 1
        elif t == "li":
            self.out.append("- ")
        elif t in {"td", "th"}:
            self.out.append(" | ")
        if not void:
            self.stack.append(t)
            self.ctx.append((t, a))

    def handle_startendtag(self, tag, attrs):
        t = _local(tag)
        if self.skip_depth:
            return
        if self.math:
            self.math[-1].kids.append(_M(t, {k: v for k, v in attrs}))
            return
        if t in {"br", "hr"}:
            self.out.append("\n")

    def handle_endtag(self, tag):
        t = _local(tag)
        if t in VOID:
            return
        if self.skip_depth:
            self.skip_depth -= 1
            return
        if self.math:
            node = self.math.pop()
            if not self.math:          # closed the <math> element
                s = re.sub(r"\s+", " ", math_text(node)).strip()
                self.out.append(f" {s} ")
            return
        if t in self.stack:              # tolerate unclosed children (non-XHTML pages)
            while self.stack:
                x = self.stack.pop()
                self.ctx.pop()
                if x == t:
                    break
        if t in HEAD:
            self.head = max(0, self.head - 1)
        if t in BLOCK:
            self._block()

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.math:
            self.math[-1].kids.append(data)
            return
        if "pre" not in self.stack:
            data = re.sub(r"\s+", " ", data)
        self._emit(data)

    def text(self) -> str:
        s = "".join(self.out)
        for a, b in INVISIBLE.items():
            s = s.replace(a, b)
        s = html.unescape(s)
        s = re.sub(r"[ \t\r\f\v]+", " ", s)
        s = re.sub(r" *\n *", "\n", s)
        s = re.sub(r"\n{3,}", "\n\n", s)
        lines = []
        for para in s.split("\n\n"):
            p = para.strip()
            if not p or p in {"-", "|", "##"}:
                continue
            p = re.sub(r"^\|\s*", "", p)
            p = re.sub(r"\s*\|\s*$", "", p)
            p = re.sub(r"\s+([,.;:!?])", r"\1", p)
            if p and p not in {"-", "##"}:
                lines.append(p)
        return "\n\n".join(lines)


_TEX = {r"\times": "×", r"\div": "÷", r"\cdot": "·", r"\pm": "±", r"\leq": "≤", r"\le": "≤", r"\geq": "≥",
        r"\ge": "≥", r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\pi": "π", r"\theta": "θ", r"\alpha": "α",
        r"\beta": "β", r"\gamma": "γ", r"\Delta": "Δ", r"\delta": "δ", r"\lambda": "λ", r"\mu": "μ",
        r"\omega": "ω", r"\nu": "ν", r"\phi": "φ", r"\varphi": "φ", r"\tau": "τ", r"\epsilon": "ε",
        r"\varepsilon": "ε", r"\eta": "η", r"\circ": "°", r"\to": "→", r"\rightarrow": "→", r"\ldots": "...",
        r"\dots": "...", r"\cdots": "...", r"\%": "%", r"\lor": "or", r"\land": "and", r"\prod": "∏", r"\sum": "∑", r"\Omega": "Ω", r"\rho": "ρ", r"\sigma": "σ", r"\infty": "∞", r"\angle": "∠",
        r"\triangle": "△", r"\degree": "°", r"\circ": "°", r"\rightarrow": "→", r"\to": "→", r"\Rightarrow": "⇒",
        r"\therefore": "∴", r"\because": "∵", r"\%": "%", r"\perp": "⊥", r"\parallel": "∥", r"\sim": "~",
        r"\cong": "≅", r"\in": "∈", r"\cup": "∪", r"\cap": "∩", r"\ldots": "...", r"\dots": "...",
        r"\cdots": "...", r"\overline": "", r"\left": "", r"\right": "", r"\displaystyle": "", r"\mathrm": "",
        r"\textbf": "", r"\text": "", r"\mathbf": "", r"\quad": " ", r"\qquad": " ", r"\,": " ", r"\;": " ",
        r"\:": " ", r"\!": "", r"\ ": " "}


def latex_to_text(s: str) -> str:
    """Inline LaTeX (as typed into question editors) to readable text: 7\\frac{1}{2} -> 7 1/2."""
    if "\\" not in s:
        return s
    s = s.replace("\\\\", "\\")
    # layout-only commands carry no text: drop them (their argument, if any, stays)
    s = re.sub(r"\\(?:begin|end)\{[a-z*]+\}(\{[^{}]*\})?", " ", s)
    s = re.sub(r"\\color\{[a-zA-Z]+\}|\\(?:display|text|script)style\b|\\(?:left|right|[bB]igg?[lr]?)\b(?=[^A-Za-z])", "", s)
    s = re.sub(r"\\(?:operatorname|mbox|textrm|textbf|textit|text|mathrm|mathbf|mathit|mathbb|boldsymbol|rm|bf|it)\b\*?", "", s)
    s = re.sub(r"\\[,;:! ]|\\q?quad\b", " ", s)
    s = re.sub(r"\\(?=\s|$)", "; ", s)   # matrix / line break row separator
    s = s.replace("&", " ")
    brace = r"\{((?:[^{}]|\{[^{}]*\})*)\}"
    for _ in range(3):  # nested fractions / roots
        s = re.sub(r"(\d)\s*\\[dt]?frac" + brace + brace, lambda m: f"{m.group(1)} {_wrap(m.group(2))}/{_wrap(m.group(3))}", s)
        s = re.sub(r"\\[dt]?frac" + brace + brace, lambda m: f"{_wrap(m.group(1))}/{_wrap(m.group(2))}", s)
        s = re.sub(r"\\sqrt\[(\w+)\]" + brace, lambda m: f"{m.group(1)}√{_wrap(m.group(2))}", s)
        s = re.sub(r"\\sqrt" + brace, lambda m: f"√{_wrap(m.group(1))}", s)
    for k in sorted(_TEX, key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", lambda m, v=_TEX[k]: v, s)
    s = re.sub(r"\^\{([^{}]*)\}", lambda m: "^" + _wrap(m.group(1)), s)
    s = re.sub(r"_\{([^{}]*)\}", lambda m: "_" + _wrap(m.group(1)), s)
    s = re.sub(r"\^\s*°|\^\{°\}", "°", s)
    s = s.replace("{", "").replace("}", "").replace("$", "")
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)   # any other command: keep its name
    s = re.sub(r"\s*([×÷≤≥≠→⇒])\s*", r" \1 ", s)
    return re.sub(r"[ \t]+", " ", s)


def to_text(markup: str, skip=None) -> str:
    p = HtmlText(skip)
    p.feed(markup)
    p.close()
    return p.text()
