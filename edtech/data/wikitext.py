"""MediaWiki wikitext -> plain text in the shape of the API's plain-text extracts ("== Heading ==" lines).

Used because Wikipedia's API answers this tool's anonymous User-Agent with HTTP 429 after a few requests a
minute, and plain-text extracts of whole articles come one article per request; the latest wikitext of up to
20 articles comes in one request. References, infoboxes, navigation boxes, tables, files, categories and
most templates are dropped; text-bearing templates (convert, frac, math, lang, nowrap ...) keep their text.
"""
from __future__ import annotations

import html
import re

from htmltext import latex_to_text

DROP_TAGS = r"ref|gallery|timeline|score|syntaxhighlight|source|graph|mapframe|templatedata|imagemap|references|indicator"
FILE_NS = r"(?:file|image|media|category|चित्र|श्रेणी|फ़ाइल|फाइल|चित्र|वर्ग)"
DASH = {"ndash": "–", "mdash": "—", "snd": " – ", "spaced ndash": " – ", "spnd": " – ", "nbsp": " ", "pi": "π",
        "=": "=", "!": "|", "degree": "°", "°": "°", "times": "×", "minus": "−", "-": "", "'": "'", "''": "\"",
        "spaces": " ", "·": "·", "middot": "·", "bull": "•", "thinsp": " ", "zwsp": "", "and": "and", "or": "or"}


def _split_args(body: str) -> list[str]:
    out, depth, cur, i = [], 0, [], 0
    while i < len(body):
        two = body[i:i + 2]
        if two in ("{{", "[["):
            depth += 1
            cur.append(two)
            i += 2
            continue
        if two in ("}}", "]]"):
            depth -= 1
            cur.append(two)
            i += 2
            continue
        c = body[i]
        if c == "|" and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def _template(body: str) -> str:
    parts = _split_args(body)
    name = parts[0].strip().lower().replace("_", " ")
    pos = [p.strip() for p in parts[1:] if "=" not in p.split("[[")[0].split("{{")[0]]
    named = {p.split("=", 1)[0].strip(): p.split("=", 1)[1].strip() for p in parts[1:]
             if "=" in p.split("[[")[0].split("{{")[0]}
    if name in DASH:
        return DASH[name]
    if name == "convert" and len(pos) >= 2:
        unit = pos[1] if not re.fullmatch(r"[-–]|to|and|by|x", pos[1]) else (pos[3] if len(pos) > 3 else "")
        rng = f" {pos[1]} {pos[2]}" if re.fullmatch(r"[-–]|to|and|by|x", pos[1]) and len(pos) > 2 else ""
        return f"{pos[0]}{rng} {unit}".strip()
    if name in ("frac", "sfrac", "tmath frac") and pos:
        if len(pos) == 1:
            return f"1/{pos[0]}"
        if len(pos) == 2:
            return f"{pos[0]}/{pos[1]}"
        return f"{pos[0]} {pos[1]}/{pos[2]}"
    if name in ("sqrt", "radic") and pos:
        return f"√({pos[0]})" if len(pos) == 1 else f"{pos[1]}√({pos[0]})"
    if name in ("sup", "su") and pos:
        return "^" + pos[0]
    if name == "sub" and pos:
        return "_" + pos[0]
    if name in ("math", "mvar", "nowrap", "nobr", "small", "big", "var", "em", "strong", "lang", "transl",
                "lang-hi", "linktext", "text", "abbr", "overline", "smallcaps", "small caps", "sc", "angbr",
                "ill", "interlanguage link", "nihongo", "val", "num", "keypress", "chem", "chem2", "ce", "tmath",
                "bracket", "nowiki", "vr", "visible anchor", "anchor", "uline", "underline", "serif", "script",
                "notatypo", "not a typo", "sic", "proper name", "math variable", "bigmath", "hlist", "flatlist",
                "plainlist", "ubl", "unbulleted list", "j", "nowrap begin", "noitalic", "resize") or name.startswith("lang-"):
        if name in ("lang", "transl") and len(pos) >= 2:
            return pos[-1]
        if name in ("hlist", "flatlist", "plainlist", "ubl", "unbulleted list"):
            return ", ".join(p for p in pos if p)
        if name in ("ill", "interlanguage link", "nihongo", "abbr", "anchor", "visible anchor", "val", "num"):
            return pos[0] if pos else ""
        if name in ("chem", "chem2", "ce", "tmath"):
            return latex_to_text(" ".join(pos))
        return " ".join(pos) if name in ("linktext",) else (pos[0] if pos else named.get("1", ""))
    if name in ("circa", "c."):
        return "c. " + (pos[0] if pos else "")
    if name in ("quote", "blockquote", "quotation", "cquote"):
        return pos[0] if pos else named.get("text", named.get("quote", ""))
    return ""  # infoboxes, citations, navigation, notes, maintenance tags ...


def _templates(s: str) -> str:
    # innermost first, repeat until none left
    pat = re.compile(r"\{\{((?:(?!\{\{|\}\}).)*)\}\}", re.S)
    for _ in range(12):
        new = pat.sub(lambda m: _template(m.group(1)), s)
        if new == s:
            break
        s = new
    return s


def _links(s: str) -> str:
    # files and categories (captions may hold nested links): drop with bracket matching
    out, i = [], 0
    rx = re.compile(r"\[\[\s*" + FILE_NS + r"\s*:", re.I)
    while True:
        m = rx.search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.start()])
        depth, j = 0, m.start()
        while j < len(s):
            if s.startswith("[[", j):
                depth += 1
                j += 2
            elif s.startswith("]]", j):
                depth -= 1
                j += 2
                if depth == 0:
                    break
            else:
                j += 1
        i = j
    s = "".join(out)
    s = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[(?:https?:)?//\S+\s([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[(?:https?:)?//\S+\]", "", s)
    s = re.sub(r"https?://\S+", "", s)
    return s


def _tables(s: str) -> str:
    out, depth = [], 0
    for line in s.split("\n"):
        t = line.strip()
        if t.startswith("{|"):
            depth += 1
            continue
        if depth and t.startswith("|}"):
            depth -= 1
            continue
        if not depth:
            out.append(line)
    return "\n".join(out)


def to_text(wt: str) -> str:
    s = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    s = re.sub(rf"<({DROP_TAGS})\b[^>]*/>", "", s, flags=re.I)
    s = re.sub(rf"<({DROP_TAGS})\b[^>]*>.*?</\1\s*>", "", s, flags=re.I | re.S)
    s = re.sub(r"<math\b[^>]*>(.*?)</math\s*>", lambda m: " " + latex_to_text(m.group(1)) + " ", s, flags=re.S | re.I)
    s = re.sub(r"<chem\b[^>]*>(.*?)</chem\s*>", lambda m: latex_to_text(m.group(1)), s, flags=re.S | re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = _tables(s)
    s = _templates(s)
    s = re.sub(r"\{\{|\}\}", "", s)
    s = _links(s)
    s = re.sub(r"\[\[|\]\]", "", s)   # brackets left by broken links in the source
    s = re.sub(r"<sup>(.*?)</sup>", r"^\1", s, flags=re.S | re.I)
    s = re.sub(r"<sub>(.*?)</sub>", r"_\1", s, flags=re.S | re.I)
    s = re.sub(r"</?[a-zA-Z][^>]*>", "", s)
    s = re.sub(r"'{2,5}", "", s)
    s = re.sub(r"__[A-Z]+__", "", s)
    lines = []
    for line in s.split("\n"):
        t = line.strip()
        m = re.match(r"^(={2,6})\s*(.*?)\s*\1$", t)
        if m:
            lines.append(f"\n{m.group(1)} {m.group(2).strip()} {m.group(1)}")
            continue
        t = re.sub(r"^[*#:;]+\s*", "", t)
        t = re.sub(r"\(\s*[,;]?\s*\)", "", t)            # "( )" left by removed pronunciations
        t = re.sub(r"\s+([,.;:।])", r"\1", t)
        t = re.sub(r"[ \t]{2,}", " ", t).strip()
        if t and not re.fullmatch(r"[\W_]+", t):
            lines.append(t)
        elif not t:
            lines.append("")
    s = html.unescape("\n".join(lines)).replace("\u00a0", " ")
    return re.sub(r"\n{3,}", "\n\n", s).strip()
