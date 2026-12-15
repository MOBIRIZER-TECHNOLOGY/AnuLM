"""Search the saved notes (memory audit 2026-12-15, item 1: "find my note about …").

The phone keeps notes as plain text in notes.json (Tools.kt `Notes`) and until now could only list the
last 20. This finds the notes that match what the user asks for, offline and with no model:

- query(q): the words of the request that are not the command ("find my note about the parking spot"
  -> ["parking", "spot"]; "पार्किंग वाला नोट दिखाओ" -> ["पार्किंग"]; "notes mein doodh dhundo" -> ["doodh"]).
  No words left means "show all notes".
- key(w): a spelling key that ignores script and the usual spelling variation of Hindi in Latin letters,
  so "doodh" finds "दूध", "chaabi" finds "चाबी", "parking" finds "पार्किंग": Devanagari and Latin both go
  to the same consonant letters (aspiration dropped: dh -> d, ph/f -> p, w -> v, z -> j, c/q -> k,
  sh -> s, ch -> one letter, c before e/i/y -> s), the vowels to four (i/ee/ī/ai/ै -> i, u/oo/ū -> u,
  e -> e, o/au -> o), "a" dropped (the
  inherent vowel and ā are written either way), the nasal marks as n, doubled letters once.
- search(notes, q): every note with at least half of the query words, each word matched as itself,
  by key (keys of 3+ letters), by its consonants (3+: "password" ~ "पासवर्ड") or by a shared beginning of 4+ letters ("medicine" ~ "medicines"); best
  first, newer first on a tie, at most `limit`.

The same code is in the app (NotesSearch.kt); tests/test_notes_search.py and NotesSearchTest.kt check
the same cases.
"""
from __future__ import annotations

import re

# Words of the request that say what to do, not what to find (folded: lower case, nukta dropped).
STOP = set("""
find search look up for through check show read open tell me my the a an any all note notes about on regarding
mentioning containing with that which where what did i do have saved save wrote write written please can you
could would anulm zara in of to is was from it there something some list lists and or
मेरे मेरा मेरी मुझे नोट नोट्स में से वाला वाली वाले ढूंढो ढूँढो ढूंढ ढूँढ खोजो खोज दिखाओ दिखा बताओ बता पढ़ो पढो के बारे
क्या मैंने लिखा लिखी था थी थे है हैं कौन सा सी जिसमें जिसमे कृपया जरा अनुलम सर्च करो कर दो दीजिए दें कोई सब लिस्ट सूची और या
mere mera meri mujhe mein me se wala wali wale dhundo dhoondo dhundho dhoondho dhund dhoond khojo khoj dikhao
dikha batao bata padho ke baare bare kya maine likha likhi tha thi the hai hain kaun sa si jisme jismein search
karo kar do dijiye koi sab aur ya
""".split())

FIND = re.compile(
    r"\b(find|search|look\s+(up|for|through)|check)\b.*\bnotes?\b"
    r"|\b(show|read|open|find|any|my)\s+(\w+\s+)?notes?\s+(about|on|regarding|mentioning|containing|with)\b"
    r"|\bwhat\s+did\s+i\s+(note|write|save)\b|\bdo\s+i\s+have\s+(a|any)\s+notes?\b"
    r"|नोट.*(ढूंढो|ढूँढो|ढूंढ दो|ढूँढ दो|खोजो|खोज दो|सर्च)|(वाला|वाले|वाली)\s+नोट(्स)?\s*(दिखाओ|बताओ|पढ़ो|पढो|ढूंढो|ढूँढो|खोजो)"
    r"|मैंने\s.*(नोट\s+किया|लिखा)\s+था"
    r"|\bnotes?\b.*\b(dhundo|dhoondo|dhundho|dhoondho|khojo|search\s+karo|dhund\s+do|dhoond\s+do)\b"
    r"|\b(wala|wale|wali)\s+notes?\s+(dikhao|batao|padho|dhundo|dhoondo|khojo)\b|\bmaine\b.*\b(note\s+kiya|likha)\s+tha\b")

_CONS = {"क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n", "च": "C", "छ": "C", "ज": "j", "झ": "j", "ञ": "n",
         "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n", "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
         "प": "p", "फ": "p", "ब": "b", "भ": "b", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "s",
         "ष": "s", "स": "s", "ह": "h", "ळ": "l"}
_VOW = {"ा": "", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "i", "ो": "o", "ौ": "o",
        "ॅ": "e", "ॉ": "o", "अ": "", "आ": "", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e",
        "ऐ": "i", "ओ": "o", "औ": "o", "ऑ": "o", "ऍ": "e", "ं": "n", "ँ": "n"}
_LAT = [("chh", "C"), ("kh", "k"), ("gh", "g"), ("ch", "C"), ("jh", "j"), ("th", "t"), ("dh", "d"), ("ph", "p"),
        ("bh", "b"), ("sh", "s"), ("ee", "i"), ("oo", "u"), ("ai", "i"), ("au", "o"), ("f", "p"), ("w", "v"),
        ("z", "j"), ("q", "k"), ("x", "ks"), ("ce", "se"), ("ci", "si"), ("cy", "sy"), ("c", "k"), ("a", "")]


def fold(s: str) -> str:
    return s.lower().replace("़", "").translate(str.maketrans("०१२३४५६७८९", "0123456789"))


def words(s: str) -> list[str]:
    return re.findall(r"[0-9a-zऀ-ॣ०-ॿ]+", fold(s))


def key(w: str) -> str:
    w = fold(w)
    if any("ऀ" <= ch <= "ॿ" for ch in w):
        out = "".join(_CONS.get(ch, _VOW.get(ch, ch if ch.isascii() else "")) for ch in w)
    else:                               # "C" is ch: a "c" left alone is a k ("coffee")
        out = w
        for a, b in _LAT:
            out = out.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", out)


def skeleton(k: str) -> str:
    """The consonants of a key: "password" and "पासवर्ड" differ only in their vowels."""
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[eiou]", "", k))


def query(q: str) -> list[str]:
    seen, out = set(), []
    for w in words(q):
        if w in STOP or len(w) < 2 or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out


def _match(qw: str, nw: str) -> float:
    if qw == nw:
        return 1.0
    kq, kn = key(qw), key(nw)
    if len(kq) >= 3 and kq == kn:
        return 0.9
    if min(len(qw), len(nw)) >= 4 and (qw.startswith(nw[:max(4, len(nw) - 2)]) or nw.startswith(qw[:max(4, len(qw) - 2)])):
        return 0.7
    sq, sn = skeleton(kq), skeleton(kn)
    if len(sq) >= 3 and sq == sn:
        return 0.8
    if min(len(kq), len(kn)) >= 3 and (kq.startswith(kn) or kn.startswith(kq)):
        return 0.6
    return 0.0


def score(qws: list[str], note: str) -> float:
    if not qws:
        return 0.0
    nws = words(note)
    return sum(max((_match(q, n) for n in nws), default=0.0) for q in qws) / len(qws)


def search(notes: list[dict], q: str, limit: int = 5) -> list[dict]:
    """notes: [{"text", "at"}] oldest first (as notes.json). Matching notes, best first, newer first on a tie."""
    qws = query(q)
    if not qws:
        return []
    scored = [(score(qws, n["text"]), n.get("at", i), n) for i, n in enumerate(notes)]
    hits = [x for x in scored if x[0] >= 0.5]
    hits.sort(key=lambda x: (-x[0], -x[1]))
    return [n for _, _, n in hits[:limit]]
