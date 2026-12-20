"""A Hindi question typed in English letters, written in Devanagari with the packs' own words: "gehu ki jad kaisi hoti hai" ->
"गेहूँ की जड़ कैसी होती है". Both sides are cut to the same rough sound (the vowel a and nasals dropped, e = i, o = u, sh = s, w = v), and among
words that sound alike the closest spelling wins, then the more frequent word. A word the packs do not have stays as it was typed. No model, no list
of words to keep: the vocabulary is the Hindi text of the packs and their answer bank. Kotlin twin: Hinglish.kt; keep both the same.
"""
import math
import re
import unicodedata
from collections import Counter

# Hindi question and joining words that are not English words; two of them, or one in a short line, make a question Hinglish.
MARKERS = set("""hai hain ka ki ke ko se mein me par pe aur kya kyu kyun kyo kyon kaise kaisa kaisi kaun kaunsa kaunsi kaunse kis kise kisne kisko
kisse kiska kiski kiske kab kahan kaha kitna kitni kitne hota hoti hote hua hui hue tha thi karta karti karte karna karne karo kiya kehte kahte kaha
sabse batao bataiye samjhao matlab wala wali nahi nahin ye yeh wo woh uska uski iska iski unka apna apni apne liye chahiye""".split()) - {"me", "par"}
FIXED = {"gaon": "गाँव", "kaunsa": "कौन सा", "kaunsi": "कौन सी", "kaunse": "कौन से"}
CONS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ", "k kh g gh n c c j jh n t th d dh n t th d dh n p f b bh m y r l v s s s h l".split()))
SIGN = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e"}
VOWEL = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o"}
DEVA = re.compile(r"[ऀ-ॣॱ-ॿ]+")
LATIN = re.compile(r"[A-Za-z]+")


def spell(w: str) -> str:
    """A Devanagari word in plain English letters, the last silent a left out."""
    w = unicodedata.normalize("NFC", w).translate({0x93C: None})
    w = "".join(unicodedata.normalize("NFD", c)[0] if "\u0958" <= c <= "\u095f" else c for c in w)
    out = ""
    for i, c in enumerate(w):
        if c in CONS:
            nxt = w[i + 1] if i + 1 < len(w) else ""
            out += CONS[c] + ("" if nxt in SIGN or nxt == "्" or not nxt else "a")
        else:
            out += SIGN.get(c) or VOWEL.get(c) or ("n" if c in "ंँ" else "")
    return out


def latin(w: str) -> str:
    """What a child typed, in the same letters as spell()."""
    w = w.lower()
    for a, b in (("chh", "c"), ("ch", "c"), ("ph", "f"), ("sh", "s"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("ee", "i"), ("oo", "u"), ("aa", "a")):
        w = w.replace(a, b)
    return w


def sound(w: str) -> str:
    """The rough sound of spell() or latin() text."""
    w = re.sub(r"(?<=[aeiou])[nm]$", "", w)
    w = re.sub(r"m(?=[bp])", "n", w)
    w = re.sub(r"(?<=i)y", "", w[:1] + w[1:].replace("a", ""))
    w = w.replace("e", "i").replace("o", "u")
    return re.sub(r"(.)\1+", r"\1", w)


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


class Hinglish:
    def __init__(self, hindi: list[str], english: list[str]):
        n = Counter(unicodedata.normalize("NFC", w) for t in hindi for w in DEVA.findall(t))
        self.by = {}
        for w, k in n.items():
            s = spell(w)
            if s:
                self.by.setdefault(sound(s), []).append((w, s, k))
        self.english = {w.lower() for t in english for w in LATIN.findall(t) if len(w) >= 4}

    def word(self, w: str) -> str:
        if w.lower() in FIXED:
            return FIXED[w.lower()]
        if w.lower() in self.english or (len(w) > 1 and w.isupper()):          # an English word of the packs; SI, HCF, MLA
            return w
        a = latin(w)
        c = self.by.get(sound(a))
        if not c:
            return w
        return min(c, key=lambda x: (distance(a, x[1]) - math.log10(x[2]), -x[2], x[0]))[0]

    def convert(self, q: str) -> str:
        return LATIN.sub(lambda m: self.word(m[0]), q)


def is_hinglish(q: str) -> bool:
    if DEVA.search(q):
        return False
    ws = [w.lower() for w in LATIN.findall(q)]
    n = sum(w in MARKERS for w in ws)
    return n >= 2 or (n == 1 and len(ws) <= 4)
