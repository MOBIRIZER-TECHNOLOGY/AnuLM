"""Memory of contacts, facts and past chats (memory audit 2026-12-15; Pawan said start, 2026-12-15).

Everything stays on the phone: the app has no internet permission. The phone's own contacts are read
only, and only after the person allows it. The same rules are in the app (Memory.kt); tests/test_memory.py
and MemoryTest.kt check the same cases.

- save_contact {name, number}: "remember Ravi's number is 98765 43210", "रवि का नंबर 9876543210 सेव करो",
  "mummy ka number 98... yaad rakho", "save 9876543210 as Ravi". Kept in the app's own people.json;
  "call Ravi" then finds the number (Memory.kt: saved people first, then the phone's contacts).
- a fact: "remember that the gas was refilled on the 10th", "याद रखना कि चाबी अलमारी में है" -> add_note with
  the fact; notes search (notes_search.py) finds it later.
- search_chats {query}: "what did I ask about the PAN card last time", "पिछली बातचीत में बिजली बिल ढूँढो",
  "pehle maine gas ke baare mein kya pucha tha" -> the past questions that match, with their date.
"""
from __future__ import annotations

import re

import notes_search as NS

NUM = r"(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}"

# A name and a number to keep: the word "number", a phone number and a word that says keep it.
SAVE_CONTACT = (r"^(?=.*(?:\bnumber\b|नंबर|\bno\.?\s))(?=.*" + NUM + r")"
                r"(?=.*(?:\b(?:remember|save|store)\b|सेव|सहेज|याद\s*(?:रख|कर)|\byaad\s*(?:rakh|kar)))"
                r"|\bsave\s+" + NUM + r"\s+as\s+\w+")
# A fact to keep ("remember that …"); not "remind me" (a reminder) and not a number (save_contact).
REMEMBER = (r"\bremember\s+(that|this)\b|\bremember\s*:|\bkeep\s+in\s+mind\s+(that\b)?"
            r"|याद\s*(रखना|रखो|रख\s*लो|रख\s*लेना|रखें)|\byaad\s*(rakhna|rakho|rakh\s*lo|rakh\s*lena|rakhen)\b")
# A search of past chats.
CHATS = (r"\bwhat\s+did\s+(i|we)\s+(ask|say|talk|discuss)\w*|\b(did|have)\s+we\s+(talk|discuss|spoke|spoken|talked)\w*"
         r"|\b(find|search|show)\b.*\b(chats?|conversations?)\b|\blast\s+time\s+(i|we)\s+(asked|talked|discussed)\b"
         r"|पिछली\s+(बार|बातचीत|चैट)|पुरानी\s+(चैट|बातचीत)|पहले\s.*(पूछा|बात\s+की)\s+थ"
         r"|\bpichh?li\s+(baar|bar|baatcheet|batcheet|chat)\b|\bpurani\s+(chat|baatcheet|batcheet)\b"
         r"|\bpehle\b.*\b(pucha|poocha|puchha|puchhaa|baat\s+ki)\s+th")

# Words around a name or a fact that are not part of it.
NAME_STOP = set("""remember save store please the my that this is a an and number phone mobile no as of to in
yaad rakho rakhna rakh lo karo kar do lo mera meri mere ka ki ke hai please zara anulm
याद रखो रखना रख लो करो कर दो सेव मेरा मेरी मेरे का की के है नंबर फोन मोबाइल कृपया जरा अनुलम""".split())
CHAT_STOP = NS.STOP | set("""ask asked say said talk talked discuss discussed spoke spoken chat chats conversation
conversations previous past old last time earlier before we us you
पिछली बार बातचीत पूछा बात की पहले पुरानी चैट था थी थे
pichhli pichli baar bar baatcheet batcheet pucha poocha puchha baat ki pehle purani chat tha thi""".split())


def fold(s: str) -> str:
    return NS.fold(s)


def digits(s: str) -> str:
    return re.sub(r"[\s-]", "", s)


def contact_args(q: str) -> dict:
    """{name, number} of a save_contact request ('' where not found)."""
    f = fold(q)
    m = re.search(NUM, f)
    number = digits(m.group(0)) if m else ""
    name = ""
    for pat in (r"\bsave\s+" + NUM + r"\s+as\s+(.+)$",
                r"(\S+(?:\s+\S+)?)'s\s+(?:phone\s+|mobile\s+)?(?:number|no\b)",
                r"(\S+(?:\s+\S+)?)\s+(?:का|ka|ki|की)\s+(?:मोबाइल\s+|फोन\s+|mobile\s+|phone\s+)?(?:नंबर|number)",
                r"\b(?:number|no\.?)\s+of\s+(\S+(?:\s+\S+)?)"):
        mm = re.search(pat, f)
        if mm:
            words = [w for w in re.findall(r"[\wऀ-ॿ]+", mm.group(1)) if w not in NAME_STOP and not w.isdigit()]
            name = " ".join(words[-2:]) if pat.startswith(r"(\S+") else " ".join(words[:2])
            if name:
                break
    # The name as the person wrote it (their capitals), from the original message.
    if name:
        k = q.lower().find(name)
        if k >= 0:
            name = q[k:k + len(name)]
    return {"name": name, "number": number}


def remember_text(q: str) -> str:
    """The fact of 'remember that X' / 'याद रखना कि X' / 'X yaad rakhna'."""
    m = re.search(REMEMBER, q, re.I)
    if not m:
        return ""
    after = re.sub(r"^\s*(?:that|कि|ki)\b\s*|^\s*कि\s*", "", q[m.end():], flags=re.I).strip(" :,.!-")
    before = re.sub(r"\b(?:please|zara|anulm)\b|कृपया|जरा|ज़रा", "", q[:m.start()], flags=re.I).strip(" :,.!-")
    before = re.sub(r"\s*(?:ye|yeh|यह|ये)\s*$", "", before).strip(" :,.!-")
    return after or before


def chat_query(q: str) -> list[str]:
    seen, out = set(), []
    for w in NS.words(q):
        if w in CHAT_STOP or len(w) < 2 or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out


def search_chats(chats: list[dict], q: str, limit: int = 5) -> list[dict]:
    """chats: [{"updated", "messages": [{"user", "text"}]}]. The past questions that match q, best first, newer
    first on a tie: [{"at", "question", "answer"}]. The question being asked now is left out."""
    qws = chat_query(q)
    now = fold(q).strip()
    hits = []
    for c in chats:
        ms = c.get("messages", [])
        for i, m in enumerate(ms):
            if not m.get("user") or fold(m.get("text", "")).strip() == now:
                continue
            ans = next((x.get("text", "") for x in ms[i + 1:i + 2] if not x.get("user")), "")
            s = NS.score(qws, m["text"] + " " + ans) if qws else 1.0
            if s >= 0.5:
                hits.append((s, c.get("updated", 0), {"at": c.get("updated", 0), "question": m["text"], "answer": ans}))
    hits.sort(key=lambda x: (-x[0], -x[1]))
    return [h for _, _, h in hits[:limit]]


# Family words: each spelling to one word, so "मम्मी" finds a contact saved as "Mummy" or "Maa".
FAMILY = {w: k for k, ws in {
    "mother": "mummy mumma mummi mom mommy maa ma mother mata mataji amma ammi मम्मी मम्मा माँ मां माता माताजी अम्मा अम्मी",
    "father": "papa pappa dad daddy father pita pitaji abba baba पापा पिता पिताजी अब्बा बाबा",
    "brother": "bhai bhaiya bhaiyya brother bro भाई भैया",
    "sister": "didi di sister behen bahen behan दीदी बहन",
    "wife": "wife patni biwi पत्नी बीवी",
    "husband": "husband pati पति",
    "grandmother": "dadi nani grandma दादी नानी",
    "grandfather": "dada nana grandpa दादा नाना",
}.items() for w in ws.split()}


def _canon(ws: list[str]) -> list[str]:
    return [FAMILY.get(w, w) for w in ws]


def match_contacts(people: list[dict], name: str, limit: int = 3) -> list[dict]:
    """people: [{"name", "number"}] (saved ones, then the phone's). Those whose name matches, best first:
    the whole name, a word of it ("Ravi" ~ "Ravi Kumar"), by spelling key ("रवि" ~ "Ravi"), family words
    as one ("मम्मी" ~ "Maa")."""
    qws = _canon([w for w in NS.words(name) if w not in NAME_STOP])
    if not qws:
        return []
    scored = []
    for i, p in enumerate(people):
        pws = _canon(NS.words(p["name"]))
        s = NS.score(qws, " ".join(pws))
        if s >= 0.85:
            exact = pws == qws
            scored.append((s + (0.1 if exact else 0.0), -i, p))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [p for _, _, p in scored[:limit]]
