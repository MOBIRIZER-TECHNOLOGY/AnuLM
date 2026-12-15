"""Extra composed training traces aimed at v3's misses (AGENT_DISTILL_PLAN.md, round 4 data), no model.

v3 scores 74.6% on the fresh seed-41 traces and 79.1% on the 292 test traces. Its misses
(logs/agent_distill/v6_miss_analysis.py) and the coverage of v3's training file
(logs/agent_distill/v6_coverage.py) showed where reviewed wording can still add traces:

- Hinglish two-action pairs are thin (3-9 traces for most pairs with call, alarm, timer or reminder)
  because toolcall_data.T has one or two training templates per Hinglish tool. compose_traces.py never
  used toolcall_data.T_EXTRA, the training-only templates added on 2026-12-11 (English countdowns, Hindi
  उल्टी गिनती / काउंटडाउन, 40+ Hinglish ones; in toolcall_train.jsonl and in v3's one-step traces, but
  not in the released single-step model, whose round-2 retrain was not kept). This script uses them,
  minus those that reword a held-out template or are ungrammatical once filled (pools()).
- Two-action misses are the second command done first, one action dropped, and timer read as alarm
  ("count down"): more two-action traces, weighted toward the pairs v3 saw least and the pairs it missed.
- Answer-copy: more "calculate, then send / note" traces with the training REF templates, with the
  Hinglish calculator sentences of T_EXTRA ("{a} guna {b} kitna hai", "{b} ka {a} percent kitna hoga")
  as new {calc} fillers, and English "save the answer in my notes" (the only reviewed add_note REF that
  is not held out).

Wording: toolcall_data.T (training templates only, never i % 5 == 4), toolcall_data.T_EXTRA (training-only;
see pools() for the ones left out), compose_traces.CONNECT without its held-out last word,
compose_traces.REF without REF_HELD, the politeness words of toolcall_data.POLITE (polite()). Every trace
goes through compose_traces._emit (spans, the phone's parsers, check()), then the phone's constrained
decoder must be able to write every answer (as reword_traces.undecodable), then merge_train.merge against
every test and fresh set (exact message), then Near (near-duplicates of a test or fresh message, numbers
and contacts masked), flaw() (times and durations the phone reads wrongly, mixed digits), dup_key()
(the same request as a v3 or earlier extra trace) and MAX_FRAME (balance). v6 = v3 minus its traces that
Near, stale(), flaw() or dup_key() reject, plus the extra traces. Review of 2026-12-15: logs/agent_distill/v6_review.md
(a copy is mobile/agent/distill/REVIEW_v6.md).

    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 mobile/agent/distill/compose_extra_v6.py
        -> data/omni/multistep_train_extra_v6_s61.jsonl (the extra traces alone)
           data/omni/multistep_train_v6.jsonl (v3 + extra)
           logs/agent_distill/v6_data.md (stats)
"""
from __future__ import annotations

import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import agent as A               # noqa: E402,F401
import compose_traces as C      # noqa: E402
import merge_train as MT        # noqa: E402
import toolcall_data as TD      # noqa: E402
from multistep import parse as MT_parse   # noqa: E402

try:                            # the phone's grammar; needs torch (CPU is enough, no model is loaded)
    from anulm.inference import toolcall_decode as D   # noqa: E402
except ImportError:             # pragma: no cover
    D = None

SEED = 61
DATA = ROOT / "data" / "omni"
LANGS = ("en", "hi", "hinglish")
TAG = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}

# traces to try per language (before dedup and decontamination); Hindi and Hinglish weighted up
N_TWO = {"en": 1000, "hi": 1400, "hinglish": 1500}
# answer-copy: (lang, REF index) -> tries. REF 3 is English add_note; REF_HELD (4, 7, 10) never used.
N_REF = {("en", 0): 80, ("en", 1): 80, ("en", 2): 80, ("en", 3): 450,
         ("hi", 5): 220, ("hi", 6): 220, ("hinglish", 8): 300, ("hinglish", 9): 300}
# pairs in v3's logged misses (test + fresh), weighted up
MISSED = {("set_timer", "set_alarm"), ("set_timer", "call"), ("set_timer", "set_reminder"), ("set_timer", "send_sms"),
          ("call", "set_reminder"), ("call", "send_sms"), ("call", "flashlight"), ("call", "set_timer"),
          ("flashlight", "call"), ("flashlight", "add_note"), ("flashlight", "set_alarm"), ("flashlight", "set_reminder"),
          ("flashlight", "send_sms"), ("flashlight", "volume"), ("volume", "flashlight"), ("volume", "send_sms"),
          ("volume", "set_reminder"), ("volume", "set_alarm"), ("volume", "add_note"), ("set_alarm", "call")}
NEAR = 0.90
# at most this many traces of one message frame (mask(): numbers and contacts masked, politeness and joining
# words dropped) in v6 = v3 + extra: Hindi answer-copy has one training calculator sentence, so its two
# frames were 191 + 193 extra traces (+ 83 + 87 in v3), ~12% of the Hindi extra each (review 2026-12-15)
MAX_FRAME = 150


# ------------------------------------------------------------------ templates (reviewed, training side only)
# Review 2026-12-15. T_EXTRA templates left out:
# - near_held(): a T_EXTRA template that rewords a held-out (test-only) template of the same language and
#   tool. Its words (slots and function words dropped, first three letters) are a superset of the held-out
#   template's, or their Jaccard overlap is >= 0.6. This leaves out x2, x4, x5 ("counting down {dur}",
#   ~ held "Count down {dur}"), x14 ("alarm lagao {date} {time} ka" ~ held "{date} {time} ka alarm laga do"),
#   x16 ("timer lagao {dur} ka" ~ held "{dur} ka timer laga do"), x17 and x19 ("... yaad dila dena" ~ held
#   "{date} {time} {rtext} yaad dilana").
# - BAD_GRAMMAR: x18 "{date} {rtext} ka reminder laga do" fills the infinitive ("dawai lena ka reminder"),
#   which is ungrammatical (it needs the oblique form "lene ka", as t30 does with {rtext_obl}).
BAD_GRAMMAR = {"x18"}
# A template that starts with its own clause reads wrongly after a joining word ("... and it's too dark,
# turn on the phone light"; "... और फिर अंधेरा है, टॉर्च ऑन करो"): first command only.
FIRST_ONLY = {"t71", "t75"}
_STOP = set("please can you could the a an my me to for of on at and ko ka ki ke pe par mein को का की के पर में "
            "मुझे mujhe".split())


def _stems(t: str) -> set[str]:
    t = re.sub(r"\{[^}]+\}", " ", t.casefold()).replace("\u093c", "")
    return {w[:3] for w in re.findall(r"\w+", t) if w not in _STOP}


def near_held(lang: str, tool: str, tmpl: str) -> str | None:
    """The held-out template (t<i>) of the same language and tool that tmpl rewords, else None."""
    a = _stems(tmpl)
    for i, (lg, tl, tm, _) in enumerate(TD.T):
        if C.held(i) and lg == lang and tl == tool:
            b = _stems(tm)
            if (len(b) >= 2 and b <= a) or (a | b and len(a & b) / len(a | b) >= 0.6):
                return f"t{i}"
    return None


def pools(lang: str) -> dict[str, list[tuple[str, str, dict]]]:
    """{tool: [(tag, template, argmap)]}: toolcall_data.T minus held-out templates, plus T_EXTRA minus the
    templates that reword a held-out one or are ungrammatical once filled."""
    out: dict[str, list] = defaultdict(list)
    tools = C.FIRST_OK | C.SECOND_OK
    for i, (lg, tool, tmpl, am) in enumerate(TD.T):
        if lg == lang and tool in tools and not C.held(i):
            out[tool].append((f"t{i}", tmpl, am))
    for i, (lg, tool, tmpl, am) in enumerate(TD.T_EXTRA):
        if lg == lang and tool in tools and f"x{i}" not in BAD_GRAMMAR and near_held(lg, tool, tmpl) is None:
            out[tool].append((f"x{i}", tmpl, am))
    return out


def v3_pairs(rows: list[dict]) -> Counter:
    by = defaultdict(list)
    for r in rows:
        by[r["message"]].append(r)
    c = Counter()
    for st in by.values():
        calls = [r["tool"] for r in sorted(st, key=lambda r: r["step"]) if r["answer"] != "done"]
        if len(calls) == 2 and calls[0] != "calculator":
            c[(calls[0], calls[1], st[0]["lang"])] += 1
    return c


# ------------------------------------------------------------------ politeness (review 2026-12-15)
# compose_traces.polite put "can you" / "could you" / "please" before any first command, so a bare
# calculator phrase or a noun-first command got one ("could you 40 plus 2400, then ...", "can you torch off
# and ...", "please it's too dark, ..."), a template's own "Can you" got a second ("could you can you call
# the police"), and "please" could open and close the same message. Same words and the same random draws;
# only those additions are taken back.
EN_VERBS = set("set wake start put call ring make turn switch mute text send message remind add save begin run "
               "do dial lower sms".split())
EN_ASK = re.compile(r"^(?:please |can you |could you |will you )+", re.I)
EN_VOC = re.compile(r"^(?:hey anulm |anulm )", re.I)
PLEASE = {"en": " please", "hi": " प्लीज़", "hinglish": " please"}
PLEASE_PRE = {"en": "please ", "hi": "कृपया ", "hinglish": "please "}


def polite(base: str, lang: str, rnd, last_tool: str) -> str:
    out = C.polite(base, lang, rnd, last_tool)
    k = out.casefold().find(base.casefold())
    if k < 0:                                          # polite() dropped a repeated prefix: nothing added
        return out
    pre, body, suf = out[:k], out[k:k + len(base)], out[k + len(base):]
    if lang == "en":
        voc = EN_VOC.match(pre)
        voc = voc.group(0) if voc else ""
        ask = pre[len(voc):]
        first = re.match(r"[\w']+", body)
        first = first.group(0).casefold() if first else ""
        if ask and (first not in EN_VERBS or EN_ASK.match(body)):
            pre = voc                                  # no "can you" before "40 plus …", "torch off", "Can you …"
    if lang == "hi" and pre in ("ज़रा ", "कृपया ") and body.startswith("अंधेरा है"):
        pre = ""                                       # no "कृपया अंधेरा है, …": the clause is not a request
    if suf and suf == PLEASE[lang] and (PLEASE_PRE[lang].strip() in (pre + body).casefold()):
        suf = ""                                       # one "please" is enough
    return pre + body + suf


# ------------------------------------------------------------------ composing
def compose_v6(seed: int, cover: Counter, seen: set[str]) -> tuple[list[dict], Counter]:
    rnd = random.Random(seed)
    train, test, stats = [], [], Counter()
    for lang in LANGS:
        P = pools(lang)
        conns = C.CONNECT[lang][:-1]                  # the last joining word is test-only
        firsts = sorted(t for t in C.FIRST_OK if t in P and t != "calculator")
        seconds = sorted(t for t in C.SECOND_OK if t in P)
        pairs = [(a, b) for a in firsts for b in seconds
                 if a != b and not any({a, b} <= c for c in C.CLASH)]
        w = [(1.5 if (a, b) in MISSED else 1.0) / (1 + cover[(a, b, TAG[lang])]) ** 0.5 for a, b in pairs]
        for _ in range(N_TWO[lang]):
            t1, t2 = rnd.choices(pairs, weights=w)[0]
            g1, tm1, am1 = rnd.choice(P[t1])
            g2, tm2, am2 = rnd.choice([x for x in P[t2] if x[0] not in FIRST_ONLY])
            ci = rnd.randrange(len(conns))
            a, args1, _ = C.fill(rnd, lang, tm1, am1)
            b, args2, _ = C.fill(rnd, lang, tm2, am2)
            msg = polite(C.join(a, b, conns[ci], lang), lang, rnd, t2)
            stats["pairs tried"] += 1
            C._emit(msg, [(t1, args1), (t2, args2)], lang, f"pair-{g1}-{g2}-c{ci}|v6s{seed}", False,
                    train, test, seen, stats)
        calc = P.get("calculator", [])
        for (lg, j), n in N_REF.items():
            if lg != lang:
                continue
            assert j not in C.REF_HELD and C.REF[j][0] == lang
            _, t2, rt = C.REF[j]
            for _ in range(n):
                g1, tm1, am1 = rnd.choice(calc)
                calc_s, _, _ = C.fill(rnd, lang, tm1, am1)
                v = TD.fill(rnd, lang, rt)
                msg = polite(rt.format(calc=calc_s.rstrip("?"), contact=v["contact"]), lang, rnd, "calculator")
                args2 = {"contact": v["contact"], "text": "{result}"} if t2 == "send_sms" else {"text": "{result}"}
                stats["ref tried"] += 1
                C._emit(msg, [("calculator", {}), (t2, args2)], lang, f"ref{j}-{g1}|v6s{seed}", False,
                        train, test, seen, stats)
    assert not test
    return train, stats


# ------------------------------------------------------------------ checks
def undecodable(rows: list[dict]) -> bool:
    """As reword_traces.undecodable: some answer the phone's constrained decoder could not write."""
    msg = rows[0]["message"].encode()
    for r in rows:
        res = [v.encode() for v in D.result_values(r["question"])]
        if D.state((" " + r["answer"]).encode(), msg, res) != "done":
            return True
    return False


PUNCT = re.compile(r"[.,!?;:'\"।()\-]+")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", PUNCT.sub(" ", s.casefold())).strip()


# ---- the near-duplicate rule (review of 2026-12-15: normalised-equal or difflib >= 0.90 caught only 15
# of 50 test messages with " please" appended). Messages are compared after dropping the words that do
# not change what is asked (politeness, the assistant's name, joining words, articles) and with every
# number and every contact masked, by four tests: masked text equal, masked token multiset of one
# inside the other's (at most two tokens and 20% left over), token-set Jaccard >= JACCARD, difflib on the
# masked text >= NEAR (as before, now on the masked text).
FILLER = set("""please pls plz kindly can could will would you hey anulm now quickly just and then also
the a an zara na abhi aur phir saath ज़रा जरा कृपया अनुलम प्लीज़ प्लीज ना अभी और फिर साथ""".split())
NUM_WORDS = set(TD.EN_DIGITS + TD.HI_DIGITS + TD.EN_WORD + list(TD.EN_TENS_W.values()) + list(TD.HI_WORD.values())
                + "ek do teen char paanch chhe saat aath nau das".split())
CONTACTS = sorted({w.casefold() for lg in TD.NAMES for w in TD.NAMES[lg] + TD.RELATIONS[lg] + TD.HELP[lg]},
                  key=len, reverse=True)
CONTACT_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(c) for c in CONTACTS) + r")(?!\w)")
JACCARD = 0.85


def mask(s: str) -> list[str]:
    """Tokens of the message with fillers dropped, numbers -> <n>, contacts -> <c>, nukta folded."""
    s = s.casefold().replace("\u093c", "")                       # ज़ -> ज, फ़ -> फ
    s = s.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    s = CONTACT_RE.sub(" ccontactt ", s.replace("\u093c", ""))
    s = re.sub(r"\+?\d+(?:[:.]\d+)*", " 0 ", s)
    out = []
    for w in norm(s).split():
        if w in FILLER:
            continue
        w = "<c>" if w == "ccontactt" else "<n>" if w == "0" or w in NUM_WORDS else w
        if w == "<n>" and out and out[-1] == "<n>":               # "nine eight seven ..." is one number
            continue
        out.append(w)
    return out


class Near:
    """Near-duplicates of a fixed set of messages (see mask() for the four tests)."""

    def __init__(self, messages):
        self.keys = {}
        for m in messages:
            self.keys.setdefault(" ".join(mask(m)), m)
        self.items = [(k, Counter(k.split())) for k in sorted(self.keys)]

    def hit(self, m: str) -> tuple[str, str] | None:
        """(test, which test) for the first held-out message m is too close to, else None."""
        toks = mask(m)
        k = " ".join(toks)
        if k in self.keys:
            return "masked-equal", self.keys[k]
        c = Counter(toks)
        sm = difflib.SequenceMatcher(autojunk=False)
        sm.set_seq2(k)
        for o, oc in self.items:
            n, no = sum(c.values()), sum(oc.values())
            if not n or not no:
                continue
            small, big = (c, oc) if n <= no else (oc, c)
            if sum((small - big).values()) == 0 and abs(n - no) <= 2 and min(n, no) >= max(3, 0.8 * max(n, no)):
                return "contained", self.keys[o]
            inter = len(c.keys() & oc.keys())
            if inter / len(c.keys() | oc.keys()) >= JACCARD:
                return "jaccard", self.keys[o]
            if min(len(o), len(k)) < NEAR * max(len(o), len(k)):
                continue
            sm.set_seq1(o)
            if sm.real_quick_ratio() >= NEAR and sm.quick_ratio() >= NEAR and sm.ratio() >= NEAR:
                return "difflib", self.keys[o]
        return None


# ---- what the review found in filled templates (2026-12-15); a trace with any of these is dropped
DAYPART = [("morning", re.compile(r"\bsubah\b|\bmorning\b|सुबह", re.I), range(4, 12)),
           ("noon", re.compile(r"\bdopahar\b|\bafternoon\b|दोपहर", re.I), range(12, 17)),
           ("evening", re.compile(r"\bshaam\b|\bevening\b|शाम", re.I), range(15, 22)),
           ("night", re.compile(r"\braat\b|रात", re.I), [*range(0, 4), *range(19, 24)]),
           ("tonight", re.compile(r"\btonight\b", re.I), [0, *range(18, 24)])]
# the word-list durations with a fixed value: the phone reads "one and a half hours" as 1800 s (find_seconds)
FIXED_SECONDS = {"half an hour": 1800, "an hour": 3600, "one and a half hours": 5400, "a minute": 60,
                 "1 hour 30 minutes": 5400, "आधे घंटे": 1800, "डेढ़ घंटे": 5400, "ढाई घंटे": 9000, "एक घंटे": 3600,
                 "aadhe ghante": 1800, "ek ghante": 3600, "dedh ghante": 5400}
AM = re.compile(r"(?<!\w)a\.? ?m\b\.?", re.I)
PM = re.compile(r"(?<!\w)p\.? ?m\b\.?", re.I)


def flaw(st: list[dict]) -> str | None:
    """Why a composed trace is not clean, or None.
    - a Hindi message with both Devanagari and ASCII digits ("५ मिनट … 75822 …"): speech writes one kind;
    - a time whose day-part words contradict each other or the phone's reading of it: two day-parts
      ("subah dopahar 7 baje" from x11 `subah {time} jaga dena`, "आज रात शाम 7 बजे" from a date and a time,
      "six am tonight"), or the hour the phone reads is outside the day-part ("दोपहर 9 बजे" -> 21:00,
      "5:00 tonight" -> 05:00). toolcall_data.a_time no longer makes such times itself (2026-12-15), so
      this now catches a template's or date's day-part meeting the time's, and the older v3 traces. A bare
      hour ("4 o'clock", "चार बजे") is read as morning: a known open item, not filtered;
    - a timer the phone reads wrongly (find_seconds read "one and a half hours" as 1800 s until 2026-12-15;
      fixed in agent.py and Agent.kt, so this now only catches older v3 traces)."""
    msg = st[0]["message"]
    if st[0]["lang"] == "hi" and re.search(r"[०-९]", msg) and re.search(r"[0-9]", msg):
        return "Hindi message mixes Devanagari and ASCII digits"
    for r in st:
        if r["tool"] == "set_timer":
            d = (MT_parse(r["answer"]) or ("", {}))[1].get("duration", "").casefold()
            want = FIXED_SECONDS.get(d)
            if want is not None and C.run("set_timer", {"duration": d}, msg) != f"timer {want} s":
                return "timer: the phone reads a fixed duration wrongly"
        if r["tool"] not in ("set_alarm", "set_reminder"):
            continue
        p = MT_parse(r["answer"])
        t = (p or ("", {}))[1].get("time")
        if not t:
            continue
        nxt = next(x for x in st if x["step"] == r["step"] + 1)
        res = re.search(r"नतीजा %d: \w+ = .*?(\d\d):\d\d" % r["step"], nxt["question"])
        if not res:
            continue
        h = int(res.group(1))
        i = msg.find(t)
        ctx = msg[max(0, i - 7):i] + " " + t + " " + (p[1].get("date") or "")
        parts = [(n, ok) for n, rx, ok in DAYPART if rx.search(ctx)]
        am, pm = bool(AM.search(t)), bool(PM.search(t))
        if len(parts) > 1 or (am and pm):
            return "time: two day-parts"
        date = p[1].get("date") or ""
        if any(rx.search(date) and rx.search(t) for _, rx, _ in DAYPART):
            return "time: the date and the time say the same day-part"      # "आज रात रात 9 बजे"
        if parts and h not in parts[0][1]:
            return f"time: phone reads a {parts[0][0]} word outside its hours"
        if (am and (h >= 12 or parts)) or (pm and (h < 12 or (parts and parts[0][0] == "morning"))):
            return "time: am/pm contradicts the hour or day-part"
    return None


def stale(st: list[dict]) -> bool:
    """A trace whose result lines are not what the phone's parsers write today (v3 has a few "168." from
    before the trailing-dot fix, AGENT_DISTILL_PLAN.md Phase 6), or whose answers the decoder cannot write."""
    st = sorted(st, key=lambda r: r["step"])
    msg, lines = st[0]["message"], []
    for k, r in enumerate(st):
        if r["question"] != "\n".join([TD.TOOL_Q.format(t=msg)] + lines):
            return True
        if r["answer"] == "done":
            break
        p = MT_parse(r["answer"])
        res = None if p is None else C.run(p[0], p[1], msg)
        if res is None:
            return True
        lines.append(C.RESULT.format(i=k + 1, tool=p[0], value=res))
    return undecodable(st)


def dup_key(m: str) -> str:
    """Duplicate key: mask() without masking numbers or contacts (same request, other politeness/joining)."""
    s = m.casefold().replace("\u093c", "").translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return " ".join(w for w in norm(s).split() if w not in FILLER)


def by_trace(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["message"]].append(r)
    return by


def kind(steps):
    calls = [s["tool"] for s in steps if s["answer"] != "done"]
    return "one-step" if len(calls) == 1 else "answer-copy" if calls[0] == "calculator" else "two-action"


def main():
    if D is None:
        sys.exit("needs torch for the decoder check (CPU only): run with the training Python, CUDA_VISIBLE_DEVICES=")
    v3 = MT.read("multistep_train_v3")
    # every test and fresh set, also the test rewordings dropped in their review (still test-side)
    names = sorted(p.stem for p in DATA.glob("multistep*.jsonl")
                   if ("test" in p.stem or "fresh" in p.stem) and ".log" not in p.stem)
    held_msgs = {r["message"] for name in names for r in MT.read(name)}
    # the multi-query eval sets (eval_multiquery.py) are built from the same reviewed training templates on
    # purpose (they mark near_train themselves): their messages are kept out exactly, not by Near
    mq = sorted(p.stem for p in DATA.glob("multiquery_eval_*.jsonl"))
    eval_msgs = held_msgs | {r["message"] for name in mq for r in MT.read(name)}
    v3_msgs = {r["message"] for r in v3}

    seen = set(v3_msgs)                                   # _emit skips anything already in v3
    extra, stats = compose_v6(SEED, v3_pairs(v3), seen)

    # 1. the phone's grammar
    keep, dec = [], Counter()
    for msg, st in by_trace(extra).items():
        if undecodable(st):
            dec["skip undecodable"] += 1
            continue
        keep.extend(st)
    # 2. merge_train's exact checks against test and fresh sets (and broken traces)
    clean, mstats = MT.merge([keep], eval_msgs)
    # 3. near duplicates of a test or fresh message; 4. what the review found; 5. duplicates of v3 or of
    # an earlier extra trace once politeness and joining words are dropped
    near = Near(held_msgs)
    # the v3 part of v6 gets the same checks (multistep_train_v3.jsonl itself is not changed): near-duplicates
    # of a test or fresh message, stale() results or undecodable answers, flaw(), and the same request twice
    # (the first one in v3's order is kept)
    v3_near = {m: near.hit(m) for m in sorted(v3_msgs)}
    v3_near = {m: h for m, h in v3_near.items() if h is not None}
    v3_stale, v3_flaws, v3_dups, dkeys, v3_out = set(), Counter(), 0, set(), set()
    for m, st in by_trace(v3).items():
        st = sorted(st, key=lambda r: r["step"])
        if m in v3_near:
            continue
        if stale(st):
            v3_stale.add(m)
            continue
        f = flaw(st)
        if f is not None:
            v3_flaws[f] += 1
            v3_out.add(m)
            continue
        k = dup_key(m)
        if k in dkeys:
            v3_dups += 1
            v3_out.add(m)
            continue
        dkeys.add(k)
    v3_kept = [r for r in v3 if r["message"] not in v3_near and r["message"] not in v3_stale
               and r["message"] not in v3_out]
    final, near_hits, flaws, dups = [], [], Counter(), 0
    for msg, st in by_trace(clean).items():
        h = near.hit(msg)
        if h is not None:
            near_hits.append((msg, h))
            continue
        f = flaw(st)
        if f is not None:
            flaws[f] += 1
            continue
        k = dup_key(msg)
        if k in dkeys:
            dups += 1
            continue
        dkeys.add(k)
        final.extend(st)
    # every row re-checked as compose_traces does
    assert all(not C.check(r) for r in final)
    # 6. balance: no message frame over MAX_FRAME traces in v6
    frames = Counter((st[0]["lang"], " ".join(mask(m))) for m, st in by_trace(v3_kept).items())
    capped, over = [], 0
    for msg, st in by_trace(final).items():
        k = (st[0]["lang"], " ".join(mask(msg)))
        if frames[k] >= MAX_FRAME:
            over += 1
            continue
        frames[k] += 1
        capped.extend(st)
    final = capped
    v6, v6stats = MT.merge([v3_kept, final], eval_msgs)

    out_extra = DATA / f"multistep_train_extra_v6_s{SEED}.jsonl"
    out_v6 = DATA / "multistep_train_v6.jsonl"
    for path, rows in ((out_extra, final), (out_v6, v6)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


    def table(rows):
        c = Counter()
        for st in by_trace(rows).values():
            c[(kind(st), st[0]["lang"])] += 1
        return c

    def pairs_of(rows):
        c = Counter()
        for st in by_trace(rows).values():
            calls = [s["tool"] for s in sorted(st, key=lambda r: r["step"]) if s["answer"] != "done"]
            if len(calls) == 2:
                c[(f"{calls[0]}->{calls[1]}", st[0]["lang"])] += 1
        return c

    tx, t3, t6 = table(final), table(v3), table(v6)
    px, p3 = pairs_of(final), pairs_of(v3)
    tmpl = Counter()
    for st in by_trace(final).values():
        for g in re.findall(r"(?<=-)([tx]\d+)", st[0]["src"].split("|")[0]):
            tmpl[("T_EXTRA" if g[0] == "x" else "T", st[0]["lang"])] += 1

    L = ["# v6 training data: v3 + extra composed traces (compose_extra_v6.py, seed %d)" % SEED, "",
         "Written by `mobile/agent/distill/compose_extra_v6.py`. No model, CPU only. Reviewed 2026-12-15 "
         "(`logs/agent_distill/v6_review.md`, copy in `mobile/agent/distill/REVIEW_v6.md`).", "",
         "## Files", "",
         f"- `{out_extra.relative_to(ROOT).as_posix()}`: {len(by_trace(final))} extra traces, {len(final)} rows",
         f"- `{out_v6.relative_to(ROOT).as_posix()}`: {len(by_trace(v6))} traces, {len(v6)} rows "
         f"(v3: {len(by_trace(v3))} traces, {len(v3)} rows)", "",
         "## Composing (compose_traces._emit: spans, the phone's parsers, check())", ""]
    L += [f"- {k}: {v}" for k, v in sorted(stats.items())]
    L += ["", "## Filters after composing", "",
          f"- phone's constrained decoder cannot write an answer: {dec['skip undecodable']}",
          f"- merge_train against test + fresh sets ({', '.join(names)}) and, exact message only, {', '.join(mq)}: "
          f"{dict(mstats)}",
          f"- near-duplicate of a test or fresh message (Near: masked equal / contained / Jaccard >= {JACCARD} / "
          f"difflib >= {NEAR}): {len(near_hits)} {dict(Counter(h[0] for _, h in near_hits))}",
          f"- review flaws: {dict(flaws)}",
          f"- duplicate of v3 or of an earlier extra trace without politeness and joining words: {dups}",
          f"- over {MAX_FRAME} traces of one message frame in v3 + extra: {over}",
          f"- every kept row passes compose_traces.check(): yes ({len(final)} rows)",
          f"- final merge v3 + extra: {dict(v6stats)}",
          f"- v3 traces that are near-duplicates of a test/fresh message by the same rule, left out of v6: {len(v3_near)} "
          f"{dict(Counter(h[0] for h in v3_near.values()))} (multistep_train_v3.jsonl itself unchanged)",
          f"- v3 traces whose result lines differ from the phone's parsers today or that the decoder cannot write, "
          f"left out of v6: {len(v3_stale)}",
          f"- v3 traces with a review flaw, left out of v6: {sum(v3_flaws.values())} {dict(v3_flaws)}",
          f"- v3 traces that repeat an earlier v3 request without politeness and joining words, left out of v6: {v3_dups}",
          f"- v3 traces kept in v6: {len(by_trace(v3_kept))} of {len(v3_msgs)}", ""]
    if near_hits:
        L += ["Near-duplicates dropped (first 15):", ""]
        L += [f"- {h[0]}: `{a}`  ~  `{h[1]}`" for a, h in near_hits[:15]]
        L += [""]
    L += ["## Traces by kind and language", "", "| kind | lang | v3 | extra | v6 |", "|---|---|---|---|---|"]
    for k in sorted(set(t3) | set(tx)):
        L.append(f"| {k[0]} | {k[1]} | {t3[k]} | {tx[k]} | {t6[k]} |")
    L += ["", "## Templates in the extra traces (per trace side)", ""]
    L += [f"- {k[0]} [{k[1]}]: {v}" for k, v in sorted(tmpl.items())]
    L += ["", "## Two-action and answer-copy pairs: v3 -> extra", "", "| pair | lang | v3 | extra |", "|---|---|---|---|"]
    for k in sorted(set(p3) | set(px)):
        L.append(f"| {k[0]} | {k[1]} | {p3[k]} | {px[k]} |")
    L += ["", "## Samples (20 random extra traces)", ""]
    rnd = random.Random(1)
    sample = rnd.sample(list(by_trace(final).values()), min(20, len(by_trace(final))))
    for st in sample:
        L.append(f"- [{st[0]['lang']}] `{st[0]['message']}` -> " + " ; ".join(r["answer"] for r in st))
    (ROOT / "logs" / "agent_distill" / "v6_data.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
