"""Multi-query messages from reviewed wording only (docs/MULTI_QUERY.md): the generator shared by the
eval set (eval_multiquery.py --build) and the training traces for the kinds the agent gets wrong today.

A multi-query message asks for more than one thing. The kinds (docs/MULTI_QUERY.md) that reviewed
wording can express, and how a message of each is put together here:

  independent    A and B, two different tools               "turn on the torch and call mom"
  chain          calculate, then send / note the answer       compose_traces.REF (not REF_HELD)
  same_tool      one tool twice, different arguments          "set an alarm for 6 am and wake me up at 7 pm"
  three_parts    three different tools                        "A, then B and C"
  chain_plus     a chain and one more action (N = 3)          "{calc} and text the answer to Ravi and turn on the torch"
  question_action  a question a tool answers + an action       "What time is it and set an alarm for 7 pm"
  two_questions  two questions tools answer (or cannot)       "What time is it and what is 12 times 8"
  single         one command, the control (no split)          incl. "Add onions and tomatoes to my list"

Only reviewed wording: toolcall_data.T training templates (never i % 5 == 4), toolcall_data.T_EXTRA minus
the templates that reword a held-out one or are ungrammatical (the review of 2026-12-15 in
compose_extra_v6.py), compose_traces.CONNECT without its held-out last word, compose_traces.REF without
REF_HELD. No new words. The pieces copied from compose_extra_v6.py (pools, polite, Near, undecodable) are
copied, not imported: that script is still being edited and is not committed; fold them into one module
once it is.

Training traces (python -X utf8 mobile/agent/distill/compose_multiquery.py) only for kinds the phone's
trace format can carry (every step a tool that multistep.step_result can run) and that the planner or
model gets wrong today (logs/agent_distill/multiquery_baseline.md): same_tool, three_parts, chain_plus.
Every trace goes through compose_traces._emit (spans, the phone's parsers, check()), a calculator step
must give the value of its own sentence, the phone's constrained decoder must be able to write every
answer, then merge_train.merge against every test and fresh set (exact message), then a near-duplicate
check (compose_extra_v6's four tests) against every test, fresh and eval set, the new multi-query eval
sets included; a trace with the same template combination as a multi-query eval message is dropped too.

    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 -P mobile/agent/distill/compose_multiquery.py
        -> data/omni/multiquery_train_s71.jsonl, logs/agent_distill/multiquery_train_s71.md

The traces carry repeated tools and three steps, which the phone refuses today (multistep.choose: a
repeated tool; the rules' plan stands for same-tool messages): training on them pays off only with the
code changes listed in docs/MULTI_QUERY.md.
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
import agent as A               # noqa: E402
import compose_traces as C      # noqa: E402
import merge_train as MT        # noqa: E402
import multistep as M           # noqa: E402
import toolcall_data as TD      # noqa: E402

SEED = 71
DATA = ROOT / "data" / "omni"
LANGS = ("en", "hi", "hinglish")
TAG = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}

# ------------------------------------------------------------------ templates (copied from compose_extra_v6.py)
BAD_GRAMMAR = {"x18"}          # "{date} {rtext} ka reminder laga do" fills the infinitive ("dawai lena ka")
FIRST_ONLY = {"t71", "t75"}    # start with their own clause ("It's too dark, ..."): never after a joining word
_STOP = set("please can you could the a an my me to for of on at and ko ka ki ke pe par mein को का की के पर में "
            "मुझे mujhe".split())


def _stems(t: str) -> set[str]:
    t = re.sub(r"\{[^}]+\}", " ", t.casefold()).replace("़", "")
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
    """{tool: [(tag, template, argmap)]}: T minus held-out templates, plus T_EXTRA minus the templates that
    reword a held-out one or are ungrammatical once filled. Every tool, answers and unsupported too."""
    out: dict[str, list] = defaultdict(list)
    for i, (lg, tool, tmpl, am) in enumerate(TD.T):
        if lg == lang and not C.held(i):
            out[tool].append((f"t{i}", tmpl, am))
    for i, (lg, tool, tmpl, am) in enumerate(TD.T_EXTRA):
        if lg == lang and f"x{i}" not in BAD_GRAMMAR and near_held(lg, tool, tmpl) is None:
            out[tool].append((f"x{i}", tmpl, am))
    return out


# ------------------------------------------------------------------ politeness (copied from compose_extra_v6.py)
EN_VERBS = set("set wake start put call ring make turn switch mute text send message remind add save begin run "
               "do dial lower sms".split())
EN_ASK = re.compile(r"^(?:please |can you |could you |will you )+", re.I)
EN_VOC = re.compile(r"^(?:hey anulm |anulm )", re.I)
PLEASE = {"en": " please", "hi": " प्लीज़", "hinglish": " please"}
PLEASE_PRE = {"en": "please ", "hi": "कृपया ", "hinglish": "please "}


def polite(base: str, lang: str, rnd, last_tool: str) -> str:
    out = C.polite(base, lang, rnd, last_tool)
    k = out.casefold().find(base.casefold())
    if k < 0:
        return out
    pre, body, suf = out[:k], out[k:k + len(base)], out[k + len(base):]
    if lang == "en":
        voc = EN_VOC.match(pre)
        voc = voc.group(0) if voc else ""
        ask = pre[len(voc):]
        first = re.match(r"[\w']+", body)
        first = first.group(0).casefold() if first else ""
        if ask and (first not in EN_VERBS or EN_ASK.match(body)):
            pre = voc
    if suf and suf == PLEASE[lang] and (PLEASE_PRE[lang].strip() in (pre + body).casefold()):
        suf = ""
    return pre + body + suf


# ------------------------------------------------------------------ the generator
ACTIONS = ("set_alarm", "set_timer", "set_reminder", "call", "send_sms", "flashlight", "volume", "add_note")
FREE_END = C.FREE_END                    # send_sms, add_note, set_reminder end in free text
SAME_OK = ("set_alarm", "set_timer", "set_reminder", "call", "send_sms")   # no torch/volume twice (CLASH),
#   no note twice ("milk and eggs" is one note: agent.plan keeps every all-note split whole)
TRACE_KINDS = ("same_tool", "three_parts", "chain_plus")   # the kinds training traces are made for


def _pick(rnd, P, tool, first: bool):
    xs = [x for x in P[tool] if first or x[0] not in FIRST_ONLY]
    return rnd.choice(xs)


def _part(rnd, lang, P, tool, first):
    g, tm, am = _pick(rnd, P, tool, first)
    text, args, _ = C.fill(rnd, lang, tm, am)
    return g, text, args


def calc_value(sentence: str) -> str | None:
    """The calculator's value for one calculator sentence, as multistep.step_result writes it."""
    return M.step_result("calculator", {}, sentence)


def _distinct(args1: dict, args2: dict) -> bool:
    return any(str(args1.get(k) or "") != str(args2.get(k) or "") for k in set(args1) | set(args2))


def generate(kind: str, lang: str, rnd: random.Random, P: dict) -> dict | None:
    """One message of a kind: {"message", "steps": [(kind, tool, args, uses)], "key", "src", "last"}, or None.
    args of a step that copies an earlier result say "{result}" (uses = that step's index)."""
    conns = C.CONNECT[lang][:-1]                     # the last joining word is test-only
    tools = [t for t in ACTIONS if t in P]
    if kind == "single":
        t = rnd.choice(tools)
        g, text, args = _part(rnd, lang, P, t, True)
        if t == "add_note" and rnd.random() < 0.5:   # a list item with "and" in it: still one note
            for x in P["add_note"]:
                if "{item}" in x[1]:
                    g, tm, am = x
                    v = TD.fill(rnd, lang, tm)
                    v["item"] = [i for i in TD.ITEMS[lang] if re.search(r" and | और | aur ", i)][:1] or [v["item"]]
                    v["item"] = v["item"][0]
                    text = re.sub(r"\s+", " ", tm.format(**v)).strip()
                    args = {k: (s[1:] if s.startswith("=") else v[s]) for k, s in am.items()}
                    break
        return {"message": text, "steps": [("tool", t, args, None)], "key": (kind, g), "src": f"{kind}-{g}", "last": t}
    if kind == "independent":
        t1 = rnd.choice([t for t in tools if t not in FREE_END])
        t2 = rnd.choice([t for t in tools if t != t1 and not any({t1, t} <= c for c in C.CLASH)])
        g1, a, args1 = _part(rnd, lang, P, t1, True)
        g2, b, args2 = _part(rnd, lang, P, t2, False)
        ci = rnd.randrange(len(conns))
        return {"message": C.join(a, b, conns[ci], lang), "key": (kind, g1, g2, ci), "src": f"{kind}-{g1}-{g2}-c{ci}",
                "steps": [("tool", t1, args1, None), ("tool", t2, args2, None)], "last": t2}
    if kind == "same_tool":
        t = rnd.choice([x for x in SAME_OK if x in P])
        g1, a, args1 = _part(rnd, lang, P, t, True)
        for _ in range(20):
            g2, b, args2 = _part(rnd, lang, P, t, False)
            if _distinct(args1, args2) and b.casefold() != a.casefold():
                break
        else:
            return None
        ci = rnd.randrange(len(conns))
        return {"message": C.join(a, b, conns[ci], lang), "key": (kind, g1, g2, ci), "src": f"{kind}-{g1}-{g2}-c{ci}",
                "steps": [("tool", t, args1, None), ("tool", t, args2, None)], "last": t}
    if kind == "three_parts":
        t1 = rnd.choice([t for t in tools if t not in FREE_END])
        t2 = rnd.choice([t for t in tools if t not in FREE_END and t != t1 and not any({t1, t} <= c for c in C.CLASH)]
                        or [None])
        if t2 is None:
            return None
        t3 = rnd.choice([t for t in tools if t not in (t1, t2)])
        g1, a, args1 = _part(rnd, lang, P, t1, True)
        g2, b, args2 = _part(rnd, lang, P, t2, False)
        g3, c, args3 = _part(rnd, lang, P, t3, False)
        c1, c2 = rnd.randrange(len(conns)), rnd.randrange(len(conns))
        msg = C.join(C.join(a, b, conns[c1], lang), c, conns[c2], lang)
        return {"message": msg, "key": (kind, g1, g2, g3, c1, c2), "src": f"{kind}-{g1}-{g2}-{g3}-c{c1}-c{c2}",
                "steps": [("tool", t1, args1, None), ("tool", t2, args2, None), ("tool", t3, args3, None)], "last": t3}
    if kind in ("chain", "chain_plus"):
        refs = [(j, r) for j, r in enumerate(C.REF) if r[0] == lang and j not in C.REF_HELD]
        j, (_, t2, rt) = rnd.choice(refs)
        g1, calc_s, _ = _part(rnd, lang, P, "calculator", True)
        v = TD.fill(rnd, lang, rt)
        msg = rt.format(calc=calc_s.rstrip("?"), contact=v["contact"])
        args2 = {"contact": v["contact"], "text": "{result}"} if t2 == "send_sms" else {"text": "{result}"}
        steps = [("tool", "calculator", {"=value": calc_value(calc_s)}, None), ("tool", t2, args2, 0)]
        key, src, last = (kind, j, g1), f"{kind}-ref{j}-{g1}", t2
        if kind == "chain_plus":
            t3 = rnd.choice([t for t in tools if t not in ("calculator", t2) and t not in FREE_END])
            g3, c, args3 = _part(rnd, lang, P, t3, False)
            ci = rnd.randrange(len(conns))
            msg = C.join(msg, c, conns[ci], lang)
            steps.append(("tool", t3, args3, None))
            key, src, last = key + (g3, ci), src + f"-{g3}-c{ci}", t3
        return {"message": msg, "steps": steps, "key": key, "src": src, "last": last}
    if kind == "question_action":
        q = rnd.choice([t for t in ("datetime", "calculator") if t in P])
        gq, a, _ = _part(rnd, lang, P, q, True)
        t2 = rnd.choice(tools)
        g2, b, args2 = _part(rnd, lang, P, t2, False)
        ci = rnd.randrange(len(conns))
        qargs = {"=value": calc_value(a)} if q == "calculator" else {}
        return {"message": C.join(a.rstrip("?"), b, conns[ci], lang), "key": (kind, gq, g2, ci),
                "src": f"{kind}-{gq}-{g2}-c{ci}", "steps": [("tool", q, qargs, None), ("tool", t2, args2, None)], "last": t2}
    if kind == "two_questions":
        pairs = [("datetime", "calculator"), ("calculator", "datetime"), ("calculator", "calculator"),
                 ("unsupported", "datetime"), ("datetime", "unsupported")]
        pairs = [p for p in pairs if all(t in P for t in p)]
        q1, q2 = rnd.choice(pairs)
        weather = [x for x in P.get("unsupported", []) if re.search(r"weather|मौसम|mausam", x[1])]
        parts = []
        for q in (q1, q2):
            if q == "unsupported":
                if not weather:
                    return None
                g, tm, am = rnd.choice(weather)
                parts.append((g, tm, {}, ("unsupported", None, {}, None)))
            else:
                g, text, _ = _part(rnd, lang, P, q, True)
                parts.append((g, text, {}, ("tool", q, {"=value": calc_value(text)} if q == "calculator" else {}, None)))
        if q1 == q2 == "calculator" and parts[0][1] == parts[1][1]:
            return None
        ci = rnd.randrange(len(conns))
        return {"message": C.join(parts[0][1].rstrip("?"), parts[1][1], conns[ci], lang),
                "key": (kind, parts[0][0], parts[1][0], ci), "src": f"{kind}-{parts[0][0]}-{parts[1][0]}-c{ci}",
                "steps": [p[3] for p in parts], "last": q2}
    raise ValueError(kind)


def finish(item: dict, lang: str, rnd) -> dict:
    """Spaces and politeness as compose_traces does (politeness only on commands)."""
    msg = re.sub(r"\s+", " ", item["message"]).strip()
    if item["steps"][0][0] == "tool" and item["steps"][0][1] not in ("datetime", "calculator"):
        msg = polite(msg, lang, rnd, item["last"])
    return {**item, "message": msg}


def spans_ok(item: dict) -> bool:
    """Every copied argument is still a span of the final message."""
    for kind, tool, args, _ in item["steps"]:
        for k, v in args.items():
            if k.startswith("=") or v == "{result}" or k in TD.ENUMS or not v:
                continue
            if v not in item["message"]:
                return False
    return True


# ------------------------------------------------------------------ checks (copied from compose_extra_v6.py)
def undecodable(rows: list[dict]) -> bool:
    """Some answer the phone's constrained decoder could not write (as reword_traces.undecodable)."""
    from anulm.inference import toolcall_decode as D
    msg = rows[0]["message"].encode()
    for r in rows:
        res = [v.encode() for v in D.result_values(r["question"])]
        if D.state((" " + r["answer"]).encode(), msg, res) != "done":
            return True
    return False


PUNCT = re.compile(r"[.,!?;:'\"।()\-]+")
FILLER = set("""please pls plz kindly can could will would you hey anulm now quickly just and then also
the a an zara na abhi aur phir saath ज़रा जरा कृपया अनुलम प्लीज़ प्लीज ना अभी और फिर साथ""".split())
NUM_WORDS = set(TD.EN_DIGITS + TD.HI_DIGITS + TD.EN_WORD + list(TD.EN_TENS_W.values())
                + list(TD.HI_WORD.values()) + "ek do teen char paanch chhe saat aath nau das".split())
CONTACTS = sorted({w.casefold() for lg in TD.NAMES for w in TD.NAMES[lg] + TD.RELATIONS[lg] + TD.HELP[lg]},
                  key=len, reverse=True)
CONTACT_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(c) for c in CONTACTS) + r")(?!\w)")
JACCARD, NEAR = 0.85, 0.90


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", PUNCT.sub(" ", s.casefold())).strip()


def mask(s: str) -> list[str]:
    """Tokens with fillers dropped, numbers -> <n>, contacts -> <c>, nukta folded."""
    s = s.casefold().replace("़", "")
    s = s.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    s = CONTACT_RE.sub(" ccontactt ", s)
    s = re.sub(r"\+?\d+(?:[:.]\d+)*", " 0 ", s)
    out = []
    for w in norm(s).split():
        if w in FILLER:
            continue
        w = "<c>" if w == "ccontactt" else "<n>" if w == "0" or w in NUM_WORDS else w
        if w == "<n>" and out and out[-1] == "<n>":
            continue
        out.append(w)
    return out


class Near:
    """Near-duplicates of a fixed set of messages: masked text equal, masked token multiset of one inside
    the other's (at most two tokens and 20% left over), token-set Jaccard >= JACCARD, difflib >= NEAR."""

    def __init__(self, messages):
        self.keys = {}
        for m in messages:
            self.keys.setdefault(" ".join(mask(m)), m)
        self.items = [(k, Counter(k.split()), sum(Counter(k.split()).values()), set(k.split())) for k in sorted(self.keys)]

    def hit(self, m: str) -> tuple[str, str] | None:
        toks = mask(m)
        k = " ".join(toks)
        if k in self.keys:
            return "masked-equal", self.keys[k]
        c = Counter(toks)
        sm = difflib.SequenceMatcher(autojunk=False)
        sm.set_seq2(k)
        n, cs = sum(c.values()), set(c)
        for o, oc, no, os_ in self.items:
            if not n or not no:
                continue
            # the same four tests as compose_extra_v6.Near, with cheap size checks first (same verdicts)
            if abs(n - no) <= 2 and min(n, no) >= max(3, 0.8 * max(n, no)):
                small, big = (c, oc) if n <= no else (oc, c)
                if sum((small - big).values()) == 0:
                    return "contained", self.keys[o]
            if min(len(cs), len(os_)) >= JACCARD * max(len(cs), len(os_)) and len(cs & os_) / len(cs | os_) >= JACCARD:
                return "jaccard", self.keys[o]
            if min(len(o), len(k)) < NEAR * max(len(o), len(k)):
                continue
            sm.set_seq1(o)
            if sm.real_quick_ratio() >= NEAR and sm.quick_ratio() >= NEAR and sm.ratio() >= NEAR:
                return "difflib", self.keys[o]
        return None


def by_trace(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["message"]].append(r)
    return by


# ------------------------------------------------------------------ the sets to keep out
def held_messages() -> tuple[set[str], list[str]]:
    """Every test, fresh and eval message: multi-step test and fresh sets, the single-step tool-call test and
    validation splits, the planner's golden sets, the phone eval sets, and the multi-query eval sets."""
    msgs, names = set(), []
    stems = ["multistep_test", "multistep_reworded_test"] + sorted(
        p.stem for p in DATA.glob("multistep*fresh*.jsonl") if not p.stem.endswith(".log"))
    for s in stems:
        msgs |= {r["message"] for r in MT.read(s)}
        names.append(f"data/omni/{s}")
    for s in ("toolcall_test", "toolcall_validation"):
        p = DATA / f"{s}.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                msgs.add(r.get("message") or r["question"].split(TD.TOOL_Q.format(t=""), 1)[-1])
            names.append(f"data/omni/{s}")
    for p in sorted((ROOT / "mobile" / "agent").glob("*.jsonl")) + sorted((ROOT / "mobile" / "eval").glob("*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            q = r.get("q") or r.get("message") or r.get("text")
            if isinstance(q, str):
                msgs.add(q)
        names.append(p.relative_to(ROOT).as_posix())
    for p in sorted(DATA.glob("multiquery_eval_*.jsonl")):
        msgs |= {json.loads(line)["message"] for line in open(p, encoding="utf-8")}
        names.append(f"data/omni/{p.name}")
    return msgs, names


def eval_keys() -> set[tuple]:
    keys = set()
    for p in sorted(DATA.glob("multiquery_eval_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            k = json.loads(line).get("key")
            if k:
                keys.add(tuple(k))
    return keys


# ------------------------------------------------------------------ training traces
N_TRY = {"same_tool": {"en": 900, "hi": 900, "hinglish": 1100},
         "three_parts": {"en": 700, "hi": 700, "hinglish": 800},
         "chain_plus": {"en": 300, "hi": 250, "hinglish": 300}}


def compose(seed: int, seen: set[str], banned_keys: set[tuple]) -> tuple[list[dict], Counter]:
    rnd = random.Random(seed)
    train, test, stats = [], [], Counter()
    for lang in LANGS:
        P = pools(lang)
        for kind in TRACE_KINDS:
            for _ in range(N_TRY[kind][lang]):
                it = generate(kind, lang, rnd, P)
                stats[f"{kind} tried"] += 1
                if it is None:
                    stats[f"{kind} skip no distinct pick"] += 1
                    continue
                it = finish(it, lang, rnd)
                if tuple(it["key"]) in banned_keys:
                    stats[f"{kind} skip same template combination as an eval message"] += 1
                    continue
                if not spans_ok(it):
                    stats[f"{kind} skip span lost in joining"] += 1
                    continue
                if it["steps"][0][1] == "calculator":
                    # the phone computes the sum from the whole message: it must be the calculator sentence's value
                    want = it["steps"][0][2]["=value"]
                    if want is None or M.step_result("calculator", {}, it["message"]) != want:
                        stats[f"{kind} skip calculator reads the whole message wrong"] += 1
                        continue
                steps = [(t, {k: v for k, v in a.items() if not k.startswith("=")}) for _, t, a, _ in it["steps"]]
                n0 = sum(v for k, v in stats.items() if k.startswith("traces"))
                C._emit(it["message"], steps, lang, f"mq-{it['src']}|s{seed}", False, train, test, seen, stats)
                if sum(v for k, v in stats.items() if k.startswith("traces")) > n0:
                    stats[f"{kind} kept by _emit"] += 1
    assert not test
    return train, stats


def kind_of(steps) -> str:
    calls = [s["tool"] for s in steps if s["answer"] != "done"]
    if calls[0] == "calculator":
        return "chain_plus"
    return "same_tool" if len(calls) == 2 else "three_parts"


def main():
    held, names = held_messages()
    if not any("multiquery_eval" in n for n in names):
        sys.exit("build the eval sets first: eval_multiquery.py --build")
    seen = set()
    for f in sorted(DATA.glob("multistep_train*.jsonl")):          # never repeat a message already trained on
        if "before_review" not in f.name:
            seen |= {json.loads(line)["message"] for line in open(f, encoding="utf-8")}
    seen |= held
    rows, stats = compose(SEED, seen, eval_keys())

    keep, dec = [], Counter()
    for msg, st in by_trace(rows).items():
        if undecodable(st):
            dec["skip undecodable"] += 1
            continue
        keep.extend(st)
    clean, mstats = MT.merge([keep], held)
    near = Near(held)
    final, near_hits = [], []
    for msg, st in by_trace(clean).items():
        h = near.hit(msg)
        if h is not None:
            near_hits.append((msg, h))
            continue
        final.extend(st)
    assert all(not C.check(r) for r in final)
    out = DATA / f"multiquery_train_s{SEED}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tab = Counter()
    for st in by_trace(final).values():
        tab[(kind_of(st), st[0]["lang"])] += 1
    tools = Counter()
    for st in by_trace(final).values():
        tools["->".join(r["tool"] for r in st if r["answer"] != "done")] += 1
    L = [f"# Multi-query training traces (compose_multiquery.py, seed {SEED})", "",
         "Written by `mobile/agent/distill/compose_multiquery.py`. No model, CPU only. Reviewed wording only.", "",
         f"- `{out.relative_to(ROOT).as_posix()}`: {len(by_trace(final))} traces, {len(final)} rows", "",
         "## Composing (compose_traces._emit: spans, the phone's parsers, check())", ""]
    L += [f"- {k}: {v}" for k, v in sorted(stats.items())]
    L += ["", "## Filters after composing", "",
          f"- phone's constrained decoder cannot write an answer: {dec['skip undecodable']}",
          f"- merge_train against every held set (exact message): {dict(mstats)}",
          f"- near-duplicate of a held message: {len(near_hits)}",
          f"- every kept row passes compose_traces.check(): yes ({len(final)} rows)", "",
          "Held sets: " + ", ".join(f"`{n}`" for n in names), ""]
    if near_hits:
        L += ["Near-duplicates dropped (first 15):", ""]
        L += [f"- `{a}`  ~  `{b[1]}` ({b[0]})" for a, b in near_hits[:15]] + [""]
    L += ["## Traces by kind and language", "", "| kind | lang | traces |", "|---|---|---|"]
    L += [f"| {k[0]} | {k[1]} | {v} |" for k, v in sorted(tab.items())]
    L += ["", "## Tool sequences (top 25)", ""] + [f"- {k}: {v}" for k, v in tools.most_common(25)]
    L += ["", "## Samples (20 random traces)", ""]
    rnd = random.Random(1)
    traces = list(by_trace(final).values())
    for st in rnd.sample(traces, min(20, len(traces))):
        L.append(f"- [{st[0]['lang']}] `{st[0]['message']}` -> " + " ; ".join(r["answer"] for r in st))
    (ROOT / "logs" / "agent_distill").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "agent_distill" / f"multiquery_train_s{SEED}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
