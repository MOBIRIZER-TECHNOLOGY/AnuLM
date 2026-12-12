"""Two-step tool traces for AnuLM, composed without any AI model (AGENT_DISTILL_PLAN.md, Phase 2 pilot).

Each trace is a phone message that needs two tool calls. It becomes one training row per step:
the question carries the message and the results of the steps already run, and the answer is
the next call, or `done` once nothing is left:

    question: फ़ोन टूल कॉल: what is 12 times 8 and text the answer to Ravi
    answer:   calculator
    question: फ़ोन टूल कॉल: what is 12 times 8 and text the answer to Ravi
              नतीजा 1: calculator = 96
    answer:   send_sms {"contact": "Ravi", "text": "96"}
    question: … (both results)
    answer:   done

Rules the rows keep (checked by `check()` before anything is written):
- Every argument is a span: copied character for character from the message, or from a result
  line above it (the SMS text "96" comes from `नतीजा 1`). The phone's constrained decoding can
  hold the model to the same rule.
- Every result is produced by the phone planner's own parsers (agent.py: calc, find_time,
  find_seconds, find_number), never written by hand, and every span must parse.
- `done` lets the app write the confirmation itself from the results, so the model never has to
  phrase one.

Where the text comes from:
- The one-step sentences are toolcall_data.py's templates and word lists (already used for the
  released tool-call model), so their split rule carries over: a pair with a held-out template
  goes only to the test file.
- New here, and the only new words: the joining words (CONNECT) and the reference templates
  (REF) for "send the answer to …". They were written with Claude Code on 2026-12-11. They are
  short, but per the project's rule a person should read and if needed rewrite them before
  training (see the review list the script prints).

    python -X utf8 mobile/agent/distill/compose_traces.py          # writes data/omni/multistep_*.jsonl
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import agent as A               # noqa: E402  the phone planner's parsers
import toolcall_data as TD      # noqa: E402  templates, word lists, TOOL_Q, answer_of

OUT = TD.OUT
RESULT = "नतीजा {i}: {tool} = {value}"

# ------------------------------------------------------------------ the new words (review these)
CONNECT = {  # joining words; the last one per language is held out for the test file
    "en": [" and ", " and then ", ", then ", " and also "],
    "hi": [" और ", " और फिर ", ", फिर ", " और साथ में "],
    "hinglish": [" aur ", " aur phir ", ", phir ", " aur saath mein "],
}
REF = [  # (lang, second tool, template); {calc} is a calculator sentence, the argument is result 1
    ("en", "send_sms", "{calc} and text the answer to {contact}"),
    ("en", "send_sms", "{calc}, then send it to {contact} by SMS"),
    ("en", "send_sms", "{calc} and message the result to {contact}"),
    ("en", "add_note", "{calc} and save the answer in my notes"),
    ("en", "add_note", "{calc}, then note it down"),
    ("hi", "send_sms", "{calc} और जवाब {contact} को मैसेज कर दो"),
    ("hi", "send_sms", "{calc}, फिर नतीजा {contact} को भेज दो"),
    ("hi", "add_note", "{calc} और जवाब नोट कर लो"),
    ("hinglish", "send_sms", "{calc} aur answer {contact} ko message kar do"),
    ("hinglish", "send_sms", "{calc}, phir result {contact} ko bhej do"),
    ("hinglish", "add_note", "{calc} aur answer note kar lo"),
]
REF_HELD = {4, 7, 10}           # one REF template per language only in the test file

# ------------------------------------------------------------------ which one-step templates pair
FIRST_OK = {"set_alarm", "set_timer", "call", "flashlight", "volume", "calculator"}   # end without free text
SECOND_OK = {"set_alarm", "set_timer", "set_reminder", "call", "send_sms", "flashlight", "volume", "add_note"}
CLASH = [{"flashlight"}, {"volume"}, {"set_alarm"}, {"set_timer"}]   # no "torch on and torch off"


def one_step(rnd, lang):
    """{tool: [(template index, template, argmap)]} for one language, held-out flag per template."""
    out = {}
    for i, (lg, tool, tmpl, argmap) in enumerate(TD.T):
        if lg == lang and tool in FIRST_OK | SECOND_OK:
            out.setdefault(tool, []).append((i, tmpl, argmap))
    return out


def held(i: int) -> bool:
    return i % 5 == 4               # toolcall_data.py's rule: one template in five is test-only


def fill(rnd, lang, tmpl, argmap):
    v = TD.fill(rnd, lang, tmpl)
    text = re.sub(r"\s+", " ", tmpl.format(**v)).strip()
    args = {k: (s[1:] if s.startswith("=") else v[s]) for k, s in argmap.items()}
    return text, args, v


FREE_END = {"send_sms", "add_note", "set_reminder"}   # end in free text: "… saying I will be late"


def polite(msg: str, lang: str, rnd, last_tool: str) -> str:
    """toolcall_data's polite(), but no ending after free text: "… note that X now" would make
    "now" part of the note while the answer leaves it out."""
    if last_tool not in FREE_END:
        # "can you" + "Can you call…" would say it twice
        return re.sub(r"(?i)^((?:can|could|will) you |please |zara |ज़रा )\1", r"\1", TD.polite(msg, lang, rnd))
    pre, _ = TD.POLITE[lang]
    if TD.ASKING.search(msg):
        return msg
    p = rnd.choice(pre)
    if p and msg.lower().startswith(p.lower()):
        p = ""
    if p and lang == "en" and not msg[:2].isupper():
        msg = msg[0].lower() + msg[1:]
    return p + msg


def join(a: str, b: str, conn: str, lang: str) -> str:
    a = a.rstrip(".?!")
    if lang == "en" and b[:2] != b[:2].upper():          # "… and wake me", not "… and Wake me"
        b = b[0].lower() + b[1:]
    elif lang == "en" and b[0].isupper() and not b[:2].isupper():
        b = b[0].lower() + b[1:]
    return a + conn + b


# ------------------------------------------------------------------ running the tools (real parsers)
def run(tool: str, args: dict, msg: str) -> str | None:
    """The result line the app would show for one step, or None when the parsers cannot use it."""
    s = lambda k: A.spoken(args.get(k) or "")             # noqa: E731
    if tool == "calculator":
        v = A.calc(A.words_to_ops(A.spoken(msg)))         # what the phone computes from the message
        if v is None:
            return None
        f = float(v)
        return str(int(f)) if f == int(f) else f"{f:.2f}".rstrip("0")
    if tool in ("set_alarm", "set_reminder"):
        if not args.get("time") and tool == "set_alarm":
            return None
        t = A.find_time(s("time") + " " + s("date")) if args.get("time") else None
        if args.get("time") and t is None:
            return None
        when = "" if t is None else (f"in {t['in']} s" if "in" in t else f"{t['h']:02d}:{t['m']:02d}") + \
            (" tomorrow" if t and t.get("day") else "")
        return ("alarm " + when) if tool == "set_alarm" else ("reminder saved" + (" " + when if when else ""))
    if tool == "set_timer":
        sec = A.find_seconds(s("duration"))
        return None if not sec else f"timer {sec} s"
    if tool == "call":
        if args.get("number") and not A.find_number(s("number")):
            return None
        return "dialler opened"
    if tool == "send_sms":
        if args.get("number") and not A.find_number(s("number")):
            return None
        return "sms draft opened"
    if tool == "add_note":
        return "note saved"
    if tool == "flashlight":
        return "torch " + args["state"]
    if tool == "volume":
        return "volume " + args["direction"]
    return None


# ------------------------------------------------------------------ traces -> rows
def rows_of(msg: str, steps: list[tuple[str, dict]], lang: str, src: str) -> list[dict] | None:
    tag = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}[lang]
    q = TD.TOOL_Q.format(t=msg)
    done_lines, out = [], []
    for k, (tool, args) in enumerate(steps):
        out.append({"question": "\n".join([q] + done_lines), "answer": TD.answer_of(tool, args),
                    "lang": tag, "src": src, "tool": tool, "step": k + 1, "message": msg})
        res = run(tool, args, msg)
        if res is None:
            return None
        done_lines.append(RESULT.format(i=k + 1, tool=tool, value=res))
        if tool == "calculator" and k + 1 < len(steps):    # a later step may copy the number
            nxt_tool, nxt_args = steps[k + 1]
            for key in ("text",):
                if nxt_args.get(key) == "{result}":
                    nxt_args[key] = res
    out.append({"question": "\n".join([q] + done_lines), "answer": "done", "lang": tag, "src": src,
                "tool": "done", "step": len(steps) + 1, "message": msg})
    return out


def check(r: dict) -> list[str]:
    """Every argument a span of the question; known tools and keys; answers in the trained form."""
    bad = []
    if r["answer"] == "done":
        return bad
    tool, _, rest = r["answer"].partition(" ")
    if tool not in TD.TOOL_ARGS:
        return [f"unknown tool {tool}"]
    args = json.loads(rest) if rest else {}
    for k, v in args.items():
        if k not in TD.TOOL_ARGS[tool]:
            bad.append(f"{tool}: key {k}")
        elif k not in TD.ENUMS and v not in r["question"]:
            bad.append(f"{tool}.{k}={v!r} not a span")
    return bad


def compose(seed: int, n_pairs: int, n_ref: int) -> tuple[list[dict], list[dict], Counter]:
    rnd = random.Random(seed)
    train, test, stats = [], [], Counter()
    seen = set()
    for lang in ("en", "hi", "hinglish"):
        steps = one_step(rnd, lang)
        conns = CONNECT[lang]
        calc_t = steps.get("calculator", [])
        # 1. two independent commands
        firsts = [(t, x) for t in FIRST_OK if t in steps for x in steps[t]]
        seconds = [(t, x) for t in SECOND_OK if t in steps for x in steps[t]]
        for _ in range(n_pairs):
            (t1, (i1, tm1, am1)), (t2, (i2, tm2, am2)) = rnd.choice(firsts), rnd.choice(seconds)
            if t1 == t2 or any({t1, t2} <= c for c in CLASH) or (t1 == "calculator"):
                stats["skip same/clash"] += 1
                continue
            is_test = held(i1) or held(i2)
            if is_test and rnd.random() < 0.5:       # keep the test file about a fifth of the whole
                stats["skip test thinning"] += 1
                continue
            # The last joining word is test-only: training never sees it.
            ci = rnd.randrange(len(conns)) if is_test else rnd.randrange(len(conns) - 1)
            a, args1, _ = fill(rnd, lang, tm1, am1)
            b, args2, _ = fill(rnd, lang, tm2, am2)
            msg = polite(join(a, b, conns[ci], lang), lang, rnd, t2)
            stats["pairs tried"] += 1
            _emit(msg, [(t1, args1), (t2, args2)], lang, f"pair-t{i1}-t{i2}-c{ci}", is_test, train, test, seen, stats)
        # 2. calculate, then use the answer
        refs = [(j, r) for j, r in enumerate(REF) if r[0] == lang]
        for _ in range(n_ref):
            j, (_, t2, rt) = rnd.choice(refs)
            i1, tm1, am1 = rnd.choice(calc_t)
            calc_s, _, _ = fill(rnd, lang, tm1, am1)
            v = TD.fill(rnd, lang, rt)
            msg = polite(rt.format(calc=calc_s.rstrip("?"), contact=v["contact"]), lang, rnd, "calculator")
            args2 = {"contact": v["contact"], "text": "{result}"} if t2 == "send_sms" else {"text": "{result}"}
            is_test = held(i1) or j in REF_HELD
            if is_test and rnd.random() < 0.5:
                stats["skip test thinning"] += 1
                continue
            stats["ref tried"] += 1
            _emit(msg, [("calculator", {}), (t2, args2)], lang, f"ref{j}-t{i1}", is_test, train, test, seen, stats)
    return train, test, stats


def compose_extra(seed: int, n_pairs: int, n_ref: int, exclude: set[str]) -> tuple[list[dict], Counter]:
    """More training traces with another seed, for when the first set is too small (probe 2 plateaued
    at 58% of test traces on ~600 two-action traces; AGENT_DISTILL_PLAN.md, Phase 4).

    compose() puts every trace that touches a held-out template, joining word or reference template
    in its test half, so its train half is clean by construction; that half is kept, the test half
    dropped, and any message in `exclude` (the existing train and test files) skipped. The test file
    is never rewritten. tests/test_compose_extra.py."""
    train, _test, stats = compose(seed, n_pairs, n_ref)
    out, dropped = [], set()
    for r in train:
        if r["message"] in exclude:
            dropped.add(r["message"])
            continue
        out.append(r)
    stats["skip already used"] = len(dropped)
    return out, stats


def _emit(msg, steps, lang, src, is_test, train, test, seen, stats):
    msg = re.sub(r"\s+", " ", msg).strip()
    if msg in seen:
        stats["skip duplicate"] += 1
        return
    seen.add(msg)
    for t, args in steps:              # spans of the message (results are checked per row)
        for k, val in args.items():
            if val and val != "{result}" and k not in TD.ENUMS and val not in msg:
                stats["skip span lost in joining"] += 1
                return
    rows = rows_of(msg, [(t, dict(a)) for t, a in steps], lang, src)
    if rows is None:
        stats["skip parser could not run a step"] += 1
        return
    problems = [p for r in rows for p in check(r)]
    if problems:
        stats["skip check: " + problems[0].split(" ")[0]] += 1
        return
    # How the phone's rules do on it today (not a filter: the data targets what they miss).
    plan = A.plan(msg, intent=lambda m: "general_quirky", calc=A.calc)
    want = [t for t, _ in steps]
    got = [s.get("tool") for s in plan if s["kind"] == "tool"]
    stats["rules already right" if got == want else "rules miss it"] += 1
    (test if is_test else train).extend(rows)
    stats["traces test" if is_test else "traces train"] += 1


def main():
    if "--extra" in sys.argv:          # --extra SEED: more training traces only (compose_extra)
        seed = int(sys.argv[sys.argv.index("--extra") + 1])
        used = {json.loads(l)["message"] for f in ("multistep_train.jsonl", "multistep_test.jsonl")
                for l in open(OUT / f, encoding="utf-8")}
        rows, stats = compose_extra(seed, n_pairs=600, n_ref=320, exclude=used)
        name = OUT / f"multistep_train_extra_s{seed}.jsonl"
        with open(name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for k, v in sorted(stats.items()):
            print(f"{v:6d}  {k}")
        print(f"rows: {len(rows)} ({len({r['message'] for r in rows})} traces) -> {name}")
        return
    train, test, stats = compose(seed=11, n_pairs=300, n_ref=160)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("multistep_train.jsonl", train), ("multistep_test.jsonl", test)):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for k, v in sorted(stats.items()):
        print(f"{v:6d}  {k}")
    print(f"rows: train {len(train)}, test {len(test)} -> {OUT}")
    by = Counter((r["lang"], r["answer"].split(" ")[0]) for r in train)
    print("train answers by language:", dict(sorted(by.items())))
    print("\nReview before training (written with Claude Code, not by a person):")
    for lang, words in CONNECT.items():
        print(f"  joining words {lang}: {words}")
    for lang, t2, rt in REF:
        print(f"  reference {lang} -> {t2}: {rt}")


if __name__ == "__main__":
    main()
