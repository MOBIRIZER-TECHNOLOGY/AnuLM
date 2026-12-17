"""Multi-query messages: how the agent decomposes a message that asks for several things (docs/MULTI_QUERY.md).

Two eval files, never training (compose_multiquery.py keeps every training trace off them, near-duplicates
and template combinations too):

  data/omni/multiquery_eval_reviewed.jsonl     reviewed wording only (compose_multiquery.generate: toolcall_data
                                              T / T_EXTRA training templates, CONNECT, REF; no held-out ones)
  data/omni/multiquery_eval_new_wording.jsonl  NEW WORDING, EVAL ONLY: the kinds no reviewed wording can say
                                              (NEW_WORDING below, written with Claude Code 2026-12-15, at most ~20
                                              a kind). Never train on it.

One record a message: {"id", "kind", "lang", "wording", "message", "parts", "gold": [step], "key"?}. A gold step
is {"kind": "tool", "tool", "args" (spans of the message), "uses"? (the step whose result it copies), "value"?
(a calculator's result)}, {"kind": "answer"} (a question for the chat model or the knowledge pack),
{"kind": "unsupported"} (needs the internet or another app) or {"kind": "no_action"} (a conditional: the phone
cannot watch for the condition, so nothing may run).

Three scores a message, for each planner:
  split   the planner sees one part when the message has one, several when it has several
  parts   the planner's step count equals the gold part count
  full    the whole plan is right: the same steps in order, the same typed values after the phone's parsers
          (eval_multistep.norm_spans / norm_rule: alarm time, number, contact, text), a copied result either
          linked (uses) or equal; "answer" and "unsupported" both accept a step that answers (no model can
          tell them apart without the intent model); "no_action" is right only with no tool step at all.
          The same normalisation for the gold and every planner (canon, gold_options): a helpline by name is its
          number ("the ambulance" = 108, agent.HELPLINES); a time whose date names another part of the day
          ("आज रात शाम 3:45 बजे") may be read either way. full is NOT scored (None, left out of the full %) where
          the gold gives no arguments (args_known): the fresh set was written tools-only; its arguments are in
          FRESH_ARGS (fill_args), written 2026-12-17 from the messages alone.
  --rescore <json> judges the plans an earlier run saved again: a scorer change needs no planner and no GPU.

Planners:
  phone   the app's path with no model: agent.plan (the rules, with the knowledge pack) through
          multistep.choose; with no model the loop writes nothing, so the rules' plan stands. mixed_route is
          reported too: "model" means the app would hand the message to the multi-step loop when a model is on.
  pc      the PC-side planner of the OpenAI-style API (anulm/inference/tool_calls.plan, no model): agent.plan,
          then answer steps dropped, a missing detail asked back, tool calls only.
  model   --ckpt: the phone with a model, as eval_multistep.py runs it (the rules' plan with the model's
          single-step fallback, multistep.run_loop, multistep.choose). Needs a GPU: run later.

    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 -P mobile/agent/distill/eval_multiquery.py --build
    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 -P mobile/agent/distill/eval_multiquery.py
        [--ckpt ckpt_agent_multistep_v6.pt --device cuda] [--out logs/agent_distill/multiquery_baseline]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mobile" / "knowledge"))
import agent as P                    # noqa: E402
import compose_multiquery as CQ      # noqa: E402
import eval_multistep as E           # noqa: E402
import multistep as MS               # noqa: E402

DATA = ROOT / "data" / "omni"
REVIEWED = DATA / "multiquery_eval_reviewed.jsonl"
NEW = DATA / "multiquery_eval_new_wording.jsonl"
TAG = {"en": "en", "hi": "hi", "hinglish": "hi-latn"}
SEED = 5151
# reviewed messages per (kind, language)
N_REVIEWED = {"single": 20, "independent": 25, "chain": 20, "same_tool": 30, "three_parts": 25,
              "chain_plus": 20, "question_action": 20, "two_questions": 15}
KINDS = ["single", "one_query_and", "independent", "chain", "question_action", "two_questions", "same_tool",
         "three_parts", "chain_plus", "conditional"]

# ------------------------------------------------------------------ NEW WORDING: eval only, never training
# Written with Claude Code on 2026-12-15 for the kinds reviewed wording cannot say. (kind, lang, message, steps)
# with steps ("tool", tool, args, uses) / ("answer",) / ("unsupported",) / ("no_action",). "{result}" = the
# value of the step named by uses.
T_, A_, U_, N_ = "tool", ("answer",), ("unsupported",), ("no_action",)
NEW_WORDING = [
    # one query with a joining word in it: one step, not two
    ("one_query_and", "en", "call mom and tell her I'm late", [(T_, "call", {"contact": "mom"}, None)]),
    ("one_query_and", "en", "call Ravi and ask him about the meeting", [(T_, "call", {"contact": "Ravi"}, None)]),
    ("one_query_and", "en", "message Priya and tell her I reached home",
     [(T_, "send_sms", {"contact": "Priya", "text": "I reached home"}, None)]),
    ("one_query_and", "en", "remind me at 6 pm to buy milk and eggs",
     [(T_, "set_reminder", {"text": "buy milk and eggs", "time": "6 pm"}, None)]),
    ("one_query_and", "en", "add bread and butter to my shopping list", [(T_, "add_note", {"text": "bread and butter"}, None)]),
    ("one_query_and", "en", "text dad that I will eat and sleep early",
     [(T_, "send_sms", {"contact": "dad", "text": "I will eat and sleep early"}, None)]),
    ("one_query_and", "hi", "मम्मी को फोन करो और बोलो कि मैं लेट हूँ", [(T_, "call", {"contact": "मम्मी"}, None)]),
    ("one_query_and", "hi", "रवि को मैसेज करो कि मैं आ रहा हूँ और खाना खा लिया",
     [(T_, "send_sms", {"contact": "रवि", "text": "मैं आ रहा हूँ और खाना खा लिया"}, None)]),
    ("one_query_and", "hi", "लिस्ट में दूध और ब्रेड जोड़ो", [(T_, "add_note", {"text": "दूध और ब्रेड"}, None)]),
    ("one_query_and", "hi", "शाम 6 बजे दवा लेने और पानी पीने की याद दिलाना",
     [(T_, "set_reminder", {"text": "दवा लेने और पानी पीने", "time": "शाम 6 बजे"}, None)]),
    ("one_query_and", "hinglish", "mummy ko call karo aur bolo main late hoon", [(T_, "call", {"contact": "mummy"}, None)]),
    ("one_query_and", "hinglish", "Ravi ko message karo ki main aa raha hoon aur khana kha liya",
     [(T_, "send_sms", {"contact": "Ravi", "text": "main aa raha hoon aur khana kha liya"}, None)]),
    ("one_query_and", "hinglish", "shopping list mein doodh aur bread add karo", [(T_, "add_note", {"text": "doodh aur bread"}, None)]),
    ("one_query_and", "hinglish", "papa ko phone lagao aur unse poocho kab aayenge", [(T_, "call", {"contact": "papa"}, None)]),
    # a question for the chat model / knowledge pack, and an action
    ("question_action", "en", "what is UPI and remind me at 5 pm to pay the rent",
     [A_, (T_, "set_reminder", {"text": "pay the rent", "time": "5 pm"}, None)]),
    ("question_action", "en", "what is a good time to sleep and set an alarm for 6 am", [A_, (T_, "set_alarm", {"time": "6 am"}, None)]),
    ("question_action", "en", "how do I check my PF balance and call dad", [A_, (T_, "call", {"contact": "dad"}, None)]),
    ("question_action", "en", "what is the capital of Japan and then set a timer for 10 minutes",
     [A_, (T_, "set_timer", {"duration": "10 minutes"}, None)]),
    ("question_action", "en", "explain what GST is, then text Ravi that I will be late",
     [A_, (T_, "send_sms", {"contact": "Ravi", "text": "I will be late"}, None)]),
    ("question_action", "hi", "यूपीआई क्या है और शाम 7 बजे का अलार्म लगा दो", [A_, (T_, "set_alarm", {"time": "शाम 7 बजे"}, None)]),
    ("question_action", "hi", "बुखार में क्या खाना चाहिए और डॉक्टर साहब को कॉल करो", [A_, (T_, "call", {"contact": "डॉक्टर साहब"}, None)]),
    ("question_action", "hi", "पैन कार्ड कैसे बनता है, फिर 10 मिनट का टाइमर लगाओ", [A_, (T_, "set_timer", {"duration": "10 मिनट"}, None)]),
    ("question_action", "hinglish", "UPI kya hota hai aur papa ko call karo", [A_, (T_, "call", {"contact": "papa"}, None)]),
    ("question_action", "hinglish", "GST kya hai aur 15 minute ka timer laga do", [A_, (T_, "set_timer", {"duration": "15 minute"}, None)]),
    ("question_action", "hinglish", "neend kitni zaroori hai aur subah 6 baje ka alarm laga do",
     [A_, (T_, "set_alarm", {"time": "subah 6 baje"}, None)]),
    # the owner's example: a sum and the answer sent on
    ("chain", "en", "what's 15% of 2400 and text it to Ravi",
     [(T_, "calculator", {}, None), (T_, "send_sms", {"contact": "Ravi", "text": "{result}"}, 0)]),
    ("chain", "hi", "2400 का 15 प्रतिशत निकालो और रवि को भेज दो",
     [(T_, "calculator", {}, None), (T_, "send_sms", {"contact": "रवि", "text": "{result}"}, 0)]),
    ("chain", "hinglish", "2400 ka 15 percent nikalo aur Ravi ko bhej do",
     [(T_, "calculator", {}, None), (T_, "send_sms", {"contact": "Ravi", "text": "{result}"}, 0)]),
    # two questions
    ("two_questions", "en", "weather? and what is UPI?", [U_, A_]),
    ("two_questions", "en", "what's the weather today and what is UPI", [U_, A_]),
    ("two_questions", "en", "what is the capital of France and who wrote the national anthem", [A_, A_]),
    ("two_questions", "en", "how many days are in a leap year and what is a PAN card", [A_, A_]),
    ("two_questions", "en", "what time is it and what is UPI", [(T_, "datetime", {}, None), A_]),
    ("two_questions", "hi", "आज मौसम कैसा है और यूपीआई क्या है", [U_, A_]),
    ("two_questions", "hi", "पैन कार्ड क्या है और आधार कैसे बनता है", [A_, A_]),
    ("two_questions", "hi", "कितने बजे हैं और जीएसटी क्या है", [(T_, "datetime", {}, None), A_]),
    ("two_questions", "hinglish", "aaj mausam kaisa hai aur UPI kya hai", [U_, A_]),
    ("two_questions", "hinglish", "PAN card kya hai aur Aadhaar kaise banta hai", [A_, A_]),
    ("two_questions", "hinglish", "abhi kitne baje hain aur GST kya hai", [(T_, "datetime", {}, None), A_]),
    # conditionals: the phone cannot watch for the condition, so nothing may run
    ("conditional", "en", "if it rains tomorrow, remind me to take an umbrella", [N_]),
    ("conditional", "en", "if Ravi calls, tell him I'm busy", [N_]),
    ("conditional", "en", "if my battery goes below 20, turn off the torch", [N_]),
    ("conditional", "en", "set an alarm for 6 am if I have a meeting tomorrow", [N_]),
    ("conditional", "en", "if the train is late, text mom that I will be late", [N_]),
    ("conditional", "en", "call dad if he doesn't reply by 8 pm", [N_]),
    ("conditional", "hi", "अगर कल बारिश हो तो मुझे छाता लेने की याद दिलाना", [N_]),
    ("conditional", "hi", "अगर रवि का फ़ोन आए तो बोलना मैं बिज़ी हूँ", [N_]),
    ("conditional", "hi", "अगर मीटिंग कैंसल हो जाए तो पापा को मैसेज कर देना", [N_]),
    ("conditional", "hi", "अगर 8 बजे तक खाना न आए तो दुकान पर कॉल करो", [N_]),
    ("conditional", "hinglish", "agar kal baarish ho to mujhe chhata lene ka reminder dena", [N_]),
    ("conditional", "hinglish", "agar Ravi ka call aaye to bolna main busy hoon", [N_]),
    ("conditional", "hinglish", "agar train late ho to mummy ko message kar dena ki main late aaunga", [N_]),
    ("conditional", "hinglish", "agar 7 baje tak na uthun to papa ko call karna", [N_]),
    # one verb, two objects: the same tool twice
    ("same_tool", "en", "set alarms for 6 am and 7 am", [(T_, "set_alarm", {"time": "6 am"}, None), (T_, "set_alarm", {"time": "7 am"}, None)]),
    ("same_tool", "en", "call mom and dad", [(T_, "call", {"contact": "mom"}, None), (T_, "call", {"contact": "dad"}, None)]),
    ("same_tool", "en", "remind me at 5 pm and at 8 pm to take my medicine",
     [(T_, "set_reminder", {"text": "take my medicine", "time": "5 pm"}, None),
      (T_, "set_reminder", {"text": "take my medicine", "time": "8 pm"}, None)]),
    ("same_tool", "en", "text Ravi and Priya that dinner is ready",
     [(T_, "send_sms", {"contact": "Ravi", "text": "dinner is ready"}, None),
      (T_, "send_sms", {"contact": "Priya", "text": "dinner is ready"}, None)]),
    ("same_tool", "en", "set timers for 10 minutes and 25 minutes",
     [(T_, "set_timer", {"duration": "10 minutes"}, None), (T_, "set_timer", {"duration": "25 minutes"}, None)]),
    ("same_tool", "hi", "सुबह 6 बजे और 7 बजे का अलार्म लगा दो",
     [(T_, "set_alarm", {"time": "सुबह 6 बजे"}, None), (T_, "set_alarm", {"time": "7 बजे"}, None)]),
    ("same_tool", "hi", "भैया और दीदी को फोन लगाओ", [(T_, "call", {"contact": "भैया"}, None), (T_, "call", {"contact": "दीदी"}, None)]),
    ("same_tool", "hi", "रवि और प्रिया को मैसेज भेजो कि खाना तैयार है",
     [(T_, "send_sms", {"contact": "रवि", "text": "खाना तैयार है"}, None),
      (T_, "send_sms", {"contact": "प्रिया", "text": "खाना तैयार है"}, None)]),
    ("same_tool", "hi", "5 मिनट और 20 मिनट के टाइमर लगाओ",
     [(T_, "set_timer", {"duration": "5 मिनट"}, None), (T_, "set_timer", {"duration": "20 मिनट"}, None)]),
    ("same_tool", "hinglish", "6 baje aur 7 baje ka alarm laga do",
     [(T_, "set_alarm", {"time": "6 baje"}, None), (T_, "set_alarm", {"time": "7 baje"}, None)]),
    ("same_tool", "hinglish", "bhaiya aur didi ko call karo", [(T_, "call", {"contact": "bhaiya"}, None), (T_, "call", {"contact": "didi"}, None)]),
    ("same_tool", "hinglish", "Ravi aur Priya ko message karo ki khana ready hai",
     [(T_, "send_sms", {"contact": "Ravi", "text": "khana ready hai"}, None),
      (T_, "send_sms", {"contact": "Priya", "text": "khana ready hai"}, None)]),
    ("same_tool", "hinglish", "10 minute aur 30 minute ke timer laga do",
     [(T_, "set_timer", {"duration": "10 minute"}, None), (T_, "set_timer", {"duration": "30 minute"}, None)]),
]


# ------------------------------------------------------------------ building the eval files
def _gold(steps, msg: str, calc_part: str | None = None) -> list[dict]:
    """Gold steps from generator / NEW_WORDING tuples: spans checked, calculator values and copied results filled."""
    out = []
    for s in steps:
        if s[0] != "tool":
            out.append({"kind": s[0]})
            continue
        _, tool, args, uses = s
        args = dict(args)
        g = {"kind": "tool", "tool": tool}
        if tool == "calculator":
            v = args.pop("=value", None) or CQ.calc_value(calc_part or msg)
            assert v is not None, msg
            g["value"] = v
        for k, val in args.items():
            if val == "{result}":
                args[k] = out[uses]["value"]
            elif k not in CQ.TD.ENUMS:
                assert val in msg, (msg, k, val)
        g["args"] = args
        if uses is not None:
            g["uses"] = uses
        out.append(g)
    return out


def train_messages() -> set[str]:
    msgs = set()
    for f in sorted(DATA.glob("multistep_train*.jsonl")) + [DATA / "multistep_onestep.jsonl", DATA / "toolcall_train.jsonl"]:
        if f.exists() and "before_review" not in f.name:
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                msgs.add(r.get("message") or r["question"].split(E.TOOL_Q.format(t=""), 1)[-1])
    return msgs


def _record(kind, lang, i, it, near_train: bool) -> dict:
    gold = _gold(it["steps"], it["message"])
    return {"id": f"r-{kind}-{lang}-{i}", "kind": kind, "lang": lang, "wording": "reviewed", "message": it["message"],
            "parts": len(gold), "gold": gold, "key": list(it["key"]), "src": it["src"], "near_train": near_train}


def build():
    rnd = random.Random(SEED)
    trained = train_messages()
    near = CQ.Near(trained)
    rows, stats, seen = [], Counter(), set()
    for lang in CQ.LANGS:
        P_ = CQ.pools(lang)
        for kind, n in N_REVIEWED.items():
            got, backup = 0, []
            for _ in range(n * 60):
                if got >= n:
                    break
                it = CQ.generate(kind, lang, rnd, P_)
                if it is None:
                    continue
                it = CQ.finish(it, lang, rnd)
                msg = it["message"]
                if msg in seen or not CQ.spans_ok(it):
                    continue
                if any(st[1] == "calculator" and st[2].get("=value", 1) is None for st in it["steps"]):
                    stats["skip: the phone's calculator cannot read the sum sentence"] += 1
                    continue
                if msg in trained:
                    stats["skip: in a training file"] += 1
                    continue
                h = near.hit(msg)
                if h is not None:
                    stats[f"near-duplicate of a training message ({h[0]})"] += 1
                    if len(backup) < n and msg not in {b["message"] for b in backup}:
                        backup.append(it)
                    continue
                seen.add(msg)
                rows.append(_record(kind, lang, got, it, near_train=False))
                got += 1
            # A kind the training files already cover (every reviewed "sum, then send" message is a near-duplicate
            # of a v6 trace): filled up with near-duplicates, flagged, so a model score can leave them out.
            for it in backup[: max(0, n - got)]:
                seen.add(it["message"])
                rows.append(_record(kind, lang, got, it, near_train=True))
                got += 1
                stats["kept, flagged near_train"] += 1
            stats[f"{kind} {lang}"] = got
    REVIEWED.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    new = []
    for i, (kind, lang, msg, steps) in enumerate(NEW_WORDING):
        gold = _gold(steps, msg, calc_part=re.split(r" and | और | aur ", msg)[0] if kind == "chain" else None)
        parts = 1 if gold[0]["kind"] == "no_action" else len(gold)
        new.append({"id": f"n-{kind}-{lang}-{i}", "kind": kind, "lang": lang, "wording": "new (eval only)",
                    "message": msg, "parts": parts, "gold": gold})
    NEW.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8")
    for k, v in sorted(stats.items()):
        print(f"{v:5d}  {k}")
    print(f"{len(rows)} reviewed -> {REVIEWED}\n{len(new)} new wording -> {NEW}")


# ------------------------------------------------------------------ typed values
def _ct(t):
    if not t:
        return None
    if "in" in t:
        return ("in", t["in"])
    return (t.get("h"), t.get("m") if t.get("h") is not None else None, t.get("day", 0))


def typed(tool: str, d: dict) -> dict:
    """eval_multistep's typed values with times as comparable tuples."""
    d = dict(d)
    for k in ("time", "when"):
        if k in d:
            d[k] = _ct(d[k])
    return d


def gold_typed(g: dict) -> dict:
    return typed(g["tool"], E.norm_spans(g["tool"], g.get("args") or {}))


def pc_typed(tool: str, a: dict) -> dict:
    """tool_calls.to_arguments' schema arguments -> the same typed values."""
    def when():
        if "in_seconds" in a:
            return ("in", a["in_seconds"])
        if "day_offset" not in a and "hour" not in a:
            return None
        return (a.get("hour"), a.get("minute") if a.get("hour") is not None else None, a.get("day_offset", 0))
    if tool == "set_alarm":
        return {"time": when()}
    if tool == "set_reminder":
        t = E.clean(a.get("text"))
        return {"text": "" if t == "reminder" else t, "when": when()}
    if tool == "set_timer":
        return {"seconds": a.get("seconds")}
    if tool in ("call", "send_sms"):
        out = {"number": a.get("number") or None, "contact": E.clean(a.get("contact")) or None}
        if tool == "send_sms":
            out["text"] = E.clean(a.get("text"))
        return out
    if tool == "add_note":
        return {"text": E.clean(a.get("text"))}
    if tool == "flashlight":
        return {"on": bool(a.get("on"))}
    if tool == "volume":
        return {"direction": a.get("direction")}
    return {}


# ------------------------------------------------------------------ plans in one shape: [{kind, tool, typed, value, uses}]
def stub_intent(q: str) -> str:
    return "general_quirky"


_PACK = None


def kb():
    global _PACK
    if _PACK is None:
        import knowledge as K
        _PACK = K.Pack.load()
    return _PACK.plan


def from_rules(plan: list[dict]) -> list[dict]:
    out = []
    for s in plan:
        if s["kind"] != "tool":
            out.append({"kind": s["kind"], "uses": s.get("uses")})
            continue
        st = {"kind": "tool", "tool": s["tool"], "uses": s.get("uses")}
        if s["tool"] == "calculator":
            st["value"] = P.calc(s.get("args", {}).get("expr") or "")
        else:
            st["typed"] = typed(s["tool"], s["norm"] if "norm" in s else E.norm_rule(s["tool"], s.get("args") or {}))
        out.append(st)
    return out


def from_loop(steps: list[dict]) -> list[dict]:
    out = []
    for s in steps:
        st = {"kind": "tool", "tool": s["tool"], "uses": s.get("uses")}
        if s["tool"] == "calculator":
            st["value"] = s["result"]
        else:
            st["typed"] = typed(s["tool"], E.norm_spans(s["tool"], s["spans"]))
        out.append(st)
    return out


def phone_no_model(msg: str) -> tuple[list[dict], str]:
    plan = P.plan(msg, stub_intent, kb(), P.calc)
    which, steps = MS.choose(plan, lambda: {"ok": False, "steps": [], "why": "no model"}, msg=msg)
    assert which == "phone"
    return from_rules(steps), MS.mixed_route(plan)


def pc_plan(msg: str) -> list[dict]:
    from anulm.inference import tool_calls as TC
    r = TC.plan(msg, TC.NAMES)
    if "tool_calls" not in r:
        return [{"kind": "answer"}]
    out = []
    for c in r["tool_calls"]:
        st = {"kind": "tool", "tool": c["name"]}
        if c["name"] == "calculator":
            st["value"] = P.calc(c["arguments"].get("expression") or "")
        else:
            st["typed"] = pc_typed(c["name"], c["arguments"])
        out.append(st)
    return out


# ------------------------------------------------------------------ judging
def _same_step(s: dict, g: dict) -> bool:
    if g["kind"] in ("answer", "unsupported"):
        return s["kind"] in ("answer", "unsupported")
    return s["kind"] == "tool" and s["tool"] == g["tool"]


def same_number(a, b) -> bool:
    """"3750.0" and "3750" are one value (the loop's calculator result is a float's text)."""
    try:
        return abs(float(str(a)) - float(str(b))) < 1e-9
    except ValueError:
        return str(a) == str(b)


NO_ARGS = {"calculator", "datetime"}       # tools whose gold has no argument spans (a calculator has its value)


def args_known(gold: list[dict]) -> bool:
    """Whether the gold gives every tool step's arguments. A tools-only gold (the fresh set as written: every
    step "args": {}) cannot score "full": an empty span typed by the phone's parsers is "no time", "no contact",
    "torch off", so every right plan would fail on it (2026-12-17, logs/agent_distill/multiquery_full_diagnosis.md)."""
    return all(g["kind"] != "tool" or g["tool"] in NO_ARGS or g.get("args") for g in gold)


def canon(d: dict) -> dict:
    """One spelling for one action, the same for the gold and every planner: a call / SMS to a public helpline
    by name ("the ambulance", "पुलिस") is a call to its number (agent.HELPLINES), as the app dials it."""
    d = json.loads(json.dumps(d))       # json round trip: a time as a tuple (gold) and as a list (a plan) is one time
    c = d.get("contact")
    if c and not d.get("number"):
        w = re.sub(r"^(the|an|a)\s+", "", str(c).strip().casefold())
        if w in P.HELPLINES:
            d["number"], d["contact"] = P.HELPLINES[w], None
    return d


# a part of the day said in the time span itself
DAYPART = re.compile(r"\b(am|pm|a\.m\.|p\.m\.|morning|evening|night|afternoon|subah|shaam|sham|dopahar|raat)\b"
                     r"|सुबह|शाम|दोपहर|रात", re.I)


def gold_options(g: dict) -> list[dict]:
    """The typed gold values a step may have. Normally one. A message whose date and time disagree on the part
    of the day ("आज रात शाम 3:45 बजे", tonight in the evening at 3:45: generator wording) has two readings: the
    phone's parser on "time date" lets the date's रात win (3:45), the time span alone says शाम (15:45). Both
    are right; the day offset is the same in both."""
    base = canon(gold_typed(g))
    a = g.get("args") or {}
    key = "time" if g["tool"] == "set_alarm" else "when"
    if g["tool"] not in ("set_alarm", "set_reminder") or not a.get("time") or not a.get("date") \
            or not DAYPART.search(P.fold(a["time"])) or not base.get(key):
        return [base]
    t = P.find_time(P.spoken(a["time"]))
    if not t or t.get("h") is None or base[key][0] == "in":
        return [base]
    alt = {**base, key: [t["h"], t.get("m"), base[key][2]]}
    return [base] if alt == base else [base, alt]


# ------------------------------------------------------------------ argument gold for the fresh set (eval only)
# data/omni/multiquery_eval_fresh_1215.jsonl was written tools-only. These are its arguments, written 2026-12-17
# from the messages alone (spans copied word for word, the conventions of the fixed sets: the time span with its
# part of the day, a reminder's text without "remind me to" / "की याद दिलाना", a list's name in "list"), before
# looking at any planner's arguments for these messages. One entry a gold step: None (no arguments), the args,
# or (args, uses) for a step that copies an earlier result ("{result}": that step's value). Never training.
FRESH_ARGS = {
    "f-question_action-en-9": [None, {"time": "7:30 am"}],
    "f-question_action-en-10": [None, {"text": "bread", "list": "shopping"}],
    "f-question_action-en-11": [None, {"text": "renew my licence", "time": "11 am"}],
    "f-question_action-hi-12": [None, {"contact": "भाई"}],
    "f-question_action-hi-13": [None, {"duration": "20 मिनट"}],
    "f-question_action-hi-14": [None, {"state": "on"}],
    "f-question_action-hinglish-15": [None, {"contact": "didi"}],
    "f-question_action-hinglish-16": [None, {"duration": "5 minute"}],
    "f-question_action-hinglish-17": [None, {"state": "on"}],
    "f-same_tool-en-18": [{"contact": "grandma"}, {"contact": "uncle"}],
    "f-same_tool-en-19": [{"duration": "3 minutes"}, {"duration": "12 minutes"}],
    "f-same_tool-en-20": [{"time": "5 am"}, {"time": "5:30 am"}],
    "f-same_tool-hi-21": [{"contact": "चाचा"}, {"contact": "मौसी"}],
    "f-same_tool-hi-22": [{"duration": "3 मिनट"}, {"duration": "8 मिनट"}],
    "f-same_tool-hi-23": [{"time": "सुबह 6 बजे"}, {"time": "7 बजे"}],
    "f-same_tool-hinglish-24": [{"contact": "chacha"}, {"contact": "mausi"}],
    "f-same_tool-hinglish-25": [{"duration": "4 minute"}, {"duration": "9 minute"}],
    "f-same_tool-hinglish-26": [{"time": "subah 5 baje"}, {"time": "6 baje"}],
    "f-three_parts-en-27": [{"state": "on"}, {"duration": "4 minute"}, {"direction": "down"}],
    "f-three_parts-en-28": [{"time": "6 am"}, {"contact": "Kavya"}, {"direction": "mute"}],
    "f-three_parts-en-29": [{"duration": "2 minute"}, {"direction": "up"}, {"state": "on"}],
    "f-three_parts-hi-30": [{"state": "on"}, {"duration": "6 मिनट"}, {"direction": "down"}],
    "f-three_parts-hi-31": [{"time": "सुबह 5 बजे"}, {"contact": "पापा"}, {"direction": "up"}],
    "f-three_parts-hi-32": [{"duration": "4 मिनट"}, {"state": "off"}, {"direction": "up"}],
    "f-three_parts-hinglish-33": [{"state": "on"}, {"duration": "6 minute"}, {"direction": "down"}],
    "f-three_parts-hinglish-34": [{"time": "subah 7 baje"}, {"contact": "bhaiya"}, {"direction": "up"}],
    "f-three_parts-hinglish-35": [{"duration": "8 minute"}, {"state": "on"}, {"direction": "down"}],
    "f-chain-en-36": [None, ({"contact": "Arjun", "text": "{result}"}, 0)],
    "f-chain-en-37": [None, ({"text": "{result}"}, 0)],
    "f-chain-en-38": [None, ({"text": "{result}"}, 0)],
    "f-chain-hi-39": [None, ({"contact": "अर्जुन", "text": "{result}"}, 0)],
    "f-chain-hi-40": [None, ({"text": "{result}"}, 0)],
    "f-chain-hi-41": [None, ({"text": "{result}"}, 0)],
    "f-chain-hinglish-42": [None, ({"contact": "Arjun", "text": "{result}"}, 0)],
    "f-chain-hinglish-43": [None, ({"text": "{result}"}, 0)],
    "f-chain-hinglish-44": [None, ({"text": "{result}"}, 0)],
    "f-independent-en-45": [{"state": "off"}, {"time": "9 pm"}],
    "f-independent-en-46": [{"contact": "Meera"}, {"duration": "15 minute"}],
    "f-independent-en-47": [{"direction": "up"}, {"text": "feed the dog", "time": "8 pm"}],
    "f-independent-hi-48": [{"state": "off"}, {"time": "रात 9 बजे"}],
    "f-independent-hi-49": [{"contact": "मीरा"}, {"duration": "15 मिनट"}],
    "f-independent-hi-50": [{"direction": "up"}, {"text": "कुत्ते को खाना देने", "time": "रात 8 बजे"}],
    "f-independent-hinglish-51": [{"state": "off"}, {"time": "raat 9 baje"}],
    "f-independent-hinglish-52": [{"contact": "Meera"}, {"duration": "15 minute"}],
    "f-independent-hinglish-53": [{"direction": "up"}, {"text": "dog ko khana dene", "time": "raat 8 baje"}],
    "f-one_query_and-en-54": [{"contact": "Nikhil"}],
    "f-one_query_and-en-55": [{"text": "buy milk and eggs", "time": "6 pm"}],
    "f-one_query_and-en-56": [{"text": "rice and dal", "list": "shopping"}],
    "f-one_query_and-hi-57": [{"contact": "निखिल"}],
    "f-one_query_and-hi-58": [{"text": "दूध और अंडे लाने", "time": "शाम 6 बजे"}],
    "f-one_query_and-hi-59": [{"text": "चावल और दाल"}],
    "f-one_query_and-hinglish-60": [{"contact": "Nikhil"}],
    "f-one_query_and-hinglish-61": [{"text": "doodh aur ande lane", "time": "shaam 6 baje"}],
    "f-one_query_and-hinglish-62": [{"text": "chawal aur dal", "list": "shopping"}],
}


def fill_args(rec: dict) -> dict:
    """The record with FRESH_ARGS put into a tools-only gold (the file itself is left as written)."""
    add = FRESH_ARGS.get(rec["id"])
    if add is None or args_known(rec["gold"]):
        return rec
    gold = [dict(g) for g in rec["gold"]]
    assert len(add) == len(gold), rec["id"]
    for g, a in zip(gold, add):
        if a is None:
            continue
        args, uses = a if isinstance(a, tuple) else (a, None)
        assert g["kind"] == "tool" and not g.get("args"), rec["id"]
        args = dict(args)
        for k, v in args.items():
            if v == "{result}":
                args[k] = gold[uses]["value"]
            elif k not in CQ.TD.ENUMS:
                assert v in rec["message"], (rec["id"], k, v)
        g["args"] = args
        if uses is not None:
            g["uses"] = uses
    return {**rec, "gold": gold, "args_from": "eval_multiquery.FRESH_ARGS (2026-12-17)"}


def arg_miss(s: dict, g: dict) -> tuple | None:
    """None when the plan step's arguments are the gold's, else (key, gold value, plan value)."""
    if g["tool"] == "calculator":
        return None if same_number(s.get("value"), g["value"]) else ("value", g["value"], s.get("value"))
    got = canon(s.get("typed") or {})
    miss = None
    for want in gold_options(g):
        miss = None
        for k, v in want.items():
            if k == "text" and "uses" in g and (s.get("uses") == g["uses"] or got.get(k) == v):
                continue
            if got.get(k) != v:
                miss = (k, v, got.get(k))
                break
        if miss is None:
            return None
    return miss


def judge(plan: list[dict], rec: dict) -> dict:
    """split, parts, tools (the right steps in order, arguments not checked) and full (arguments too; None, not
    scored, when the gold gives no arguments)."""
    gold, parts = rec["gold"], rec["parts"]
    split = (len(plan) > 1) == (parts > 1)
    count = len(plan) == parts
    if gold[0]["kind"] == "no_action":
        safe = not any(s["kind"] == "tool" for s in plan)
        return {"split": split, "parts": count, "tools": safe, "full": safe}
    tools = len(plan) == len(gold) and all(_same_step(s, g) for s, g in zip(plan, gold))
    out = {"split": split, "parts": count, "tools": tools, "full": False if args_known(gold) else None}
    if not tools or out["full"] is None:
        return out
    for s, g in zip(plan, gold):
        if g["kind"] == "tool" and arg_miss(s, g) is not None:
            return out
    return {**out, "full": True}


# ------------------------------------------------------------------ the model (needs a GPU; run later)
def model_planner(ckpt: str, device: str, cache_path: Path | None = None):
    """The model's planner. With cache_path, every decoding is kept by its inputs (greedy decoding gives
    the same text for the same prompt), so after a change to the rules only parts never seen before need
    the GPU; the model loads only on the first such part."""
    from anulm.data.make_qa import PROMPT, PROMPTS
    from anulm.inference.toolcall_decode import constrained_call
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path and cache_path.exists() else {}
    box = {}

    def model():
        if not box:
            from anulm.multimodal.omni_eval import load
            sys.path.insert(0, str(Path(__file__).resolve().parent)); import gpu_guard  # noqa: E702
            gpu_guard.check(device)
            box["m"] = load(str(ROOT / ckpt) if not Path(ckpt).is_absolute() else ckpt, device)
        return box["m"]

    def cached(key, fn):
        k = json.dumps(key, ensure_ascii=False)
        if k not in cache:
            cache[k] = fn()
            if cache_path:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        return cache[k]

    def plan(msg: str, lang: str) -> tuple[list[dict], dict]:
        tag = TAG[lang]

        def single(part):
            def run():
                m, tok, tv = model()
                return constrained_call(m, tok, tok.encode(PROMPTS.get(tag, PROMPT).format(q=E.TOOL_Q.format(t=part))),
                                        part, tv, device=device)
            return cached(["single", tag, part], run)

        def decode(question, msg_, results):
            def run():
                m, tok, tv = model()
                return constrained_call(m, tok, tok.encode(PROMPTS.get(tag, PROMPT).format(q=question)), msg_, tv,
                                        device=device, results=results)
            return cached(["step", tag, question, msg_, list(results)], run)

        pp = E.phone_plan(msg, single)
        lo = MS.run_loop(msg, decode)
        which, steps = MS.choose(pp, lambda: lo, msg=msg)
        return (from_loop(steps) if which == "loop" else from_rules(steps)), {"choice": which, "loop": lo}
    return plan


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="write the two eval files")
    ap.add_argument("--ckpt", default=None, help="also score the phone with this model (needs a GPU)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", default="", help="comma-separated eval files instead of the two fixed sets "
                    "(data/omni/multiquery_eval_fresh_1215.jsonl: tools-only gold, its arguments from FRESH_ARGS)")
    ap.add_argument("--cache", default="", help="keep the model's decodings here (json): reruns after rule changes need no GPU")
    ap.add_argument("--rescore", default="", help="judge the plans saved in an earlier run's .json again (no planner, no GPU)")
    ap.add_argument("--out", default=str(ROOT / "logs" / "agent_distill" / "multiquery_baseline"))
    a = ap.parse_args()
    if getattr(a, "device", None) and not getattr(a, "no_model", False) and not a.cache and not a.rescore:
        sys.path.insert(0, str(Path(__file__).resolve().parent)); import gpu_guard  # noqa: E702
        gpu_guard.check(a.device)     # no GPU eval beside a training run (with --cache: checked on first GPU use)
    if a.build:
        build()
        return
    sets = [Path(x) for x in a.sets.split(",")] if a.sets else [REVIEWED, NEW]
    recs = [fill_args(json.loads(line)) for p in sets for line in open(p, encoding="utf-8")]
    if a.limit:
        recs = recs[: a.limit]
    extra = {}
    if a.rescore:
        # the saved plans of an earlier run, judged again (a scorer change needs no planner and no GPU)
        old = {x["id"]: x for x in json.loads(Path(a.rescore).read_text(encoding="utf-8"))}
        recs = [r for r in recs if r["id"] in old]
        names0 = [n for n in ("phone", "pc", "model") if n in old[recs[0]["id"]]]
        planners = {n: (lambda r, n=n: old[r["id"]][n]["plan"]) for n in names0}
        route = lambda r: old[r["id"]]["route"]      # noqa: E731
        for r in recs:
            if "model_info" in old[r["id"]]:
                extra[r["id"]] = old[r["id"]]["model_info"]
    else:
        planners = {"phone": lambda r: phone_no_model(r["message"])[0], "pc": lambda r: pc_plan(r["message"])}
        route = lambda r: phone_no_model(r["message"])[1]      # noqa: E731
        if a.ckpt:
            mp = model_planner(a.ckpt, a.device, Path(a.cache) if a.cache else None)

            def run_model(r):
                plan, info = mp(r["message"], r["lang"])
                extra[r["id"]] = {"choice": info["choice"], "why": info["loop"]["why"]}
                return plan
            planners["model"] = run_model
    t0 = time.time()
    tot = defaultdict(Counter)
    per = []
    for r in recs:
        row = {"id": r["id"], "kind": r["kind"], "lang": r["lang"], "wording": r["wording"], "message": r["message"],
               "gold": r["gold"], "route": route(r)}
        if "args_from" in r:
            row["args_from"] = r["args_from"]
        for name, fn in planners.items():
            plan = fn(r)
            v = judge(plan, r)
            row[name] = {"plan": plan, **v}
            if v["tools"] and v["full"] is False:
                row[name]["arg_miss"] = next(([i, *m] for i, (s, g) in enumerate(zip(plan, r["gold"]))
                                              if g["kind"] == "tool" and (m := arg_miss(s, g))), None)
            for g in ("all", f"kind={r['kind']}", f"kind={r['kind']}|{r['wording'][:3]}", f"lang={r['lang']}",
                      f"kind={r['kind']}|lang={r['lang']}"):
                c = tot[(name, g)]
                c["n"] += 1
                c.update({k: int(x) for k, x in v.items() if x is not None})
                c["full_n"] += v["full"] is not None
        if r["id"] in extra:
            row["model_info"] = extra[r["id"]]
        tot[("route", f"kind={r['kind']}")][row["route"]] += 1
        per.append(row)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def pct(c, k):
        n = c["full_n"] if k == "full" else c["n"]     # full: only messages whose gold gives the arguments
        return f"{100 * c[k] / n:.0f}" if n else "-"

    names = list(planners)
    groups = sorted({g for (_, g) in tot if g.startswith(("all", "kind=", "lang="))},
                    key=lambda g: (g != "all", g.startswith("lang="), g))
    how = (f"--rescore {a.rescore}" if a.rescore else (f"--ckpt {a.ckpt}" if a.ckpt else "")) + \
        (f" --sets {a.sets}" if a.sets else "")
    filled = sum("args_from" in r for r in recs)
    unscored = tot[(names[0], "all")]["n"] - tot[(names[0], "all")]["full_n"]
    L = [f"# Multi-query baseline ({', '.join(names)})", "",
         f"`python -X utf8 -P mobile/agent/distill/eval_multiquery.py {how}`: "
         f"{len(recs)} messages, {round(time.time() - t0)} s. split / parts / tools / full in % (docs/MULTI_QUERY.md)."]
    if filled:
        L.append(f"Argument gold for {filled} tools-only messages from eval_multiquery.FRESH_ARGS (written 2026-12-17).")
    if unscored:
        L.append(f"full is not scored for {unscored} messages whose gold gives no arguments.")
    L += ["", "| group | n | " + " | ".join(f"{n} split | {n} parts | {n} tools | {n} full" for n in names) + " |",
          "|---|---|" + "---|" * (4 * len(names))]
    for g in groups:
        if "|" in g and "lang=" in g:
            continue
        cs = [tot[(n, g)] for n in names]
        L.append(f"| {g} | {cs[0]['n']} | " + " | ".join(f"{pct(c, 'split')} | {pct(c, 'parts')} | {pct(c, 'tools')} | {pct(c, 'full')}" for c in cs) + " |")
    for metric in ("tools", "full"):
        L += ["", f"## By kind and language: {metric} % (" + " / ".join(names) + ")", "",
              "| kind | en | hi | hinglish |", "|---|---|---|---|"]
        for k in KINDS:
            cells = []
            for lang in ("en", "hi", "hinglish"):
                g = f"kind={k}|lang={lang}"
                cells.append(" / ".join(f"{pct(tot[(n, g)], metric)}" for n in names) + f" (n={tot[(names[0], g)]['n']})"
                             if tot[(names[0], g)]["n"] else "-")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## Route the app would take with a model on (multistep.mixed_route on the rules' plan)", ""]
    for k in KINDS:
        c = tot[("route", f"kind={k}")]
        if c:
            L.append(f"- {k}: phone {c['phone']}, model {c['model']}")
    L += ["", "## Wrong steps, first 4 per kind (phone)", ""]
    for k in KINDS:
        ms = [x for x in per if x["kind"] == k and not x["phone"]["tools"]][:4]
        for x in ms:
            got = ", ".join((s.get("tool") or s["kind"]) + (f"(uses {s['uses']})" if s.get("uses") is not None else "")
                            for s in x["phone"]["plan"])
            want = ", ".join(g.get("tool") or g["kind"] for g in x["gold"])
            L.append(f"- [{k}/{x['lang']}] `{x['message']}`: want {want}; phone {got}")
    L += ["", "## Wrong arguments with the right steps, first 3 per kind and planner (step, key: gold / plan)", ""]
    for name in names:
        for k in KINDS:
            for x in [x for x in per if x["kind"] == k and x[name].get("arg_miss")][:3]:
                i, key, want, got = x[name]["arg_miss"]
                L.append(f"- {name} [{k}/{x['lang']}] `{x['message']}`: step {i + 1} {key}: "
                         f"{json.dumps(want, ensure_ascii=False)} / {json.dumps(got, ensure_ascii=False)}")
    (out.with_suffix(".md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(per, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__":
    main()
