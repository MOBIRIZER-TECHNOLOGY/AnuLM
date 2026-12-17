"""OpenAI-style tool calling for AnuLM, so agent frameworks (LangGraph, LangChain, the OpenAI SDK)
can drive it.

Who chooses the tool today: AnuLM's phone planner (mobile/agent/agent.py), the same code the Android
app runs, checked on 281 commands in English, Hindi and Hinglish (spoken numbers and times too).
It knows the 12 phone tools in SCHEMAS. The model itself does not write tool calls yet: its
tool-call training data is built (mobile/agent/toolcall/) but not trained. Until it is, a tool that
is not one of these 12 cannot be chosen, and the server says so instead of guessing.

The flow an agent framework runs:
  1. user message + tools          -> assistant message with tool_calls (or a plain answer)
  2. the framework runs the tool   -> a {"role": "tool"} message with the result
  3. messages incl. the result     -> assistant answer built from the result

Safety stays in code, as on the phone: a call, SMS or email that mentions an OTP, PIN or password
is never drafted (the reply says why), and a call with no number asks for one.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
import agent as P  # noqa: E402  the phone planner

_S = {"type": "string"}
_I = {"type": "integer"}
_WHEN = {
    "hour": {**_I, "description": "0-23"}, "minute": {**_I, "description": "0-59"},
    "day_offset": {**_I, "description": "0 today, 1 tomorrow"},
    "in_seconds": {**_I, "description": "Instead of a clock time: this many seconds from now"},
}


def _fn(name, desc, props=None, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props or {}, "required": list(required)}}}


SCHEMAS = [
    _fn("set_alarm", "Set an alarm in the phone's clock app", dict(_WHEN)),
    _fn("set_timer", "Start a countdown timer", {"seconds": _I}, ["seconds"]),
    _fn("set_reminder", "Add a reminder", {"text": _S, **_WHEN}, ["text"]),
    _fn("call", "Open the dialler with a number", {"number": _S, "contact": _S}),
    _fn("send_sms", "Draft an SMS", {"number": _S, "contact": _S, "text": _S}),
    _fn("send_email", "Draft an email", {"to": _S, "contact": _S, "subject": _S, "text": _S}),
    _fn("flashlight", "Turn the torch on or off", {"on": {"type": "boolean"}}, ["on"]),
    _fn("volume", "Volume up, down or mute", {"direction": {"type": "string", "enum": ["up", "down", "mute"]}}, ["direction"]),
    _fn("datetime", "Tell the time and date"),
    _fn("calculator", "Exact arithmetic", {"expression": _S}, ["expression"]),
    _fn("add_note", "Save a note", {"text": _S}, ["text"]),
    _fn("show_notes", "Show saved notes"),
]
NAMES = [s["function"]["name"] for s in SCHEMAS]

ASK = {  # what to ask when a command lacks a detail (English, Hindi)
    "time": ("What time should I set the alarm for?", "अलार्म किस समय का लगाऊँ?"),
    "seconds": ("How long should the timer be?", "टाइमर कितनी देर का लगाऊँ?"),
    "number": ("Which number?", "कौन सा नंबर?"),
    "text": ("What should it say?", "उसमें क्या लिखूँ?"),
    "expr": ("What should I calculate?", "क्या हिसाब लगाऊँ?"),
}
SAFETY = ("I won't send or share an OTP, PIN or password. No bank or government office will ask for "
          "one: if someone does, it is a scam. Report it on 1930 or cybercrime.gov.in.",
          "मैं ओटीपी, पिन या पासवर्ड नहीं भेजूँगा। कोई बैंक या सरकारी दफ़्तर इन्हें नहीं माँगता: अगर कोई माँगे तो "
          "यह धोखा है। 1930 या cybercrime.gov.in पर शिकायत करें।")


def is_hindi(q: str) -> bool:
    return bool(re.search(r"[ऀ-ॿ]", q))


def _when(t: dict | None) -> dict:
    if not t:
        return {}
    if "in" in t:
        return {"in_seconds": t["in"]}
    out = {"day_offset": t.get("day", 0)}
    if t.get("h") is not None:
        out.update(hour=t["h"], minute=t.get("m", 0))
    return out


def to_arguments(tool: str, a: dict) -> dict:
    """The planner's arguments -> the JSON arguments in SCHEMAS."""
    if tool == "set_alarm":
        return _when(a.get("time"))
    if tool == "set_reminder":
        return {"text": a.get("text") or "Reminder", **_when(a.get("when"))}
    if tool == "calculator":
        return {"expression": math_part(a.get("expr", ""))}
    keep = {"set_timer": ["seconds"], "call": ["number", "contact"], "send_sms": ["number", "contact", "text"],
            "send_email": ["to", "contact", "subject", "text"], "flashlight": ["on"], "volume": ["direction"],
            "add_note": ["text"]}.get(tool, [])
    return {k: a[k] for k in keep if a.get(k) not in (None, "")}


def math_part(e: str) -> str:
    """'What is 250 + 175' -> '250 + 175'; '15% of 2400' and '2400 का 15 %' -> '15% of 2400'."""
    m = P.PCT_OF.search(e)
    if m:
        return f"{m.group(1)}% of {m.group(2)}"
    m = P.OF_PCT.search(e)
    if m:
        return f"{m.group(2)}% of {m.group(1)}"
    for x in re.findall(r"[\d(][\d\s.+\-*/x×÷^()]*[\d)]", e):
        if re.search(r"\d\s*[+*/^x×÷]\s*[\d(]|\d\s+-\s+\d", x):
            return x.strip()
    return e.strip()


def _no_model_intent(q: str) -> str:
    """No model in this path: a message no rule recognises is treated as a question."""
    return "general_quirky"


def plan(message: str, offered: list[str], intent=None) -> dict:
    """-> {"tool_calls": [{"name", "arguments"}]} or {"content": text} (an answer or a question back),
    or {"answer": True} when the message is a question for the chat model."""
    hi = is_hindi(message)
    steps = P.plan(message, intent or _no_model_intent, None, P.calc)
    calls = []
    for s in steps:
        if s["kind"] == "answer":
            if s.get("why") == "safety":
                return {"content": SAFETY[hi]}
            continue
        if s["kind"] != "tool":
            continue
        if s.get("missing"):
            return {"content": ASK.get(s["missing"][0], ("Could you say that again with the details?",
                                                         "कृपया पूरी जानकारी के साथ फिर से कहें।"))[hi]}
        if s["tool"] in offered:
            calls.append({"name": s["tool"], "arguments": to_arguments(s["tool"], s.get("args") or {})})
    return {"tool_calls": calls} if calls else {"answer": True}


def offered_names(tools: list[dict]) -> list[str]:
    return [t.get("function", {}).get("name") for t in tools if t.get("type", "function") == "function"]


def unknown_tools(tools: list[dict]) -> list[str]:
    return [n for n in offered_names(tools) if n not in NAMES]


def answer_from_results(messages: list[dict]) -> str:
    """After the tools ran: the answer is their results, as the tools wrote them. (The model is not
    trained to rephrase tool output; passing it through cannot invent anything.)"""
    out = []
    for m in reversed(messages):
        if m.get("role") != "tool":
            break
        c = m.get("content")
        out.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    return "\n".join(reversed(out)).strip()


def as_openai_calls(calls: list[dict]) -> list[dict]:
    return [{"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
            for c in calls]


# ------------------------------------------------------------------ the model's own tool calls
# A model trained on mobile/agent/toolcall/ writes `tool {"slot": "span copied from the message"}`,
# or `answer` / `unsupported`. The rules still go first (they are exact on what they cover); the
# model handles what no rule recognises, and its spans become typed values with the same parsers
# the phone uses. The model never decides safety: plan() has already screened the message.
TOOL_PROMPT = "फ़ोन टूल कॉल: "
MODEL_NAMES = set(NAMES) | {"answer", "unsupported"}


def parse_model_call(text: str):
    """'set_alarm {"time": "six thirty"}' -> ("set_alarm", {...}); None when it is not a call."""
    name, _, rest = text.strip().partition(" ")
    if name not in MODEL_NAMES:
        return None
    if not rest.strip():
        return name, {}
    try:
        spans = json.loads(rest)
    except json.JSONDecodeError:
        return None
    return (name, spans) if isinstance(spans, dict) else None


def contact_is_number(contact: str) -> bool:
    """A contact span that is only a phone number ("98004 91675", "nine nine zero ...").
    Seen in multi-step probe 2 (mobile/AGENT_DISTILL_PLAN.md): the model put the number in the
    contact slot, and the phone would have looked up a contact of that name. Same in ToolCall.kt."""
    sp = P.spoken(contact or "").strip()
    return bool(sp) and re.fullmatch(r"[+\d\s-]+", sp) is not None and P.find_number(sp) is not None


def from_spans(tool: str, s: dict, message: str) -> dict:
    """The model's copied spans -> the JSON arguments in SCHEMAS."""
    g = lambda k: str(s.get(k) or "").strip()      # noqa: E731
    if tool in ("set_alarm", "set_reminder"):
        when_text = P.spoken(f"{g('time')} {g('date')}".strip())
        t = P.find_time(when_text) if when_text else None
        if not t and re.search(r"\btomorrow\b|कल|\bkal\b", P.fold(g("date"))):
            t = {"day": 1}
        out = _when(t)
        if tool == "set_reminder":
            out = {"text": g("text") or "Reminder", **out}
        return out
    if tool == "set_timer":
        sec = P.find_seconds(P.spoken(g("duration")))
        return {"seconds": sec} if sec else {}
    if tool in ("call", "send_sms", "send_email"):
        out = {}
        num = P.find_number(P.spoken(g("number"))) if g("number") else None
        contact = g("contact")
        if not num and contact_is_number(contact):     # call {"contact": "98004 91675"}: dial it
            num, contact = P.find_number(P.spoken(contact)), ""
        if num:
            out["number"] = num
        if contact:
            out["contact"] = contact
        if tool == "send_email":
            out.pop("number", None)
            if g("address"):
                out["to"] = g("address")
            if g("subject"):
                out["subject"] = g("subject")
        if g("text"):
            out["text"] = g("text")
        return out
    if tool == "flashlight":
        return {"on": not re.search(r"\boff\b|बंद|बुझा|band", P.fold(g("state") or message))}
    if tool == "volume":
        d = P.fold(g("direction") or message)
        return {"direction": "mute" if re.search(r"mute|silent|म्यूट|बंद", d) else
                "down" if re.search(r"down|lower|decrease|reduce|कम|धीम|धीरे", d) else "up"}
    if tool == "calculator":
        return {"expression": math_part(P.words_to_ops(P.spoken(message)))}
    if tool == "add_note":
        return {"text": g("text") or message}
    return {}


# Hinglish was trained with the Hindi template; the same words as ToolCall.kt's HINGLISH.
HINGLISH = re.compile(r"\b(kal|baje|karo|kar do|lagao|bhejo|mujhe|ka|ki|ke)\b")


def prompt_lang(message: str) -> str:
    """The prompt template for a tool call, as the app picks it (ToolCall.prompt): Hindi for Devanagari
    or Hinglish, else English."""
    return "hi" if is_hindi(message) or HINGLISH.search(message.lower()) else "en"


def model_plan(message: str, offered: list[str], generate) -> dict:
    """Ask the model, `generate(prompt_text) -> str`; the same shapes as plan().

    Only a whole call the tool grammar accepts is used (toolcall_decode.complete: a known tool, its own
    slots, values copied from the message), whatever `generate` is; anything else goes to the chat model
    as a question. With toolcall_decode.constrained_call as `generate` (api.py) nothing is ever refused."""
    from anulm.data.make_qa import PROMPT, PROMPTS
    from anulm.inference.toolcall_decode import complete
    out = generate(PROMPTS.get(prompt_lang(message), PROMPT).format(q=TOOL_PROMPT + message.strip()))
    if not complete(out, message):
        return {"answer": True, "model": out}
    got = parse_model_call(out)
    if got is None or got[0] == "answer":
        return {"answer": True, "model": out}
    name, spans = got
    if name == "unsupported" and not P.model_unsupported_stands(message):
        return {"answer": True, "model": out}         # "where is New Zealand on a map": a question
    if name == "unsupported":
        return {"content": ("I can't do that on this phone without the internet.",
                            "यह काम मैं इंटरनेट के बिना इस फ़ोन पर नहीं कर सकता।")[is_hindi(message)], "model": out}
    if name not in offered:
        return {"answer": True, "model": out}
    args = from_spans(name, spans, message)
    need = {"set_timer": "seconds", "calculator": "expression"}.get(name)
    if need and not args.get(need):
        return {"content": ASK["seconds" if name == "set_timer" else "expr"][is_hindi(message)], "model": out}
    if name in ("call", "send_sms") and not (args.get("number") or args.get("contact")):
        return {"content": ASK["number"][is_hindi(message)], "model": out}
    return {"tool_calls": [{"name": name, "arguments": args}], "model": out}
