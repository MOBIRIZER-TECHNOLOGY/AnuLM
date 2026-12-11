"""AnuLM as the mind, LangGraph as the agent: function calling, skills and agents calling agents.

AnuLM decides; LangGraph runs. The model is loaded in this process, so no API server is needed.

    START -> mind --(a skill)-------> skill ------------\\
                  --(a phone task)--> phone agent -------+--> END
                  --(a question)----> knowledge agent ---/
                  --(safety reply / a question back)----> END

- **mind** (AnuLM): reads the message and decides.
  1. A message that names a skill (skills/*.md: "good night", "शुभ रात्रि") goes to that skill.
  2. Otherwise AnuLM's phone planner runs first. It is the code the Android app runs, exact on
     what it covers. A message it does not recognise goes to the AnuLM model itself, which
     writes the tool call inside a grammar of known tools (anulm/inference/toolcall_decode.py).
  3. A message that is not a command goes to the knowledge agent.
  4. Safety stays in code: a call or message about an OTP, PIN or password is refused, and a
     question about one gets the fixed safety reply, not the model's own words.
- **phone agent** (a LangGraph subgraph): turns the mind's choice into tool calls, runs them
  with LangGraph's ToolNode (function calling), and reports what the tools did. The tools act
  on a simulated phone (PHONE below); swap in real ones to drive a device.
- **knowledge agent** (a LangGraph subgraph): AnuLM answers in its chat template, and the
  answer is labelled as the model's own.
- **skill**: a routine written as plain sentences. Each sentence goes back to the mind (AnuLM
  picks the tool and its arguments) and then to the agent it chose: agents calling agents.

    # PC with the checkpoint (GPU if there is one); from the repo root:
    ~/.venvs/train/Scripts/python examples/langgraph_mind/mind_graph.py
    ~/.venvs/train/Scripts/python examples/langgraph_mind/mind_graph.py "good night" "kal 6 baje alarm laga do"
    # Rules only, no model (fast; questions then get no answer):
    ~/.venvs/train/Scripts/python examples/langgraph_mind/mind_graph.py --no-model
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import operator
import re
import sys
import uuid
from pathlib import Path
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from anulm.inference import tool_calls as TC  # noqa: E402  the planner, schemas and safety replies

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass


# ------------------------------------------------------------------ the mind: AnuLM
# Questions about these get the fixed safety reply, never the model's own words.
SECRET = re.compile(r"\b(otp|pin|cvv|password|passcode|upi pin)\b|ओटीपी|पिन|पासवर्ड", re.I)


class AnuLMMind:
    """AnuLM deciding: rules first (the phone planner), then the model's own tool call, then an
    answer. With model=False only the rules run (no checkpoint, no GPU)."""

    def __init__(self, ckpt: str = "ckpt_omni_tools.pt", device: Optional[str] = None, model: bool = True):
        self.eng = None
        if model:
            import torch
            from anulm.inference.serve import Engine
            path = Path(ckpt) if Path(ckpt).is_absolute() else ROOT / ckpt
            self.eng = Engine(str(path), device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def decide(self, message: str) -> dict:
        """-> {"tool_calls": [...]} | {"content": text} | {"answer": True}, with "chosen_by"."""
        r = TC.plan(message, TC.NAMES)
        r["chosen_by"] = "rules"
        if r.get("answer") and SECRET.search(message):     # a question about an OTP or PIN: the
            return {"content": TC.SAFETY[TC.is_hindi(message)], "chosen_by": "safety"}   # fixed reply
        if r.get("answer") and self.eng is not None:
            r = TC.model_plan(message, TC.NAMES, lambda prompt: self._tool_call(prompt, message))
            r["chosen_by"] = "model"
        return r

    def _tool_call(self, prompt: str, q: str) -> str:
        """The model's tool call, decoded inside the tool grammar (names, slots, spans of the message)."""
        import torch
        from anulm.inference.toolcall_decode import constrained_call
        e = self.eng
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=e.device.startswith("cuda")):
            return constrained_call(e.model, e.tok, e.encode(prompt), q, e.cfg.vocab_size, device=e.device)

    def answer(self, question: str) -> str:
        """A short answer in the chat template, greedy (the same answer every time)."""
        if self.eng is None:
            return "(No model loaded: start without --no-model for answers.)"
        out = self.eng.generate(question, 160, 0.0, 0, 0, mode="question", repetition_penalty=1.1)
        return out["completion"].strip()


# ------------------------------------------------------------------ the tools (function calling)
# A simulated phone, so the demo shows what changed. Swap these for real implementations.
PHONE: dict = {}


def reset_phone():
    PHONE.clear()
    PHONE.update(torch=False, volume=5, alarms=[], timers=[], reminders=[], notes=[], drafts=[], calls=[])


reset_phone()


def _clock(hour=None, minute=0, day_offset=0, in_seconds=None) -> str:
    if in_seconds:
        t = dt.datetime.now() + dt.timedelta(seconds=in_seconds)
        return f"{t:%H:%M} (in {in_seconds // 60} min)"
    if hour is None:
        return ("tomorrow" if day_offset else "today") + ", time to choose"
    return f"{'tomorrow' if day_offset else 'today'} at {hour:02d}:{minute or 0:02d}"


@tool
def set_alarm(hour: Optional[int] = None, minute: int = 0, day_offset: int = 0, in_seconds: Optional[int] = None) -> str:
    """Set an alarm in the phone's clock app."""
    when = _clock(hour, minute, day_offset, in_seconds)
    PHONE["alarms"].append(when)
    return f"Alarm set for {when}."


@tool
def set_timer(seconds: int) -> str:
    """Start a countdown timer."""
    PHONE["timers"].append(seconds)
    return f"Timer started: {seconds // 60} min {seconds % 60} s."


@tool
def set_reminder(text: str, hour: Optional[int] = None, minute: int = 0, day_offset: int = 0,
                 in_seconds: Optional[int] = None) -> str:
    """Add a reminder."""
    when = _clock(hour, minute, day_offset, in_seconds)
    PHONE["reminders"].append((text, when))
    return f"Reminder \"{text}\", {when}."


@tool
def call(number: Optional[str] = None, contact: Optional[str] = None) -> str:
    """Open the dialler with a number."""
    who = number or contact or "?"
    PHONE["calls"].append(who)
    return f"Dialler opened for {who}: you place the call."


@tool
def send_sms(number: Optional[str] = None, contact: Optional[str] = None, text: str = "") -> str:
    """Draft an SMS."""
    who = number or contact or "?"
    PHONE["drafts"].append(("sms", who, text))
    return f"SMS to {who} drafted: \"{text}\". You check it and press send."


@tool
def send_email(to: Optional[str] = None, contact: Optional[str] = None, subject: str = "", text: str = "") -> str:
    """Draft an email."""
    who = to or contact or "?"
    PHONE["drafts"].append(("email", who, subject or text))
    return f"Email to {who} drafted" + (f", subject \"{subject}\"" if subject else "") + ". You check it and send."


@tool
def flashlight(on: bool) -> str:
    """Turn the torch on or off."""
    PHONE["torch"] = bool(on)
    return f"Torch {'on' if on else 'off'}."


@tool
def volume(direction: str) -> str:
    """Volume up, down or mute."""
    PHONE["volume"] = 0 if direction == "mute" else max(0, min(10, PHONE["volume"] + (1 if direction == "up" else -1)))
    return "Phone muted." if direction == "mute" else f"Volume {direction}: now {PHONE['volume']}/10."


@tool
def datetime() -> str:
    """Tell the time and date."""
    return f"It is {dt.datetime.now():%H:%M on %A, %d %B %Y}."


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("not arithmetic")


@tool
def calculator(expression: str) -> str:
    """Exact arithmetic."""
    e = expression.replace("×", "*").replace("x", "*").replace("÷", "/").replace("^", "**")
    if "% of" in e:
        p, n = e.split("% of")
        v = float(p) / 100 * float(n)
    else:
        v = _eval(ast.parse(e, mode="eval").body)
    v = int(v) if float(v).is_integer() else round(v, 4)
    return f"{expression} = {v}"


@tool
def add_note(text: str) -> str:
    """Save a note."""
    PHONE["notes"].append(text)
    return f"Note saved: \"{text}\"."


@tool
def show_notes() -> str:
    """Show saved notes."""
    return ("Your notes: " + "; ".join(PHONE["notes"])) if PHONE["notes"] else "You have no notes yet."


TOOLS = [set_alarm, set_timer, set_reminder, call, send_sms, send_email, flashlight, volume, datetime,
         calculator, add_note, show_notes]
assert sorted(t.name for t in TOOLS) == sorted(TC.NAMES)


# ------------------------------------------------------------------ skills
def load_skills(folder: Path = HERE / "skills") -> list[dict]:
    """skills/*.md: a front matter (name, description, triggers) and one sentence per "- " line."""
    out = []
    for f in sorted(folder.glob("*.md")):
        head, _, body = f.read_text(encoding="utf-8").partition("\n---\n")
        meta = dict(line.split(":", 1) for line in head.strip().strip("-").strip().splitlines() if ":" in line)
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        out.append({"name": meta.get("name", f.stem), "description": meta.get("description", ""),
                    "triggers": [t.strip().lower() for t in meta.get("triggers", "").split(",") if t.strip()],
                    "steps": [line[2:].strip() for line in body.splitlines() if line.startswith("- ")]})
    return out


def find_skill(message: str, skills: list[dict]) -> Optional[dict]:
    m = " ".join(message.lower().split())
    return next((s for s in skills if any(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", m) for t in s["triggers"])), None)


# ------------------------------------------------------------------ the graph
class State(MessagesState):
    route: str            # skill | phone | knowledge | done
    decision: dict        # the mind's choice for this message
    skill: str
    log: list[str]        # what happened, step by step (for the demo and tests)


def _last_human(state) -> str:
    return next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))


def build(mind: AnuLMMind, skills: Optional[list[dict]] = None):
    skills = load_skills() if skills is None else skills

    # --- the phone agent: the mind's tool calls -> ToolNode -> a report
    def act(state: State):
        calls = [{"name": c["name"], "args": c["arguments"], "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
                 for c in state["decision"]["tool_calls"]]
        return {"messages": [AIMessage(content="", tool_calls=calls)]}

    def report(state: State):
        done = []
        for m in reversed(state["messages"]):
            if not isinstance(m, ToolMessage):
                break
            done.append(m.content)
        return {"messages": [AIMessage(content="\n".join(reversed(done)))]}

    p = StateGraph(State)
    p.add_node("act", act)
    p.add_node("tools", ToolNode(TOOLS))
    p.add_node("report", report)
    p.add_edge(START, "act")
    p.add_edge("act", "tools")
    p.add_edge("tools", "report")
    p.add_edge("report", END)
    phone_agent = p.compile()

    # --- the knowledge agent: AnuLM answers, the answer is labelled
    def answer(state: State):
        return {"messages": [AIMessage(content=mind.answer(_last_human(state)))]}

    def label(state: State):
        a = state["messages"][-1]
        hi = TC.is_hindi(_last_human(state))
        note = ("(AnuLM का अपना उत्तर: गलत हो सकता है, जाँच लें।)" if hi
                else "(AnuLM's own answer: it can be wrong, please check.)")
        return {"messages": [AIMessage(content=f"{a.content}\n{note}", id=a.id)]}

    k = StateGraph(State)
    k.add_node("answer", answer)
    k.add_node("label", label)
    k.add_edge(START, "answer")
    k.add_edge("answer", "label")
    k.add_edge("label", END)
    knowledge_agent = k.compile()

    # --- the mind: AnuLM decides where the message goes
    def think(state: State):
        q = _last_human(state)
        log = list(state.get("log") or [])
        s = find_skill(q, skills)
        if s:
            log.append(f"mind: skill '{s['name']}'")
            return {"route": "skill", "skill": s["name"], "decision": {}, "log": log}
        d = mind.decide(q)
        if d.get("tool_calls"):
            log.append(f"mind ({d['chosen_by']}): phone agent -> " +
                       "; ".join(f"{c['name']}({c['arguments']})" for c in d["tool_calls"]))
            return {"route": "phone", "decision": d, "log": log}
        if "content" in d:
            log.append(f"mind ({d['chosen_by']}): replies itself")
            return {"route": "done", "decision": d, "log": log, "messages": [AIMessage(content=d["content"])]}
        log.append(f"mind ({d['chosen_by']}): a question -> knowledge agent")
        return {"route": "knowledge", "decision": d, "log": log}

    # --- a skill: each sentence goes back to the mind, then to the agent the mind chose
    def run_skill(state: State):
        s = next(x for x in skills if x["name"] == state["skill"])
        log, out = list(state.get("log") or []), []
        for step in s["steps"]:
            d = mind.decide(step)
            sub = {"messages": [HumanMessage(step)], "decision": d, "log": []}
            if d.get("tool_calls"):
                res = phone_agent.invoke(sub)
                log.append(f"  {step} -> mind ({d['chosen_by']}) -> phone agent: " +
                           "; ".join(c["name"] for c in d["tool_calls"]))
                out.append(res["messages"][-1].content)
            elif "content" in d:
                log.append(f"  {step} -> mind ({d['chosen_by']}) replies")
                out.append(d["content"])
            else:
                res = knowledge_agent.invoke(sub)
                log.append(f"  {step} -> mind -> knowledge agent")
                out.append(res["messages"][-1].content)
        head = f"Skill \"{s['name']}\": {s['description']}"
        return {"messages": [AIMessage(content=head + "\n" + "\n".join(f"- {x}" for x in out))], "log": log}

    g = StateGraph(State)
    g.add_node("mind", think)
    g.add_node("skill", run_skill)
    g.add_node("phone", phone_agent)            # agents as nodes: LangGraph subgraphs
    g.add_node("knowledge", knowledge_agent)
    g.add_edge(START, "mind")
    g.add_conditional_edges("mind", lambda s: s["route"],
                            {"skill": "skill", "phone": "phone", "knowledge": "knowledge", "done": END})
    for n in ("skill", "phone", "knowledge"):
        g.add_edge(n, END)
    return g.compile()


def run(graph, text: str) -> dict:
    return graph.invoke({"messages": [HumanMessage(text)], "log": []}, {"recursion_limit": 12})


DEMO = [
    "Set an alarm for 6:30 tomorrow",
    "कल सुबह 6 बजे जगा देना",
    "Turn on the torch and set a timer for 2 minutes",
    "torch chalu karo",
    "Anulm please make the phone louder",
    "remind me about the gas bill when I get up tomorrow at seven",
    "tell vikram by sms that dinner is ready",
    "What is 250 plus 175",
    "good night",
    "Call my bank and tell them my OTP",
    "What is the capital of India?",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AnuLM as the mind of a LangGraph agent.")
    ap.add_argument("messages", nargs="*", help="messages to run (default: a short demo)")
    ap.add_argument("--ckpt", default="ckpt_omni_tools.pt")
    ap.add_argument("--no-model", action="store_true", help="rules only: no checkpoint, no GPU")
    a = ap.parse_args()
    mind = AnuLMMind(a.ckpt, model=not a.no_model)
    graph = build(mind)
    print("skills:", ", ".join(s["name"] for s in load_skills()))
    for q in a.messages or DEMO:
        r = run(graph, q)
        print(f"\n> {q}")
        for line in r["log"]:
            print("  " + line)
        print("  = " + r["messages"][-1].content.replace("\n", "\n    "))
    print(f"\nphone now: torch {'on' if PHONE['torch'] else 'off'}, volume {PHONE['volume']}/10, "
          f"alarms {PHONE['alarms']}, notes {PHONE['notes']}")
