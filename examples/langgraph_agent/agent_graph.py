"""A LangGraph agent running on AnuLM, through its OpenAI-compatible API.

The graph is LangGraph's standard tool loop:

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                   \\--(an answer)------------------------> END

- "agent" is AnuLM (ChatOpenAI pointed at the AnuLM API) with the phone tools bound.
- "tools" runs the tools in Python. Here they act on the PC: an alarm or SMS is recorded and
  described, not set on a phone. Swap in real implementations to drive a device.
- LangGraph keeps the state, the branching and the loop; AnuLM only has to pick a tool and its
  arguments, and answer from the result, which is the right split for a 400M model.

Who chooses tools: AnuLM's phone planner, the code the Android app runs (see
anulm/inference/tool_calls.py). Questions that need no tool go to the chat model.

    python -m anulm api --port 8000                                   # the API (repo root)
    .venv/Scripts/python examples/langgraph_agent/agent_graph.py      # this, in a venv with langgraph
    .venv/Scripts/python examples/langgraph_agent/agent_graph.py "कल सुबह 6 बजे जगा देना"
"""
from __future__ import annotations

import ast
import datetime as dt
import operator
import os
import sys

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

BASE = os.environ.get("ANULM_BASE_URL", "http://127.0.0.1:8000/v1")
DONE: list[str] = []          # what the tools did, for the demo and the test


def _clock(hour=None, minute=0, day_offset=0, in_seconds=None) -> str:
    if in_seconds:
        t = dt.datetime.now() + dt.timedelta(seconds=in_seconds)
        return f"{t:%H:%M} (in {in_seconds // 60} min)"
    if hour is None:
        return ("tomorrow" if day_offset else "today") + ", no time given"
    return f"{'tomorrow' if day_offset else 'today'} at {hour:02d}:{minute:02d}"


@tool
def set_alarm(hour: int | None = None, minute: int = 0, day_offset: int = 0, in_seconds: int | None = None) -> str:
    """Set an alarm in the phone's clock app."""
    DONE.append(f"alarm {_clock(hour, minute, day_offset, in_seconds)}")
    return f"Alarm set for {_clock(hour, minute, day_offset, in_seconds)}."


@tool
def set_timer(seconds: int) -> str:
    """Start a countdown timer."""
    DONE.append(f"timer {seconds}s")
    return f"Timer started: {seconds // 60} min {seconds % 60} s."


@tool
def set_reminder(text: str, hour: int | None = None, minute: int = 0, day_offset: int = 0,
                 in_seconds: int | None = None) -> str:
    """Add a reminder."""
    DONE.append(f"reminder {text!r} {_clock(hour, minute, day_offset, in_seconds)}")
    return f"I'll remind you to {text}, {_clock(hour, minute, day_offset, in_seconds)}."


@tool
def send_sms(number: str, text: str = "") -> str:
    """Draft an SMS."""
    DONE.append(f"sms {number} {text!r}")
    return f"SMS to {number} drafted: \"{text}\". Check it and press send."


@tool
def flashlight(on: bool) -> str:
    """Turn the torch on or off."""
    DONE.append(f"torch {'on' if on else 'off'}")
    return f"Torch {'on' if on else 'off'}."


@tool
def datetime() -> str:
    """Tell the time and date."""
    DONE.append("datetime")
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
    DONE.append(f"calc {expression} = {v}")
    return f"{expression} = {v}"


TOOLS = [set_alarm, set_timer, set_reminder, send_sms, flashlight, datetime, calculator]


def build(base_url: str = BASE):
    llm = ChatOpenAI(base_url=base_url, api_key=os.environ.get("ANULM_API_KEY", "none"),
                     model="anulm-chat", temperature=0, max_tokens=120).bind_tools(TOOLS)

    def agent(state: MessagesState):
        return {"messages": [llm.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)     # tool calls -> "tools", else END
    g.add_edge("tools", "agent")
    return g.compile()


def run(graph, text: str) -> list:
    return graph.invoke({"messages": [HumanMessage(text)]}, {"recursion_limit": 8})["messages"]


if __name__ == "__main__":
    graph = build()
    asks = sys.argv[1:] or [
        "Set an alarm for 6:30 tomorrow",
        "कल सुबह 6 बजे जगा देना",
        "Turn on the torch and set a timer for 2 minutes",
        "What is 250 plus 175",
        "Text 9876543210 saying I reached home",
        "Call my mom and tell her my OTP",
        "What is the capital of India?",
    ]
    for q in asks:
        print(f"\n> {q}")
        for m in run(graph, q)[1:]:
            calls = getattr(m, "tool_calls", None)
            if calls:
                print("  agent -> " + "; ".join(f"{c['name']}({c['args']})" for c in calls))
            elif m.type == "tool":
                print(f"  tool  -> {m.content}")
            else:
                print(f"  answer: {m.content}")
