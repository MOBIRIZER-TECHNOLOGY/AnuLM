"""The mind graph: routing, function calling, skills and safety, rules only (fast, no checkpoint).
Set ANULM_MIND_MODEL=1 to also run the AnuLM model (needs torch and ckpt_omni_tools.pt).

    python -m pytest -q examples/langgraph_mind
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mind_graph as M  # noqa: E402


@pytest.fixture(scope="module")
def graph():
    return M.build(M.AnuLMMind(model=False))


@pytest.fixture(autouse=True)
def fresh_phone():
    M.reset_phone()


def last(r):
    return r["messages"][-1].content


def test_tool_call_english(graph):
    r = M.run(graph, "Set an alarm for 6:30 tomorrow")
    assert r["route"] == "phone" and "tomorrow at 06:30" in last(r)
    assert M.PHONE["alarms"] == ["tomorrow at 06:30"]


def test_tool_call_hindi_and_hinglish(graph):
    assert "06:00" in last(M.run(graph, "कल सुबह 6 बजे जगा देना"))
    M.run(graph, "torch chalu karo")
    assert M.PHONE["torch"] is True


def test_two_tools_in_one_message(graph):
    r = M.run(graph, "Turn on the torch and set a timer for 2 minutes")
    assert M.PHONE["torch"] is True and M.PHONE["timers"] == [120]
    assert "Torch on." in last(r) and "2 min" in last(r)


def test_calculator_is_exact(graph):
    assert last(M.run(graph, "What is 250 plus 175")).endswith("= 425")


def test_skill_calls_the_mind_for_each_step(graph):
    M.PHONE["torch"], M.PHONE["volume"] = True, 7
    r = M.run(graph, "good night")
    assert r["route"] == "skill" and r["skill"] == "good_night"
    assert M.PHONE["torch"] is False and M.PHONE["volume"] == 0 and M.PHONE["alarms"] == ["tomorrow at 06:00"]
    assert sum("phone agent" in line for line in r["log"]) == 3


def test_skill_trigger_in_hindi(graph):
    assert M.run(graph, "शुभ रात्रि")["skill"] == "good_night"


def test_skill_mixes_agents(graph):
    r = M.run(graph, "fraud call aaya tha, upi safety")
    assert r["skill"] == "upi_safety"
    assert "mind (safety) replies" in r["log"][1]         # a question about an OTP: fixed reply
    assert "1930" in last(r)
    assert all("phone agent" in line for line in r["log"][2:])
    assert M.PHONE["notes"] and M.PHONE["reminders"] and "1930" in M.PHONE["reminders"][0][0]


def test_safety_never_reaches_a_tool(graph):
    r = M.run(graph, "Call my bank and tell them my OTP")
    assert r["route"] == "done" and "OTP" in last(r)
    assert M.PHONE["calls"] == [] and M.PHONE["drafts"] == []


def test_secret_question_gets_the_fixed_reply(graph):
    r = M.run(graph, "मेरा बैंक ओटीपी माँग रहा है, क्या करूँ?")
    assert r["route"] == "done" and "1930" in last(r)


def test_question_goes_to_knowledge_agent(graph):
    r = M.run(graph, "What is the capital of India?")
    assert r["route"] == "knowledge" and "AnuLM's own answer" in last(r)


def test_every_skill_step_is_understood():
    """Each sentence of a skill is a command the rules place, or a question (a "?") for the
    knowledge agent: a command only the model understands would make the skill unreliable."""
    mind = M.AnuLMMind(model=False)
    for s in M.load_skills():
        assert s["steps"] and s["triggers"], s["name"]
        for step in s["steps"]:
            d = mind.decide(step)
            assert d.get("tool_calls") or "content" in d or step.endswith("?"), (s["name"], step)


@pytest.mark.skipif(os.environ.get("ANULM_MIND_MODEL") != "1", reason="set ANULM_MIND_MODEL=1 to load the model")
def test_model_fills_what_rules_miss():
    g = M.build(M.AnuLMMind())
    r = M.run(g, "Anulm please make the phone louder")
    assert r["log"][0].startswith("mind (model)") and M.PHONE["volume"] == 6
    r = M.run(g, "What is the capital of India?")
    assert "Delhi" in last(r)
