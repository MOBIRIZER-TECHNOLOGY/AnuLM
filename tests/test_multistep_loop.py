"""The phone's multi-step loop, reference version (mobile/agent/multistep.py; Agent.kt ports it).

The model writes one call at a time. After each call the app works out that step's result (a fixed
string from the step's own arguments, "torch on", "alarm 20:00", the sum's value), adds it to the
prompt as "नतीजा i: tool = value" and asks again, until the model says `done` or 3 steps are written.
Working out a result does nothing to the phone, so the whole plan is made before anything acts and
the person sees it first. The mixed planner keeps the phone's own plan for plain two-action commands.

    python -X utf8 -m tests.test_multistep_loop
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
import multistep as M       # noqa: E402
import compose_traces as C  # noqa: E402

SUM = "18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो"
TWO = "Please turn on the flashlight and set a reminder for 9:15 pm to take my medicine."


def scripted(answers):
    """A stand-in model: the answers in order; records the prompts it was given."""
    seen = []

    def decode(question, msg, results):
        seen.append((question, list(results)))
        return answers[len(seen) - 1]
    return decode, seen


# ---- results: the same strings the training traces were built with

def test_results_are_the_training_strings():
    assert M.step_result("flashlight", {"state": "on"}, TWO) == "torch on"
    assert M.step_result("set_alarm", {"time": "8 pm"}, "alarm at 8 pm") == "alarm 20:00"
    assert M.step_result("set_timer", {"duration": "10 minutes"}, "timer") == "timer 600 s"
    assert M.step_result("calculator", {}, SUM) == "27000"
    assert M.step_result("set_alarm", {}, "x") is None            # an alarm with no time cannot run
    assert M.step_result("calculator", {}, "7 percent of 1500") == "105"   # not "105." (float noise)


def test_compose_uses_the_same_results():
    assert C.run is M.step_result


# ---- the loop

def test_the_loop_feeds_each_result_back_and_stops_at_done():
    decode, seen = scripted(["calculator", 'send_sms {"contact": "पत्नी", "text": "27000"}', "done"])
    out = M.run_loop(SUM, decode)
    assert out["ok"] and [s["tool"] for s in out["steps"]] == ["calculator", "send_sms"]
    assert seen[0][0] == "फ़ोन टूल कॉल: " + SUM and seen[0][1] == []
    assert seen[1][0].endswith("\nनतीजा 1: calculator = 27000") and seen[1][1] == ["27000"]
    assert seen[2][0].endswith("\nनतीजा 2: send_sms = sms draft opened")


def test_a_value_copied_from_a_result_uses_that_step():
    decode, _ = scripted(["calculator", 'send_sms {"contact": "पत्नी", "text": "27000"}', "done"])
    steps = M.run_loop(SUM, decode)["steps"]
    assert "uses" not in steps[0] and steps[1]["uses"] == 0


def test_the_loop_stops_after_three_steps():
    decode, seen = scripted(['volume {"direction": "down"}'] * 5)
    out = M.run_loop("lower the volume", decode)
    assert not out["ok"] and len(out["steps"]) == 3 and len(seen) == 4    # the 4th call may only say done
    assert out["why"] == "no done after 3 steps"


def test_a_step_that_cannot_run_ends_the_loop():
    decode, _ = scripted(['set_alarm {"date": "tomorrow"}', "done"])
    out = M.run_loop("wake me tomorrow", decode)
    assert not out["ok"] and out["why"].startswith("step 1")


def test_answer_or_nonsense_is_not_a_plan():
    for first in ("answer", "unsupported", "not a call"):
        decode, _ = scripted([first])
        assert not M.run_loop(TWO, decode)["ok"]


def test_done_first_is_not_a_plan():
    decode, _ = scripted(["done"])
    assert not M.run_loop(TWO, decode)["ok"]


# ---- the mixed planner: the phone's plan for plain two-action commands, the model for the rest

def test_mixed_keeps_the_phone_plan_for_two_independent_actions():
    plan = [{"kind": "tool", "tool": "volume", "args": {"direction": "down"}},
            {"kind": "tool", "tool": "set_alarm", "args": {"time": {"h": 8, "m": 45}}}]
    assert M.mixed_route(plan) == "phone"


def test_mixed_asks_the_model_when_a_step_uses_a_result():
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 * 30"}},
            {"kind": "tool", "tool": "add_note", "args": {"text": ""}, "uses": 0}]
    assert M.mixed_route(plan) == "model"


def test_mixed_asks_the_model_when_the_phone_did_not_split():
    assert M.mixed_route([{"kind": "tool", "tool": "volume", "args": {"direction": "down"}}]) == "model"
    assert M.mixed_route([{"kind": "answer"}]) == "model"


def test_mixed_asks_the_model_when_a_split_part_is_not_a_tool():
    plan = [{"kind": "tool", "tool": "flashlight", "args": {"on": True}}, {"kind": "answer", "why": "model"}]
    assert M.mixed_route(plan) == "model"


def test_mixed_asks_the_model_when_a_step_computes_a_result():
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 * 30"}},
            {"kind": "tool", "tool": "add_note", "args": {"text": "the answer"}}]
    assert M.mixed_route(plan) == "model"


# ---- choosing the plan: the loop's plan only when it has two or more steps

PHONE_TWO = [{"kind": "tool", "tool": "volume", "args": {"direction": "down"}},
             {"kind": "tool", "tool": "set_alarm", "args": {"time": {"h": 8, "m": 45}}}]
PHONE_ONE = [{"kind": "tool", "tool": "set_alarm", "args": {"time": {"h": 7, "m": 0}}}]


def test_choose_keeps_the_phone_plan_for_plain_two_action_commands_without_asking_the_model():
    asked = []
    got = M.choose(PHONE_TWO, lambda: asked.append(1) or {"ok": True, "steps": [{}, {}], "why": ""})
    assert got == ("phone", PHONE_TWO) and not asked


def test_choose_takes_a_loop_plan_of_two_steps():
    loop = {"ok": True, "steps": [{"tool": "calculator"}, {"tool": "add_note"}], "why": ""}
    assert M.choose(PHONE_ONE, lambda: loop) == ("loop", loop["steps"])


def test_choose_keeps_the_phone_plan_when_the_loop_has_one_step_or_fails():
    # a single command or a question behaves exactly as before the loop existed
    for loop in ({"ok": True, "steps": [{"tool": "set_alarm"}], "why": ""},
                 {"ok": False, "steps": [], "why": "step 1 is not a tool call: answer"}):
        assert M.choose(PHONE_ONE, lambda: loop) == ("phone", PHONE_ONE)


def test_choose_refuses_a_loop_plan_that_repeats_a_tool():
    # "पापा को कॉल कर दो" -> call, call: the model never learned to stop after one step. No training
    # trace uses a tool twice (compose skips same-tool pairs), so a repeat is always a mistake.
    for tools in (["call", "call"], ["set_timer", "volume", "set_timer"]):
        loop = {"ok": True, "steps": [{"tool": t} for t in tools], "why": ""}
        assert M.choose(PHONE_ONE, lambda: loop) == ("phone", PHONE_ONE)


def main():
    import traceback
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}")
            print("        " + "".join(traceback.format_exception_only(type(e), e)).rstrip())
    print(f"\n{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
