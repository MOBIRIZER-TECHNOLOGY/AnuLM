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


def test_a_step_outside_the_grammar_is_not_a_call():
    # run_loop reads a step only when the tool grammar accepts it whole (toolcall_decode.complete):
    # an invented value, a result copied into a non-text slot, a cut-off call (logs/toolcall_format).
    for bad in ('send_sms {"contact": "माँ", "text": "27000"}', 'send_sms {"contact": "27000"}',
                'send_sms {"contact": "पत्नी", "text": "270'):
        decode, _ = scripted(["calculator", bad, "done"])
        out = M.run_loop(SUM, decode)
        assert not out["ok"] and "not a tool call" in out["why"], bad
        assert [s["tool"] for s in out["steps"]] == ["calculator"]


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


def test_choose_keeps_the_phone_plan_for_plain_two_action_commands_when_the_loop_differs():
    asked = []
    got = M.choose(PHONE_TWO, lambda: asked.append(1) or {"ok": True, "steps": [{"tool": "volume"}, {"tool": "set_timer"}], "why": ""})
    assert got == ("phone", PHONE_TWO) and asked


# ---- the phone route: the loop's plan when its tools are exactly the phone's
# (v6_miss_analysis.md: the rules split such commands well but their arguments are weaker: reminder
# text keeping the time, "a note saying ...", a lost contact, a helpline number for a named contact)

def lstep(tool, spans, uses=None):
    s = {"tool": tool, "spans": spans, "result": M.step_result(tool, spans, "x")}
    if uses is not None:
        s["uses"] = uses
    return s


PHONE_CALL_REMIND = [{"kind": "tool", "tool": "call", "args": {"contact": "", "number": "1930"}},
                     {"kind": "tool", "tool": "set_reminder", "args": {"text": "5:30 to pay the bill", "when": {"h": 17, "m": 30}}}]
LOOP_CALL_REMIND = [lstep("call", {"contact": "the landlord"}),
                    lstep("set_reminder", {"text": "pay the bill", "time": "5:30"})]


def test_choose_takes_the_loop_plan_on_the_phone_route_when_the_tools_are_the_same():
    loop = {"ok": True, "steps": LOOP_CALL_REMIND, "why": ""}
    assert M.mixed_route(PHONE_CALL_REMIND) == "phone"
    assert M.choose(PHONE_CALL_REMIND, lambda: loop) == ("loop", LOOP_CALL_REMIND)


def test_choose_keeps_the_phone_plan_when_the_loop_tools_differ_in_any_way():
    for steps in ([LOOP_CALL_REMIND[1], LOOP_CALL_REMIND[0]],                      # order swapped
                  [LOOP_CALL_REMIND[0], lstep("add_note", {"text": "pay the bill"})],  # another tool
                  LOOP_CALL_REMIND + [lstep("volume", {"direction": "up"})],        # a step added
                  LOOP_CALL_REMIND[:1]):                                            # a step dropped
        assert M.choose(PHONE_CALL_REMIND, lambda: {"ok": True, "steps": steps, "why": ""}) == ("phone", PHONE_CALL_REMIND)


def test_choose_keeps_the_phone_plan_when_the_same_tools_loop_did_not_finish():
    # a step the phone's parsers cannot use ends the loop (ok False), as does no `done`
    for loop in ({"ok": False, "steps": LOOP_CALL_REMIND[:1], "why": "step 2 cannot run: set_reminder"},
                 {"ok": False, "steps": LOOP_CALL_REMIND, "why": "no done after 3 steps"}):
        assert M.choose(PHONE_CALL_REMIND, lambda: loop) == ("phone", PHONE_CALL_REMIND)


def test_choose_keeps_the_phone_plan_when_a_same_tools_loop_step_is_empty():
    # step_result accepts a call with no one to call and a note with no text; the phone's plan had them
    for bad in ([lstep("call", {}), LOOP_CALL_REMIND[1]],
                [lstep("call", {"contact": " "}), LOOP_CALL_REMIND[1]],
                [LOOP_CALL_REMIND[0], lstep("set_reminder", {"time": "5:30"})]):
        assert M.choose(PHONE_CALL_REMIND, lambda: {"ok": True, "steps": bad, "why": ""}) == ("phone", PHONE_CALL_REMIND)
    phone = [{"kind": "tool", "tool": "flashlight", "args": {"on": True}},
             {"kind": "tool", "tool": "add_note", "args": {"text": "a note saying buy milk"}}]
    for text, which in (("", "phone"), ("buy milk", "loop")):
        steps = [lstep("flashlight", {"state": "on"}), lstep("add_note", {"text": text})]
        assert M.choose(phone, lambda: {"ok": True, "steps": steps, "why": ""})[0] == which
    phone = [{"kind": "tool", "tool": "send_sms", "args": {"contact": "", "number": "112"}},
             {"kind": "tool", "tool": "volume", "args": {"direction": "down"}}]
    for spans, which in (({"text": "on my way"}, "phone"), ({"contact": "Sunita", "text": "on my way"}, "loop"),
                         ({"number": "98765 43210"}, "loop")):
        steps = [lstep("send_sms", spans), lstep("volume", {"direction": "down"})]
        assert M.choose(phone, lambda: {"ok": True, "steps": steps, "why": ""})[0] == which


def test_choose_keeps_the_phone_plan_when_a_same_tools_loop_step_uses_a_result():
    # the phone split it into steps that use nothing earlier; a loop that links them reads it otherwise
    steps = [LOOP_CALL_REMIND[0], lstep("set_reminder", {"text": "dialler opened", "time": "5:30"}, uses=0)]
    assert M.choose(PHONE_CALL_REMIND, lambda: {"ok": True, "steps": steps, "why": ""}) == ("phone", PHONE_CALL_REMIND)


def test_choose_takes_the_loop_plan_on_the_phone_route_when_one_tool_has_two_objects():
    # "call Papa and call Mummy" (P1): the same tool twice with different arguments is a real plan
    phone = [{"kind": "tool", "tool": "call", "args": {"contact": "papa"}},
             {"kind": "tool", "tool": "call", "args": {"contact": "mummy"}}]
    steps = [lstep("call", {"contact": "Papa"}), lstep("call", {"contact": "Mummy"})]
    assert M.mixed_route(phone) == "phone"
    assert M.choose(phone, lambda: {"ok": True, "steps": steps, "why": ""}) == ("loop", steps)


def test_choose_keeps_the_phone_plan_when_the_loop_repeats_a_step_exactly():
    # "call Papa" -> call Papa, call Papa: the model failing to stop, whatever the case of the name
    phone = [{"kind": "tool", "tool": "call", "args": {"contact": "papa"}},
             {"kind": "tool", "tool": "call", "args": {"contact": "mummy"}}]
    steps = [lstep("call", {"contact": "Papa"}), lstep("call", {"contact": "papa "})]
    assert M.choose(phone, lambda: {"ok": True, "steps": steps, "why": ""}) == ("phone", phone)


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
    # the same tool with the same arguments, in any case or spacing, is a repeat too
    loop = {"ok": True, "steps": [lstep("call", {"contact": "Papa"}), lstep("call", {"contact": " papa"})], "why": ""}
    assert M.choose(PHONE_ONE, lambda: loop) == ("phone", PHONE_ONE)


def test_choose_takes_a_loop_plan_that_repeats_a_tool_with_other_arguments():
    # P1: "set alarms for 6 am and 7 am", "mummy aur papa ko call karo"
    for steps in ([lstep("set_alarm", {"time": "6 am"}), lstep("set_alarm", {"time": "7 am"})],
                  [lstep("call", {"contact": "mummy"}), lstep("call", {"contact": "papa"})],
                  [lstep("set_timer", {"duration": "10 minutes"}), lstep("volume", {"direction": "up"}),
                   lstep("set_timer", {"duration": "25 minutes"})]):
        loop = {"ok": True, "steps": steps, "why": ""}
        assert M.choose(PHONE_ONE, lambda: loop) == ("loop", steps)


# ---- conditionals (P5): nothing runs, and the loop is not asked

def test_choose_never_asks_the_loop_about_a_conditional():
    cond = [{"kind": "unsupported", "why": "conditional", "q": "if it rains, remind me to take an umbrella"}]
    asked = []
    loop = lambda: asked.append(1) or {"ok": True, "steps": [lstep("set_reminder", {"text": "take an umbrella"}),  # noqa: E731
                                                              lstep("flashlight", {"state": "on"})], "why": ""}
    assert M.choose(cond, loop) == ("phone", cond) and not asked
    # a conditional the rules answered (no tool in it) is not handed to the loop either
    ans = [{"kind": "answer", "why": "model", "q": "agar Ravi ka call aaye to bolna main busy hoon"}]
    assert M.choose(ans, loop, msg="agar Ravi ka call aaye to bolna main busy hoon") == ("phone", ans) and not asked


# ---- the calculator's value from its own part of the message (P7)

def test_the_sum_is_computed_from_the_calculator_step_s_own_part():
    msg = "what is 12 times 8 and text it to Ravi, then what is 20% of 500"
    assert M.step_result("calculator", {}, msg) == "96"
    assert M.step_result("calculator", {}, msg, k=1) == "100"
    decode, seen = scripted(["calculator", 'send_sms {"contact": "Ravi", "text": "96"}', "calculator", "done"])
    out = M.run_loop(msg, decode)
    assert [s["result"] for s in out["steps"]] == ["96", "sms draft opened", "100"] and out["steps"][1]["uses"] == 0
    # a message that is only the sum still reads as a whole ("sum of 5 and 7": "and" is not a join)
    assert M.step_result("calculator", {}, "what is the sum of 5 and 7") == "12"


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


def test_choose_keeps_one_note_when_the_loop_splits_a_list():
    # phone model_tools m10 (2026-12-15): "find all names starting with A and make a list" -> note, note
    phone = [{"kind": "tool", "tool": "add_note", "args": {"text": "names"}}]
    loop = {"ok": True, "why": "", "steps": [{"tool": "add_note", "spans": {"text": "names with A"}},
                                             {"tool": "add_note", "spans": {"text": "a list"}}]}
    assert M.choose(phone, lambda: loop)[0] == "phone"


def test_a_question_for_the_message_is_its_text():
    import agent as A
    plan = lambda q: [s.get("tool") or s["kind"] for s in A.plan(q, intent=lambda m: "weather_query", calc=A.calc)]
    assert plan("माँ को ईमेल करें और पूछें कि मौसम कैसा है") == ["send_email"]       # phone model_tools m19
    assert plan("Ravi ko message karo aur pucho ki kab aayega") == ["send_sms"]
    assert plan("set an alarm for 6 am and turn on the torch") == ["set_alarm", "flashlight"]


def test_multi_query_rules_2026_12_15():
    import agent as A
    plan = lambda q: [s.get("tool") or s["kind"] for s in A.plan(q, intent=lambda m: "general_quirky", calc=A.calc)]
    assert plan("time kya hua hai aur kal mausam kaisa rahega") == ["datetime", "unsupported"]
    assert plan("what should I wear in this weather") == ["answer"]
    assert plan("15 मिनट का काउंटडाउन लगा दो") == ["set_timer"]
    assert plan("2 minute aur 7 minute ke timer laga do") == ["set_timer", "set_timer"]
    assert plan("what is GST and who is the finance minister") == ["answer", "answer"]
    assert plan("how does malaria spread and how do I stop it") == ["answer"]       # a follow-up stays whole
    assert plan("call Sunil and tell him the meeting moved") == ["call"]
    t = A.plan("remind me to buy milk next Monday at seven o'clock", intent=lambda m: "general_quirky", calc=A.calc)[0]
    assert t["args"]["text"] == "buy milk"


def test_a_loop_with_a_contact_that_is_no_person_is_not_taken():
    assert M.odd_contact([{"tool": "send_sms", "spans": {"contact": "आज की"}}])
    assert M.odd_contact([{"tool": "send_sms", "spans": {"contact": "9 times 1500"}}])
    assert not M.odd_contact([{"tool": "send_sms", "spans": {"contact": "Neha"}}])
    phone = [{"kind": "tool", "tool": "calculator", "args": {}}, {"kind": "tool", "tool": "datetime", "args": {}}]
    loop = {"ok": True, "why": "", "steps": [{"tool": "calculator", "spans": {}}, {"tool": "send_sms", "spans": {"contact": "time", "text": "52"}}]}
    assert M.choose(phone, lambda: loop)[0] == "phone"


def test_multi_query_rules_fresh_misses_2026_12_15():
    import agent as A
    plan = lambda q: [s.get("tool") or s["kind"] for s in A.plan(q, intent=lambda m: "general_quirky", calc=A.calc)]
    assert plan("torch on karo, 3 minute ka timer lagao aur volume badhao") == ["flashlight", "set_timer", "volume"]
    assert plan("send a text to 9876543210 saying hi, I am late") == ["send_sms"]          # a comma inside a message
    assert plan("Sunil ko call karo aur bolo gaadi tayyar hai") == ["call"]
    assert plan("set timers for 2 minutes and 6 minutes") == ["set_timer", "set_timer"]
    assert plan("set a timer for one hour and thirty minutes") == ["set_timer"]           # one timer
    assert plan("मेरी लिस्ट में नमक और चीनी जोड़ो") == ["add_note"]
    assert plan("Calculate 18% of 3200 and save it as a note") == ["calculator", "add_note"]
    assert A.conditional("when I get home, call mom") and A.conditional("ghar pahunchun to mummy ko call karna")
    assert not A.conditional("when is my alarm")
