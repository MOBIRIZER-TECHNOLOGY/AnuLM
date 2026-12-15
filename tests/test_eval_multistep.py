"""Scoring for the multi-step baselines (mobile/agent/distill/eval_multistep.py; AGENT_DISTILL_PLAN.md,
Phase 3c). No model and no data: the rules are real, the model is a stand-in.

A plan is right when it does the same actions as the gold trace, compared as typed values after the
phone's own parsers (the same alarm time, number, contact and text), not as the same words.

    python -X utf8 -m tests.test_eval_multistep
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
import eval_multistep as E  # noqa: E402


def trace(message, answers, results):
    """Rows as compose_traces.py writes them: step k sees the results of steps before it."""
    rows = []
    for k, a in enumerate(answers):
        lines = [f"नतीजा {i + 1}: {results[i][0]} = {results[i][1]}" for i in range(k)]
        rows.append({"message": message, "question": "\n".join(["फ़ोन टूल कॉल: " + message] + lines),
                     "answer": a, "step": k + 1, "lang": "en", "tool": a.split(" ")[0]})
    return rows


ALARM = trace("Lower the volume first, and then set an alarm for quarter to nine.",
              ['volume {"direction": "down"}', 'set_alarm {"time": "quarter to nine"}', "done"],
              [("volume", "volume down"), ("set_alarm", "alarm 08:45")])
REMIND = trace("Please turn on the flashlight and set a reminder for 9:15 pm to take my medicine.",
               ['flashlight {"state": "on"}', 'set_reminder {"text": "take my medicine", "time": "9:15 pm"}', "done"],
               [("flashlight", "torch on"), ("set_reminder", "reminder 21:15")])
NOTE = trace("Calculate 125 multiplied by 30, and write it down.",
             ["calculator", 'add_note {"text": "3750"}', "done"],
             [("calculator", "3750"), ("add_note", "note saved")])


# ---- gold steps as typed values

def test_spans_become_typed_values():
    assert E.norm_spans("set_alarm", {"time": "quarter to nine"})["time"] == {"h": 8, "m": 45, "day": 0}
    assert E.norm_spans("set_timer", {"duration": "45 minutes"}) == {"seconds": 2700}
    assert E.norm_spans("volume", {"direction": "down"}) == {"direction": "down"}
    assert E.norm_spans("flashlight", {"state": "off"}) == {"on": False}
    assert E.norm_spans("call", {"number": "98765 43210"}) == {"number": "9876543210", "contact": None}
    assert E.norm_spans("call", {"contact": "Rahul"}) == {"number": None, "contact": "rahul"}


def test_a_number_in_the_contact_slot_scores_as_the_number():
    # mirrors tool_calls.from_spans and ToolCall.args: the phone dials it
    assert E.norm_spans("call", {"contact": "98004 91675"}) == E.norm_spans("call", {"number": "98004 91675"})


def test_rule_arguments_become_the_same_typed_values():
    assert E.norm_rule("set_alarm", {"time": {"h": 8, "m": 45, "day": 0}}) == \
        E.norm_spans("set_alarm", {"time": "quarter to nine"})
    assert E.norm_rule("set_timer", {"seconds": 2700}) == E.norm_spans("set_timer", {"duration": "45 minutes"})
    assert E.norm_rule("flashlight", {"on": True}) == E.norm_spans("flashlight", {"state": "on"})


def test_gold_steps_mark_a_copied_result():
    g = E.gold_steps(NOTE)
    assert [s["tool"] for s in g] == ["calculator", "add_note"]
    assert g[0]["result"] == "3750"
    assert g[1]["ref"] == {"text"}           # the note's text is step 1's result


# ---- whole plans

def test_the_rules_get_the_alarm_trace_right():
    assert E.judge(E.rules_plan(ALARM[0]["message"]), E.gold_steps(ALARM)) == {"tools": True, "full": True}


def test_a_wrong_reminder_text_is_wrong_in_full_only():
    # the rules keep "9:15 pm to take my medicine" as the text: right tools, wrong action
    assert E.judge(E.rules_plan(REMIND[0]["message"]), E.gold_steps(REMIND)) == {"tools": True, "full": False}


def test_a_note_of_the_answer_counts_when_the_plan_uses_the_result():
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 * 30"}},
            {"kind": "tool", "tool": "add_note", "args": {"text": ""}, "uses": 0}]
    assert E.judge(plan, E.gold_steps(NOTE)) == {"tools": True, "full": True}


def test_a_wrong_sum_is_wrong():
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 + 30"}},
            {"kind": "tool", "tool": "add_note", "args": {"text": ""}, "uses": 0}]
    assert E.judge(plan, E.gold_steps(NOTE)) == {"tools": True, "full": False}


def test_a_missing_step_is_wrong():
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 * 30"}},
            {"kind": "answer"}]
    assert E.judge(plan, E.gold_steps(NOTE)) == {"tools": False, "full": False}


# ---- the phone today: rules, else the model's single-step call on that part

def test_the_phone_falls_back_to_the_model_for_a_part_no_rule_reads():
    asked = []

    def model(part):
        asked.append(part)
        return 'add_note {"text": "it"}' if "write" in part else "answer"
    plan = E.phone_plan(NOTE[0]["message"], model)
    assert [s.get("tool") for s in plan if s["kind"] == "tool"] == ["calculator", "add_note"]
    assert asked and all("write" in p or "Calculate" in p for p in asked)
    assert plan[1].get("uses") == 0            # "it": the previous result, as in agent.plan


# ---- the model on the multi-step format, one row at a time

def test_model_rows_are_scored_as_typed_values():
    gold = {r["step"]: r for r in ALARM}
    assert E.row_ok(gold[1], 'volume {"direction": "down"}')
    assert E.row_ok(gold[2], 'set_alarm {"time": "8:45"}')            # other words, same alarm
    assert not E.row_ok(gold[2], 'set_alarm {"time": "9"}')
    assert E.row_ok(gold[3], "done")
    assert not E.row_ok(gold[3], "answer")


def test_model_trace_needs_every_row():
    answers = {1: 'volume {"direction": "down"}', 2: 'set_alarm {"time": "quarter to nine"}', 3: "done"}
    assert E.model_trace(ALARM, lambda r: answers[r["step"]]) == {"steps": [True, True, True], "full": True}
    answers[3] = "answer"
    assert E.model_trace(ALARM, lambda r: answers[r["step"]])["full"] is False


# ---- the closed loop (multistep.run_loop) scored against the gold rows

def test_a_closed_loop_plan_with_the_same_calls_is_right():
    out = {"ok": True, "why": "", "steps": [{"tool": "volume", "spans": {"direction": "down"}},
                                            {"tool": "set_alarm", "spans": {"time": "8:45"}}]}
    assert E.loop_ok(out, ALARM)
    out["steps"][1]["spans"] = {"time": "9"}
    assert not E.loop_ok(out, ALARM)


def test_a_closed_loop_plan_needs_every_call_and_done():
    one = {"ok": True, "why": "", "steps": [{"tool": "volume", "spans": {"direction": "down"}}]}
    assert not E.loop_ok(one, ALARM)
    unfinished = {"ok": False, "why": "no done after 3 steps",
                  "steps": [{"tool": "volume", "spans": {"direction": "down"}},
                            {"tool": "set_alarm", "spans": {"time": "8:45"}}]}
    assert not E.loop_ok(unfinished, ALARM)


def test_a_bare_calculator_call_scores_as_the_gold_one():
    out = {"ok": True, "why": "", "steps": [{"tool": "calculator", "spans": {}},
                                            {"tool": "add_note", "spans": {"text": "3750"}, "uses": 0}]}
    assert E.loop_ok(out, NOTE)


# ---- mixed: the phone's plan for plain two-action commands, the model for the rest

def test_mixed_keeps_the_phone_plan_for_two_independent_actions():
    plan = [{"kind": "tool", "tool": "volume", "args": {"direction": "down"}},
            {"kind": "tool", "tool": "set_alarm", "args": {"time": {"h": 8, "m": 45}}}]
    assert E.mixed_route(plan) == "phone"


def test_mixed_asks_the_model_when_a_step_uses_a_result():
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 * 30"}},
            {"kind": "tool", "tool": "add_note", "args": {"text": ""}, "uses": 0}]
    assert E.mixed_route(plan) == "model"


def test_mixed_asks_the_model_when_the_phone_did_not_split():
    assert E.mixed_route([{"kind": "tool", "tool": "volume", "args": {"direction": "down"}}]) == "model"
    assert E.mixed_route([{"kind": "answer"}]) == "model"


def test_mixed_asks_the_model_when_a_split_part_is_not_a_tool():
    plan = [{"kind": "tool", "tool": "flashlight", "args": {"on": True}},
            {"kind": "answer", "why": "model"}]
    assert E.mixed_route(plan) == "model"


def test_mixed_asks_the_model_when_a_step_computes_a_result():
    # "work out 125 times 30 and note the answer": the phone's splitter can miss "the answer",
    # but a calculator step makes a result that a later step is there to use.
    plan = [{"kind": "tool", "tool": "calculator", "args": {"expr": "125 * 30"}},
            {"kind": "tool", "tool": "add_note", "args": {"text": "the answer"}}]
    assert E.mixed_route(plan) == "model"


# ---- every trace logged, so a routing change is re-scored without a model (rescore_route.py)

def test_a_trace_record_rescored_from_json_gives_the_route_both_ways():
    import json
    import multistep as MS
    import rescore_route as R
    msg = REMIND[0]["message"]
    gold = E.gold_steps(REMIND)
    pp = E.rules_plan(msg)
    assert E.mixed_route(pp) == "phone" and [s["tool"] for s in pp] == ["flashlight", "set_reminder"]
    answers = iter([r["answer"] for r in REMIND])
    lo = MS.run_loop(msg, lambda q, m, res: next(answers))
    lok = E.loop_ok(lo, REMIND)
    which, _ = MS.choose(pp, lambda: lo)
    phone_wrong = dict(E.judge(pp, gold), full=False)        # as if the rules' reminder text were wrong
    rec = json.loads(json.dumps(E.trace_record(msg, "en", "two-actions", pp, phone_wrong["full"], False, lo, lok, which),
                                ensure_ascii=False))
    assert lok and which == "loop" and rec["route"] == "phone" and rec["choice"] == "loop"
    r = R.rescore([rec])
    assert (r["before"], r["now"], r["logged"]) == (0, 1, 1) and r["gain"] == [msg] and not r["lose"]
    assert r["groups"]["lang=en"] == {"n": 1, "before": 0, "now": 1}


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
