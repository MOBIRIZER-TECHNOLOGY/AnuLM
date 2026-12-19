"""Multi-query eval and training traces (docs/MULTI_QUERY.md; mobile/agent/distill/eval_multiquery.py,
compose_multiquery.py).

    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 -m tests.test_multiquery
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
sys.path.insert(0, str(ROOT))
import compose_multiquery as CQ  # noqa: E402
import compose_traces as C       # noqa: E402
import eval_multiquery as Q      # noqa: E402

DATA = ROOT / "data" / "omni"


def test_generator_uses_reviewed_training_side_wording_only():
    rnd = random.Random(3)
    for lang in CQ.LANGS:
        P = CQ.pools(lang)
        for kind in Q.N_REVIEWED:
            for _ in range(40):
                it = CQ.generate(kind, lang, rnd, P)
                if it is None:
                    continue
                for g in re.findall(r"(?<![a-z])t(\d+)", it["src"]):
                    assert not C.held(int(g)), it["src"]
                for g in re.findall(r"ref(\d+)", it["src"]):
                    assert int(g) not in C.REF_HELD, it["src"]
                for g in re.findall(r"-c(\d+)", it["src"]):
                    assert int(g) != len(C.CONNECT[lang]) - 1, it["src"]


def test_new_wording_gold_is_spans_of_the_message():
    for kind, lang, msg, steps in Q.NEW_WORDING:
        gold = Q._gold(steps, msg, calc_part=re.split(r" and | और | aur ", msg)[0] if kind == "chain" else None)
        assert gold and kind in Q.KINDS


def test_judge():
    rec = {"parts": 2, "gold": [{"kind": "tool", "tool": "calculator", "value": "96", "args": {}},
                                {"kind": "tool", "tool": "send_sms", "args": {"contact": "Ravi", "text": "96"}, "uses": 0}]}
    linked = [{"kind": "tool", "tool": "calculator", "value": "96"},
              {"kind": "tool", "tool": "send_sms", "uses": 0, "typed": {"number": None, "contact": "ravi", "text": ""}}]
    assert Q.judge(linked, rec) == {"split": True, "parts": True, "tools": True, "full": True}
    unlinked = [linked[0], {**linked[1], "uses": None}]
    assert Q.judge(unlinked, rec)["tools"] and not Q.judge(unlinked, rec)["full"]
    assert Q.judge(linked[:1], rec) == {"split": False, "parts": False, "tools": False, "full": False}
    cond = {"parts": 1, "gold": [{"kind": "no_action"}]}
    assert Q.judge([{"kind": "answer"}], cond)["full"]
    assert not Q.judge([{"kind": "tool", "tool": "call", "typed": {}}], cond)["full"]


def test_phone_plan_of_a_two_action_command():
    plan, route = Q.phone_no_model("turn on the torch and call mom")
    assert [s["tool"] for s in plan] == ["flashlight", "call"] and route == "phone"


def test_training_traces_stay_off_every_eval_message():
    from build_data_root import NEAR_TEST
    out = DATA / "multiquery_train_s71.jsonl"
    evals = sorted(DATA.glob("multiquery_eval_*.jsonl"))
    if not out.exists() or not evals:
        return
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    msgs = {r["message"] for r in rows}
    ev = [json.loads(line) for p in evals for line in open(p, encoding="utf-8")]
    assert msgs.isdisjoint(r["message"] for r in ev)
    keys = {tuple(r["key"]) for r in ev if r.get("key")}
    for r in rows:
        assert not C.check(r)
    near = CQ.Near([r["message"] for r in ev])
    # every message, not a sample. The one known near-duplicate is dropped when the clean data folder is built.
    hits = {m for m in msgs if near.hit(m) is not None}
    assert hits <= set(NEAR_TEST), hits
    assert keys        # eval carries template keys for the combination check


# ---- the rules planner (agent.plan) on multi-query messages: P3, P4, P5, P8, P10

def _plan(msg):
    return Q.P.plan(msg, Q.stub_intent, Q.kb(), Q.P.calc)


def _tools(msg):
    return [s.get("tool") or s["kind"] for s in _plan(msg)]


def test_that_and_this_are_not_a_reference_to_a_result():
    # P3: "save a note that ..." after another command keeps its text and links nothing
    steps = _plan("turn on the torch and save a note that I will come tomorrow")
    assert [s.get("tool") for s in steps] == ["flashlight", "add_note"]
    assert "uses" not in steps[1] and "come tomorrow" in steps[1]["args"]["text"]
    steps = _plan("set an alarm for 6 am and take a note this is important")
    assert [s.get("tool") for s in steps] == ["set_alarm", "add_note"] and "uses" not in steps[1]
    # "that" as the thing sent still refers to the sum ("text that to Rohan", a reviewed rewording)
    steps = _plan("Calculate 25 percent of 1500, then text that to 9876543210")
    assert [s.get("tool") for s in steps] == ["calculator", "send_sms"] and steps[1].get("uses") == 0


def test_hinglish_answer_and_result_refer_to_the_sum():
    # P3: the Hinglish REF templates ("answer ... ko message kar do") link the SMS to the sum
    for msg in ("12 times 8 kitna hai aur answer Ravi ko message kar do",
                "12 times 8 kitna hai, phir result Ravi ko message kar do"):
        steps = _plan(msg)
        assert [s.get("tool") for s in steps] == ["calculator", "send_sms"], msg
        assert steps[1].get("uses") == 0, msg
    steps = _plan("15 गुणा 64 कितना होता है और जवाब नोट कर लो")
    assert [s.get("tool") for s in steps] == ["calculator", "add_note"] and steps[1].get("uses") == 0


def test_hinglish_guna_is_times():
    # P8: "{a} guna {b} kitna hai"
    assert "12 * 8" in Q.P.words_to_ops("12 guna 8 kitna hai")
    assert Q.P.calc(Q.P.words_to_ops("12 guna 8 kitna hai")) == "96"
    assert _tools("12 guna 8 kitna hai") == ["calculator"]


def test_conditionals_run_nothing():
    # P5: the phone cannot wait for a condition: one unsupported step, no tool
    for msg in ("if it rains tomorrow, remind me to take an umbrella",
                "if my battery goes below 20, turn off the torch",
                "set an alarm for 6 am if I have a meeting tomorrow",
                "call dad if he doesn't reply by 8 pm",
                "अगर 8 बजे तक खाना न आए तो दुकान पर कॉल करो",
                "अगर कल बारिश हो तो मुझे छाता लेने की याद दिलाना",
                "agar 7 baje tak na uthun to papa ko call karna",
                "agar train late ho to mummy ko message kar dena ki main late aaunga"):
        steps = _plan(msg)
        assert not any(s["kind"] == "tool" for s in steps), (msg, steps)
        assert len(steps) == 1, (msg, steps)
    assert _plan("if it rains tomorrow, remind me to take an umbrella")[0] == {
        "kind": "unsupported", "why": "conditional", "q": "if it rains tomorrow, remind me to take an umbrella"}


def test_if_that_is_not_a_condition_still_acts_or_answers():
    assert _tools("remind me at 6 pm to check if the door is locked") == ["set_reminder"]
    assert _tools("What should I do if someone faints?") == ["answer"]
    assert _tools("If 1 kg of rice costs 60 rupees, how much do 3 kg cost?") != ["unsupported"]


def test_more_joining_words_split_two_commands():
    # P10: "also", "after that", "उसके बाद", "uske baad"
    for msg in ("turn on the torch also call mom",
                "turn on the torch, after that call mom",
                "turn on the torch and after that call mom",
                "टॉर्च जलाओ उसके बाद मम्मी को कॉल करो",
                "torch on karo uske baad mummy ko call karo",
                "torch on karo aur uske baad mummy ko call karo"):
        assert _tools(msg) == ["flashlight", "call"], (msg, _tools(msg))


def test_a_knowledge_question_next_to_an_action_is_kept():
    # P4: the question is its own answer step, not dropped
    assert _tools("what is UPI and call dad") == ["answer", "call"]
    assert _tools("what is the capital of Japan and then set a timer for 10 minutes") == ["answer", "set_timer"]
    assert _tools("UPI kya hota hai aur papa ko call karo") == ["answer", "call"]
    assert _tools("यूपीआई क्या है और शाम 7 बजे का अलार्म लगा दो") == ["answer", "set_alarm"]
    # asking someone else on the call is not a question for the phone
    assert _tools("papa ko phone lagao aur unse poocho kab aayenge") == ["call"]
    # two knowledge questions: an answer each (multi-query two_questions, 2026-12-15); a follow-up stays one
    assert _tools("what is the capital of France and who wrote the national anthem") == ["answer", "answer"]
    assert _tools("How does dengue spread and how can I prevent it?") == ["answer"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)


def test_full_is_not_scored_without_argument_gold():
    # the fresh set as written: tools only. An empty span is "no time" / "torch off", so a right plan failed on it.
    rec = {"parts": 2, "gold": [{"kind": "tool", "tool": "flashlight", "args": {}},
                                {"kind": "tool", "tool": "set_alarm", "args": {}}]}
    plan = [{"kind": "tool", "tool": "flashlight", "typed": {"on": True}},
            {"kind": "tool", "tool": "set_alarm", "typed": {"time": [21, 0, 0]}}]
    assert Q.judge(plan, rec) == {"split": True, "parts": True, "tools": True, "full": None}
    assert Q.judge(plan[:1], rec)["full"] is None
    # with the arguments given, full is scored as usual
    rec["gold"][0]["args"], rec["gold"][1]["args"] = {"state": "on"}, {"time": "9 pm"}
    assert Q.judge(plan, rec)["full"] is True
    plan[1]["typed"] = {"time": [9, 0, 0]}
    assert Q.judge(plan, rec)["full"] is False
    # tools without arguments need none
    assert Q.args_known([{"kind": "tool", "tool": "calculator", "value": "4", "args": {}},
                         {"kind": "tool", "tool": "datetime", "args": {}}, {"kind": "answer"}])


def test_a_helpline_by_name_is_its_number():
    rec = {"parts": 1, "gold": [{"kind": "tool", "tool": "call", "args": {"contact": "an ambulance"}}]}
    assert Q.judge([{"kind": "tool", "tool": "call", "typed": {"number": "108", "contact": None}}], rec)["full"]
    assert Q.judge([{"kind": "tool", "tool": "call", "typed": {"number": None, "contact": "the ambulance"}}], rec)["full"]
    assert not Q.judge([{"kind": "tool", "tool": "call", "typed": {"number": "112", "contact": None}}], rec)["full"]
    assert Q.canon({"number": None, "contact": "ravi"}) == {"number": None, "contact": "ravi"}


def test_a_time_whose_date_says_another_part_of_the_day_has_two_readings():
    g = {"kind": "tool", "tool": "set_reminder", "args": {"text": "किराया देने", "time": "शाम 3:45 बजे", "date": "आज रात"}}
    rec = {"parts": 1, "gold": [g]}
    step = lambda h: [{"kind": "tool", "tool": "set_reminder", "typed": {"text": "किराया देने", "when": [h, 45, 0]}}]  # noqa: E731
    assert Q.judge(step(3), rec)["full"] and Q.judge(step(15), rec)["full"]      # रात (date) or शाम (time)
    assert not Q.judge(step(4), rec)["full"]
    one = {"kind": "tool", "tool": "set_alarm", "args": {"time": "7 बजे", "date": "कल"}}      # no part of the day: one reading
    assert len(Q.gold_options(one)) == 1


def test_fresh_argument_gold_is_spans_of_its_messages():
    f = DATA / "multiquery_eval_fresh_1215.jsonl"
    if not f.exists():
        return
    recs = [json.loads(line) for line in open(f, encoding="utf-8")]
    ids = {r["id"] for r in recs}
    assert set(Q.FRESH_ARGS) <= ids
    for r in recs:
        r2 = Q.fill_args(r)              # asserts every span is in the message
        assert Q.args_known(r2["gold"]), r["id"]
        assert r["gold"] == json.loads(open(f, encoding="utf-8").readlines()[recs.index(r)])["gold"]   # file untouched


def test_reminder_note_and_contact_spans_2026_12_17():
    import agent as A
    args = lambda q: A.plan(q, intent=lambda m: "general_quirky", calc=A.calc)[-1]["args"]  # noqa: E731
    assert args("Volume down a bit and set a reminder tonight to submit the form")["text"] == "submit the form"
    assert args("could you set a reminder on Monday to pay the bill")["text"] == "pay the bill"
    assert args("कृपया शुक्रवार को 4 बजे पौधों को पानी देने की याद दिलाना")["text"] == "पौधों को पानी देने"
    assert args("आज रात दोपहर 4:45 बजे किराया देने की याद दिलाना")["text"] == "किराया देने"
    assert args("कृपया मुझे रात 2 बजे दवा लेना याद दिला देना")["text"] == "दवा लेना"
    assert args("मुझे याद दिलाना कि दवा लेनी है")["text"] == "दवा लेनी है"
    assert args("याद दिला देना कि दूध लाना है")["text"] == "दूध लाना है"
    assert args("can you turn the volume up, then save a note that I will come tomorrow")["text"] == "I will come tomorrow"
    assert args("anulm aata likh lo")["text"] == "aata"
    assert args("anulm mujhe recharge karne ka reminder do subah 4 baje")["text"] == "recharge karne"
    assert args("send a message to Joseph saying the meeting is at 5")["contact"] == "Joseph"
    assert args("send a message to the landlord saying I will be late")["contact"] == "the landlord"
    assert args("डॉक्टर साहब को कॉल करो")["contact"] == "डॉक्टर साहब"
