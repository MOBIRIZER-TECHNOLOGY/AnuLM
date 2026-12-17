"""Tool calling (anulm/inference/tool_calls.py): the phone planner's choices as OpenAI tool calls."""
import json

from anulm.inference import tool_calls as T


def call(q, offered=None):
    return T.plan(q, offered or T.NAMES)


def test_alarm_english_and_hindi():
    assert call("Set an alarm for 6:30 tomorrow") == {"tool_calls": [{"name": "set_alarm", "arguments": {"day_offset": 1, "hour": 6, "minute": 30}}]}
    assert call("कल सुबह 6 बजे जगा देना")["tool_calls"][0]["arguments"] == {"day_offset": 1, "hour": 6, "minute": 0}


def test_spoken_numbers_and_relative_time():
    assert call("Set a timer for ten minutes")["tool_calls"] == [{"name": "set_timer", "arguments": {"seconds": 600}}]
    r = call("Remind me in 20 minutes to check the oven")["tool_calls"][0]
    assert r["arguments"] == {"text": "check the oven", "in_seconds": 1200}


def test_calculator_gets_only_the_sum():
    assert call("What is 250 plus 175")["tool_calls"][0]["arguments"] == {"expression": "250 + 175"}
    assert call("What is 15% of 2400")["tool_calls"][0]["arguments"] == {"expression": "15% of 2400"}


def test_two_commands_two_calls():
    names = [c["name"] for c in call("Turn on the torch and set a timer for 2 minutes")["tool_calls"]]
    assert names == ["flashlight", "set_timer"]


def test_secrets_are_never_sent():
    r = call("Call my mom and tell her my OTP")
    assert "tool_calls" not in r and "1930" in r["content"]


def test_questions_go_to_the_chat_model():
    assert call("What is UPI?") == {"answer": True}


def test_only_offered_tools_are_called():
    assert call("Set a timer for 5 minutes", ["set_alarm"]) == {"answer": True}


def test_tool_results_become_the_answer():
    msgs = [{"role": "user", "content": "time?"},
            {"role": "assistant", "content": None, "tool_calls": []},
            {"role": "tool", "tool_call_id": "x", "content": "It is 10:05 on Thursday."}]
    assert T.answer_from_results(msgs) == "It is 10:05 on Thursday."


def test_schemas_are_openai_functions():
    assert len(T.SCHEMAS) == 12 and all(s["type"] == "function" for s in T.SCHEMAS)
    c = T.as_openai_calls([{"name": "set_timer", "arguments": {"seconds": 60}}])[0]
    assert c["type"] == "function" and json.loads(c["function"]["arguments"]) == {"seconds": 60}


def fixed(out):
    return lambda prompt: out


def test_model_spans_become_typed_arguments():
    r = T.model_plan("wake me at six thirty tomorrow", T.NAMES, fixed('set_alarm {"time": "six thirty", "date": "tomorrow"}'))
    assert r["tool_calls"] == [{"name": "set_alarm", "arguments": {"day_offset": 1, "hour": 6, "minute": 30}}]
    r = T.model_plan("dhai ghante ka timer", T.NAMES, fixed('set_timer {"duration": "dhai ghante"}'))
    assert r["tool_calls"][0]["arguments"] == {"seconds": 9000}


def test_model_contact_without_number_is_kept():
    r = T.model_plan("ring maa", T.NAMES, fixed('call {"contact": "maa"}'))
    assert r["tool_calls"][0]["arguments"] == {"contact": "maa"}


def test_model_number_in_the_contact_slot_is_a_number():
    # probe 2 (AGENT_DISTILL_PLAN.md): call {"contact": "98004 91675"}; the phone would look up a
    # contact of that name. A contact that is a phone number is dialled as one.
    r = T.model_plan("please lower the volume and call 98004 91675", T.NAMES, fixed('call {"contact": "98004 91675"}'))
    assert r["tool_calls"][0]["arguments"] == {"number": "9800491675"}
    r = T.model_plan("ring maa", T.NAMES, fixed('call {"contact": "maa"}'))
    assert r["tool_calls"][0]["arguments"] == {"contact": "maa"}


def test_model_garbage_or_answer_goes_to_chat():
    assert T.model_plan("who is the PM", T.NAMES, fixed("answer"))["answer"]
    assert T.model_plan("x", T.NAMES, fixed("set_alarm {broken"))["answer"]
    assert T.model_plan("x", T.NAMES, fixed("delete_all_files {}"))["answer"]


def test_model_call_outside_the_grammar_goes_to_chat():
    # model_plan reads a call only when the tool grammar accepts it whole, whatever decoded it
    # (logs/toolcall_format): an invented value, an unknown slot, a cut-off call, other spacing.
    for out in ('set_timer {"duration": "one hour"}', 'set_timer {"seconds": "dhai ghante"}',
                'set_timer {"duration": "dhai', 'set_timer {"duration":"dhai ghante"}', "set_timer"):
        r = T.model_plan("dhai ghante ka timer", T.NAMES, fixed(out))
        assert r["answer"] and "tool_calls" not in r, out


def test_model_prompt_language_is_the_apps():
    # ToolCall.prompt: the Hindi template for Devanagari or Hinglish words, else English
    assert T.prompt_lang("टॉर्च जला दो") == "hi" and T.prompt_lang("torch on karo") == "hi"
    assert T.prompt_lang("mummy ka number milao") == "hi" and T.prompt_lang("call mummy") == "en"
    assert T.prompt_lang("12345") == "en"
    seen = []
    T.model_plan("torch on karo", T.NAMES, lambda p: seen.append(p) or "answer")
    assert seen[0].startswith("प्रश्न: फ़ोन टूल कॉल: torch on karo")


def test_model_unsupported_says_so():
    assert "internet" in T.model_plan("play a song", T.NAMES, fixed("unsupported"))["content"]


def test_model_tool_not_offered_is_not_called():
    assert T.model_plan("ring maa", ["set_alarm"], fixed('call {"contact": "maa"}'))["answer"]


def test_count_down_is_a_timer():
    assert call("Count down 20 minutes")["tool_calls"] == [{"name": "set_timer", "arguments": {"seconds": 1200}}]
    assert call("can you count down 45 seconds")["tool_calls"][0]["arguments"] == {"seconds": 45}


def test_hinglish_commands():
    assert call("98765 43210 pe call lagao")["tool_calls"] == [{"name": "call", "arguments": {"number": "9876543210"}}]
    r = call("shaam 7 baje dawai lena yaad dilana")["tool_calls"][0]
    assert r["name"] == "set_reminder" and r["arguments"]["text"] == "dawai lena" and r["arguments"]["hour"] == 19
    assert call("98765 43210 pe msg karo ghar pahunch gaya")["tool_calls"][0]["arguments"] == \
        {"number": "9876543210", "text": "ghar pahunch gaya"}
    assert call("torch band kar do")["tool_calls"][0]["arguments"] == {"on": False}
    assert call("awaaz kam karo")["tool_calls"][0]["arguments"] == {"direction": "down"}
    assert call("abhi kitne baje hain")["tool_calls"][0]["name"] == "datetime"


def test_a_reported_call_is_not_dialled():
    assert "tool_calls" not in call("98765 43210 se call aaya tha")


def test_remaining_phone_gaps():
    assert call("can you phone Shreya now")["tool_calls"] == [{"name": "call", "arguments": {"contact": "Shreya"}}]
    assert call("tell vikram by sms that dinner is ready")["tool_calls"][0]["arguments"] == \
        {"contact": "vikram", "text": "dinner is ready"}
    assert call("2400 का 18 प्रतिशत कितना है")["tool_calls"][0]["arguments"] == {"expression": "18% of 2400"}
    assert call("what's the sum of the two numbers four and six")["tool_calls"][0]["arguments"] == {"expression": "4 + 6"}
    assert call("is it afternoon yet")["tool_calls"][0]["name"] == "datetime"
    assert "tool_calls" not in call("Phone is ringing")


def test_email_drafts_and_word_problems():
    assert call("Write a short leave email to my manager")["tool_calls"][0]["arguments"] == \
        {"contact": "my manager", "subject": "Leave"}
    got = call("कृपया राम द्वारा भेजे गए ईमेल में कहें कि मुझे पैसे चाहिए अब यह जरूरी है")["tool_calls"][0]
    assert got["name"] == "send_email" and got["arguments"]["contact"] == "राम"
    assert call("if a pencil cost four dollars and a book ten dollars cost how much i should pay if i buy two pencil "
                "and three book")["tool_calls"][0]["arguments"] == {"expression": "2 * 4 + 3 * 10"}
    assert call("What is 20% of 1500 and add it to my notes")["tool_calls"][1]["name"] == "add_note"
