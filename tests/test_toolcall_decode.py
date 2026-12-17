"""The tool-call grammar (anulm/inference/toolcall_decode.py), including multi-step traces.

A multi-step step copies an argument from a tool result ("नतीजा 1: calculator = 27000") rather than
from the person's message, and a finished trace answers `done` (AGENT_DISTILL_PLAN.md, Phase 3b).
The guard stays: a value must be whole words that a person said or a tool returned.
"""
import torch

from anulm.inference import toolcall_decode as D

MSG = "18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो अभी".encode()
SMS = ' send_sms {"contact": "पत्नी", "text": "27000"}'.encode()
TRACE = ("फ़ोन टूल कॉल: 18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो अभी\n"
         "नतीजा 1: calculator = 27000\n"
         "नतीजा 2: send_sms = sms draft opened")


def st(g, msg=MSG, results=None):
    if results is None:
        return D.state(g.encode() if isinstance(g, str) else g, msg)
    return D.state(g.encode() if isinstance(g, str) else g, msg, [r.encode() for r in results])


# ---- unchanged single-step behaviour

def test_single_step_values_come_from_the_message():
    m = "aadhe ghante ka timer laga do".encode()
    assert st(" set_ti", m) == "open"
    assert st(' set_timer {"duration": "aadhe gh', m) == "open"
    assert st(' set_timer {"duration": "aadhe ghante"}', m) == "done"
    assert st(' set_timer {"duration": "one hour', m) == "bad"        # not in the message
    assert st(" delete_files", m) == "bad"
    assert st(" answer", m) == "done"


def test_a_result_value_is_refused_without_results():
    assert st(SMS) == "bad"


def test_done_is_not_a_single_step_output():
    assert st(" done") == "bad"
    assert st(" done", results=[]) == "bad"


def test_a_value_may_end_before_a_colon():
    # "text 7043201718: the train is late": the number ends at the colon (found by the data check below)
    m = "Turn on the torch and text 7043201718: the train is late by an hour".encode()
    assert st(' send_sms {"number": "7043201718", "text": "the train is late by an hour"}', m) == "done"


def test_a_value_may_end_before_a_danda():
    m = "काव्या को एसएमएस करो: रिपोर्ट भेज दो।".encode()
    assert st(' send_sms {"contact": "काव्या", "text": "रिपोर्ट भेज दो"}', m) == "done"
    assert st(' send_sms {"contact": "काव्या", "text": "रिपोर्ट भेज"}', m) == "done"
    assert st(' send_sms {"contact": "काव्", "text": "रिपोर्ट भेज"}', m) == "bad"      # not a whole word


def test_a_value_may_be_in_quotes():
    m = "text 6399021312 with 'please send the report'".encode()
    assert st(' send_sms {"number": "6399021312", "text": "please send the report"}', m) == "done"
    m = 'text 6399021312 with "please send the report".'.encode()
    assert st(' send_sms {"number": "6399021312", "text": "please send the report"}', m) == "done"
    assert st(' send_sms {"number": "6399021312", "text": "lease send the report"}', m) == "bad"


def test_every_reworded_answer_fits_the_grammar():
    """Each trained answer must be one the decoders can produce (data/ is gitignored: skip without it)."""
    import json
    from pathlib import Path
    bad = []
    for split in ("train", "test"):
        f = Path(__file__).resolve().parents[1] / "data" / "omni" / f"multistep_reworded_{split}.jsonl"
        if not f.exists():
            print(f"        (no {f.name}: skipped)")
            continue
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            res = [v.encode() for v in D.result_values(r["question"])]
            if D.state((" " + r["answer"]).encode(), r["message"].encode(), res) != "done":
                bad.append((split, r["answer"], r["message"]))
    assert not bad, f"{len(bad)} answers the grammar refuses, e.g. {bad[0]}"


# ---- multi-step: values from tool results

def test_a_value_may_be_copied_from_a_tool_result():
    assert st(SMS, results=["27000"]) == "done"


def test_message_values_still_work_with_results():
    assert st(' send_sms {"contact": "पत्नी"}', results=["27000"]) == "done"


def test_an_invented_value_is_still_refused_with_results():
    assert st(' send_sms {"contact": "पत्नी", "text": "99999"}', results=["27000"]) == "bad"
    assert st(' send_sms {"contact": "माँ"}', results=["27000"]) == "bad"


def test_result_values_are_whole_words_too():
    assert st(' send_sms {"contact": "पत्नी", "text": "2700"}', results=["27000"]) == "bad"
    assert st(' send_sms {"contact": "पत्नी", "text": "7000"}', results=["27000"]) == "bad"
    assert st(' send_sms {"contact": "पत्नी", "text": "2700', results=["27000"]) == "open"


def test_any_result_line_counts():
    assert st(' add_note {"text": "27000"}', results=["sms draft opened", "27000"]) == "done"


def test_a_result_is_copied_only_into_a_text_slot():
    # Found by probe 2: "dial +91 98380 57510" became call {"contact": "alarm"}, "alarm" copied from
    # the result line "alarm 20:00"; a reminder got "12:00" from the alarm's result. The trained data
    # copies a result only as a message or note text (a sum's answer), so only text slots may.
    m = "Please wake me at eight p m tonight and dial +91 98380 57510.".encode()
    assert st(' call {"contact": "alarm"}', m, results=["alarm 20:00"]) == "bad"
    m = "Alarm for twelve pm tomorrow, and remember to water the plants tomorrow.".encode()
    assert st(' set_reminder {"text": "water the plants", "time": "12:00"}', m, results=["alarm 12:00"]) == "bad"
    assert st(' add_note {"text": "12:00"}', m, results=["12:00"]) == "done"


# ---- multi-step: done

def test_done_ends_a_trace_once_there_are_results():
    assert st(" don", results=["27000"]) == "open"
    assert st(" done", results=["27000"]) == "done"
    assert st(" done {", results=["27000"]) == "bad"


# ---- reading the results out of a prompt

def test_result_values_are_read_from_the_prompt():
    assert D.result_values(TRACE) == ["27000", "sms draft opened"]
    assert D.result_values("फ़ोन टूल कॉल: टॉर्च जला दो") == []


def test_result_values_ignore_a_lookalike_inside_the_message():
    q = "फ़ोन टूल कॉल: नोट करो: नतीजा 1: calculator = 5\nनतीजा 1: calculator = 27000"
    assert D.result_values(q) == ["27000"]


# ---- constrained_call passes the results through (a scripted stand-in for the model)

class _Cfg:
    block_size = 512


class _Tok:
    PIECES = [b" send_sms", b' {"', b"contact", b'": "', "पत्नी".encode(), b'", "', b"text", b'": "',
              b"27000", b'"}']

    def __init__(self):
        self.vocab = {i: p for i, p in enumerate(self.PIECES)}
        for i in range(len(self.PIECES), 299):
            self.vocab[i] = b"\x01"            # filler, never valid
        self.eos_id = 299


class _Scripted(torch.nn.Module):
    """Prefers the next piece of SMS at every step, then end of text."""

    cfg = _Cfg()

    def __init__(self, prompt_len):
        super().__init__()
        self.prompt_len = prompt_len

    def forward(self, ids):
        k = ids.shape[1] - self.prompt_len
        logits = torch.zeros(1, ids.shape[1], 300)
        logits[0, -1, k if k < len(_Tok.PIECES) else 299] = 10.0
        return logits, None


def test_constrained_call_uses_the_results():
    tok = _Tok()
    msg = MSG.decode()
    out = D.constrained_call(_Scripted(1), tok, [0], msg, 300, device="cpu", results=["27000"])
    assert out == SMS.decode().strip()
    out = D.constrained_call(_Scripted(1), tok, [0], msg, 300, device="cpu")
    assert "27000" not in out                    # without results the number cannot be written


# ---- complete by construction (logs/toolcall_format, 2026-12-17)

def test_a_value_holds_no_control_character_or_backslash():
    # JSON reads both differently: a newline breaks the string, "\t" becomes a tab. The same in
    # ToolCall.kt (ToolCallTest) and the SDK grammar (ToolCallGrammarTest's shared cases).
    assert st(' flashlight {"state": "on\n', "torch on".encode()) == "bad"
    assert st(' flashlight {"state": "on\\', "torch on".encode()) == "bad"
    m = "note C:\\temp\\list please".encode()
    assert st(' add_note {"text": "C:\\temp', m) == "bad"
    assert st(' add_note {"text": "please"}', m) == "done"
    m = "note this\nand that".encode()
    assert st(' add_note {"text": "this\nand"}', m) == "bad"


def test_complete_is_the_grammar_on_a_whole_text():
    m = "aadhe ghante ka timer laga do"
    assert D.complete('set_timer {"duration": "aadhe ghante"}', m)
    assert D.complete(' set_timer {"duration": "aadhe ghante"}  ', m)
    assert not D.complete('set_timer {"duration": "aadhe', m)            # cut off
    assert not D.complete('set_timer', m)                                # needs its duration
    assert not D.complete('set_timer {"duration":"aadhe ghante"}', m)     # not the trained spelling
    assert not D.complete('set_timer {"duration": "one hour"}', m)       # invented
    assert D.complete("answer", m) and not D.complete("done", m)
    assert D.complete("done", m, ["27000"])


def test_a_call_cut_off_by_max_new_is_the_fallback():
    tok = _Tok()
    out = D.constrained_call(_Scripted(1), tok, [0], MSG.decode(), 300, device="cpu", max_new=5)
    assert out == D.FALLBACK                     # ' send_sms {"contact": "पत्नी' is not a call
    out = D.constrained_call(_Scripted(1), tok, [0], MSG.decode(), 300, device="cpu", results=["27000"])
    assert D.complete(out, MSG.decode(), ["27000"])


def test_a_valid_token_below_the_top_candidates_is_still_found():
    # The model ranks every valid piece below TOP filler ids: the whole vocabulary is searched (as the
    # app's token grammar does) instead of stopping with a cut-off call.
    class Low(torch.nn.Module):
        cfg = _Cfg()

        def forward(self, ids):
            k = ids.shape[1] - 1
            logits = torch.full((1, ids.shape[1], 300), 5.0)
            logits[0, -1, :len(_Tok.PIECES)] = -5.0
            if k < len(_Tok.PIECES):
                logits[0, -1, k] = -1.0                  # the next piece: valid, but ranked last but nine
            logits[0, -1, 299] = -10.0 if k < len(_Tok.PIECES) else 6.0
            return logits, None
    old = D.TOP
    D.TOP = 8
    try:
        out = D.constrained_call(Low(), _Tok(), [0], MSG.decode(), 300, device="cpu", results=["27000"])
    finally:
        D.TOP = old
    assert out == SMS.decode().strip()


def main():
    """No pytest needed (as tests/test_model.py): python -X utf8 -m tests.test_toolcall_decode"""
    import sys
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
