"""Extra training traces (mobile/agent/distill/compose_traces.py --extra; AGENT_DISTILL_PLAN.md, Phase 4).

Probe 2 plateaued at 58% of test traces with ~600 two-action training traces. More are composed
with a new seed, but the test file must not change (the target and baselines are fixed on it), and
nothing held out for the test may reach training: no held-out one-step template, joining word or
reference template, and no message already in the train or test files.

    python -X utf8 -m tests.test_compose_extra
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
import compose_traces as C  # noqa: E402


def _extra(exclude=frozenset()):
    rows, stats = C.compose_extra(seed=101, n_pairs=40, n_ref=20, exclude=set(exclude))
    return rows, stats


def test_extra_traces_hold_nothing_held_out():
    rows, _ = _extra()
    assert rows
    for r in rows:
        m = re.match(r"pair-t(\d+)-t(\d+)-c(\d+)", r["src"])
        if m:
            i1, i2, ci = map(int, m.groups())
            lang = {"en": "en", "hi": "hi", "hi-latn": "hinglish"}[r["lang"]]
            assert not C.held(i1) and not C.held(i2), r["src"]
            assert ci != len(C.CONNECT[lang]) - 1, f"test-only joining word in {r['src']}"
        else:
            m = re.match(r"ref(\d+)-t(\d+)", r["src"])
            assert m, r["src"]
            j, i1 = map(int, m.groups())
            assert j not in C.REF_HELD and not C.held(i1), r["src"]


def test_extra_traces_skip_messages_already_used():
    rows, _ = _extra()
    used = {rows[0]["message"]}
    again, stats = _extra(used)
    assert used.isdisjoint(r["message"] for r in again)
    assert stats["skip already used"] >= 1


def test_extra_traces_are_whole_traces_ending_in_done():
    rows, _ = _extra()
    by = {}
    for r in rows:
        by.setdefault(r["message"], []).append(r)
    for steps in by.values():
        steps.sort(key=lambda r: r["step"])
        assert [r["step"] for r in steps] == list(range(1, len(steps) + 1))
        assert steps[-1]["answer"] == "done"

# ---- fresh check traces (--fresh): new messages from the held-out side only, none used before

def _fresh(exclude=frozenset()):
    return C.compose_fresh(seed=103, n_pairs=40, n_ref=20, exclude=set(exclude))


def test_fresh_traces_each_touch_something_held_out():
    rows, _ = _fresh()
    assert rows
    for r in rows:
        m = re.match(r"pair-t(\d+)-t(\d+)-c(\d+)", r["src"])
        if m:
            i1, i2, _ci = map(int, m.groups())
            assert C.held(i1) or C.held(i2), r["src"]
        else:
            m = re.match(r"ref(\d+)-t(\d+)", r["src"])
            assert m, r["src"]
            j, i1 = map(int, m.groups())
            assert j in C.REF_HELD or C.held(i1), r["src"]


def test_fresh_traces_skip_messages_already_used():
    rows, _ = _fresh()
    used = {rows[0]["message"]}
    again, stats = _fresh(used)
    assert used.isdisjoint(r["message"] for r in again)
    assert stats["skip already used"] >= 1


def test_fresh_traces_are_whole_traces_ending_in_done():
    rows, _ = _fresh()
    by = {}
    for r in rows:
        by.setdefault(r["message"], []).append(r)
    for steps in by.values():
        steps.sort(key=lambda r: r["step"])
        assert [r["step"] for r in steps] == list(range(1, len(steps) + 1))
        assert steps[-1]["answer"] == "done"

# ---- one-step traces (--one-step): a single call, then `done` (the model must learn to stop)

SINGLE = [
    {"question": "फ़ोन टूल कॉल: पापा को कॉल कर दो", "answer": 'call {"contact": "पापा"}', "lang": "hi",
     "src": "s1", "tool": "call", "message": "पापा को कॉल कर दो"},
    {"question": "फ़ोन टूल कॉल: wake me at 7 am", "answer": 'set_alarm {"time": "7 am"}', "lang": "en",
     "src": "s2", "tool": "set_alarm", "message": "wake me at 7 am"},
    {"question": "फ़ोन टूल कॉल: order a pizza", "answer": "unsupported", "lang": "en",
     "src": "s3", "tool": "unsupported", "message": "order a pizza"},
    {"question": "फ़ोन टूल कॉल: set an alarm", "answer": "set_alarm", "lang": "en",
     "src": "s4", "tool": "set_alarm", "message": "set an alarm"},
]


def test_one_step_traces_are_the_call_then_done_with_its_result():
    rows = C.one_step_traces(SINGLE, n=10, seed=0)
    by = {}
    for r in rows:
        by.setdefault(r["message"], []).append(r)
    assert set(by) == {"पापा को कॉल कर दो", "wake me at 7 am"}      # no tool, or no result: skipped
    alarm = sorted(by["wake me at 7 am"], key=lambda r: r["step"])
    assert [r["answer"] for r in alarm] == ['set_alarm {"time": "7 am"}', "done"]
    assert alarm[0]["question"] == "फ़ोन टूल कॉल: wake me at 7 am"
    assert alarm[1]["question"] == "फ़ोन टूल कॉल: wake me at 7 am\nनतीजा 1: set_alarm = alarm 07:00"
    assert all(r["src"].startswith("onestep|") for r in rows)


def test_one_step_traces_sample_at_most_n():
    assert len({r["message"] for r in C.one_step_traces(SINGLE, n=1, seed=0)}) == 1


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
