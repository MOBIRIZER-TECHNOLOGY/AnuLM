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
