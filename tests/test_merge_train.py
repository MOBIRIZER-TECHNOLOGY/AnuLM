"""One multi-step training file from several sources (mobile/agent/distill/merge_train.py).

Probe 2 plateaued on ~600 two-action traces, so training takes every clean source: the reviewed
rewordings, the composed originals (right by construction, unused until now), and the extra
composed traces with their rewordings. What must hold: whole traces only, no message twice, and
no message that is in the test file, in any form.

    python -X utf8 -m tests.test_merge_train
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
import merge_train as M  # noqa: E402


def _trace(msg, n=3):
    return [{"message": msg, "step": k, "answer": "done" if k == n else "volume {}"} for k in range(1, n + 1)]


def test_test_messages_never_reach_training():
    rows, stats = M.merge([_trace("a") + _trace("t")], test_messages={"t"})
    assert {r["message"] for r in rows} == {"a"}
    assert stats["skip in test"] == 1


def test_a_message_from_two_sources_is_kept_once():
    rows, stats = M.merge([_trace("a"), _trace("a") + _trace("b")], test_messages=set())
    assert sorted(r["message"] for r in rows) == ["a", "a", "a", "b", "b", "b"]
    assert stats["skip duplicate"] == 1


def test_only_whole_traces_are_kept():
    broken = [r for r in _trace("c") if r["step"] != 2]
    rows, stats = M.merge([broken + _trace("a")], test_messages=set())
    assert {r["message"] for r in rows} == {"a"}
    assert stats["skip broken trace"] == 1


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
