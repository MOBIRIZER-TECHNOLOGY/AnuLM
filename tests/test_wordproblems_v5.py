"""experiments/reasoning/build_wordproblems_v5.py: every story parses, the sums are right, held-out stories stay out of training."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "reasoning"))
import build_wordproblems_v5 as W5   # noqa: E402


def test_stories_parse_and_every_kind_holds_some_out():
    S = W5.stories()                 # its own asserts check the places, the question mark and that no digit is fixed
    assert len(S) > 150 and {s["kind"] for s in S} == set(W5.KINDS) == {s["kind"] for s in S if s["held"]}
    more = W5.stories("v6")
    assert len(more) > 80 and not {s["id"] for s in S} & {s["id"] for s in more}
    texts = [t for s in S + more for t in s["texts"]]
    assert len(texts) == len(set(texts))


def test_numbers():
    r = random.Random(1)
    for s in W5.stories() + W5.stories("v6"):
        percent, done = "per cent" in s["texts"][0], 0
        for _ in range(300):
            got = W5.numbers(r, s["kind"], s["top"], percent)
            if got:
                d, sum_, x = got
                done += 1
                assert eval(sum_) == x > 0 and (not percent or max(d["a"], x) <= 100)        # noqa: S307
        assert done > 20, s["id"]
