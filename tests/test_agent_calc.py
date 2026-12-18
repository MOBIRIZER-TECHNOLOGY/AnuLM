"""The planner's calculator (mobile/agent/agent.py calc): same answers as eval for sums, but a huge power
is refused at once instead of tying up the API for minutes."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mobile" / "agent"))
import agent as A  # noqa: E402


@pytest.mark.parametrize("q,want", [("what is 12*7", "84"), ("2^10 kitna hai", "1024"), ("(3+4)*5", "35"),
                                    ("10 / 4", "2.5"), ("15% of 200", "30.0"), ("7 - 2", "5"), ("2 ^ 0.5", str(2 ** 0.5))])
def test_sums_match_eval(q, want):
    assert A.calc(q) == want


@pytest.mark.parametrize("q", ["9^9^9", "2^5000", "10^10^10"])
def test_a_huge_power_is_refused_fast(q):
    t = time.time()
    assert A.calc(q) is None
    assert time.time() - t < 0.5


def test_no_names_or_calls():
    with pytest.raises(ValueError):
        A.safe_eval("__import__('os')")
