"""toolcall_data.a_time: a day-part word must agree with the hour the phone reads (agent.find_time).
It used to put any day-part before any hour ("दोपहर 9 बजे" -> 21:00, "subah 1:30 baje" -> 01:30,
"twelve thirty in the morning" -> 12:30); logs/agent_distill/v6_review.md.

    python -X utf8 -m pytest tests/test_a_time.py
"""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
import agent as A          # noqa: E402
import toolcall_data as TD  # noqa: E402

# day-part word -> hours (24 h) the phone may read for it (compose_extra_v6.DAYPART uses the same ranges)
RANGES = [(r"\bsubah\b|\bmorning\b|सुबह", range(4, 12)), (r"\bdopahar\b|\bafternoon\b|दोपहर", range(12, 17)),
          (r"\bshaam\b|\bevening\b|शाम", range(15, 22)), (r"\braat\b|रात", [*range(0, 4), *range(19, 24)])]


def test_day_part_agrees_with_hour():
    bad, seen = [], 0
    for lang in ("en", "hi", "hinglish"):
        rnd = random.Random(7)
        for _ in range(3000):
            t = TD.a_time(rnd, lang)
            got = A.find_time(A.spoken(t))
            if got is None or got.get("h") is None:
                continue
            for rx, ok in RANGES:
                if re.search(rx, t, re.I):
                    seen += 1
                    if got["h"] not in ok:
                        bad.append((t, got["h"]))
            if re.search(r"(?<!\w)a\.? ?m\b", t, re.I) and got["h"] >= 12 or re.search(r"(?<!\w)p\.? ?m\b", t, re.I) and got["h"] < 12:
                bad.append((t, got["h"]))
    assert seen > 1000
    assert not bad, (len(bad), bad[:10])


def test_parts_still_used():
    """Every day-part still occurs (the fix must not just drop them)."""
    for lang, words in (("hi", ["सुबह", "दोपहर", "शाम", "रात"]), ("hinglish", ["subah", "dopahar", "shaam", "raat"])):
        rnd = random.Random(3)
        out = " ".join(TD.a_time(rnd, lang) for _ in range(2000))
        assert all(w in out for w in words), lang


if __name__ == "__main__":
    test_day_part_agrees_with_hour()
    test_parts_still_used()
    print("ok")
