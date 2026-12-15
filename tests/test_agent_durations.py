"""Timer lengths the phone's parser reads (mobile/agent/agent.py find_seconds; Agent.kt findSeconds is its twin,
AgentTest.durationsWithHalf). "one and a half hours" was read as 1800 s: the "half" was taken alone
(logs/agent_distill/v6_review.md).

    python -X utf8 -m pytest tests/test_agent_durations.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
import agent as A  # noqa: E402

CASES = {
    "one and a half hours": 5400, "one and a half hour": 5400, "two and a half hours": 9000,
    "1 and a half hours": 5400, "an hour and a half": 5400, "one and a half minutes": 90,
    "1.5 hours": 5400, "1 hour 30 minutes": 5400, "half an hour": 1800, "an hour": 3600,
    "10 minutes": 600, "डेढ़ घंटे": 5400, "ढाई घंटे": 9000, "dedh ghante": 5400, "aadhe ghante": 1800,
    "set a timer for one and a half hours": 5400,
}


def test_durations():
    for text, sec in CASES.items():
        assert A.find_seconds(A.spoken(text)) == sec, (text, A.spoken(text), A.find_seconds(A.spoken(text)))
        if text.isascii() and not text.startswith(("dedh", "aadhe")):   # raw text too (spoken() not applied)
            assert A.find_seconds(text) == sec, (text, A.find_seconds(text))


if __name__ == "__main__":
    test_durations()
    print("ok")
