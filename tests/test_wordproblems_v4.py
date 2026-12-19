"""experiments/reasoning/build_wordproblems_v4.py: the sums follow the verbs, texts are filled, v3's held-out verbs stay unseen."""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "reasoning"))
import build_wordproblems_v3 as V3   # noqa: E402
import build_wordproblems_v4 as W4   # noqa: E402


def test_v3_is_not_changed():
    assert "rotted" in W4.W.WORLD["store"][2] and "rotted" not in V3.WORLD["store"][2]
    assert set(V3.HELD) == W4.V3_HELD and W4.V3_HELD < W4.HELD


def test_act_and_frame_stories():
    r, done = random.Random(2), 0
    for i in range(6000):
        kind = ("act0", "act1", "act2", "share", "times")[i % 5]
        s = (W4.frame if kind in ("share", "times") else W4.act)(r, kind, r.randrange(3))
        if not s:
            continue
        done += 1
        q, sum_, x, verbs, shape = s
        assert eval(sum_) == x > 0 and not re.search(r"[\[\]{}]", q), s        # noqa: S307
        assert all(re.search(rf"(?<!\d){n}(?!\d)", q) for n in re.findall(r"\d+", sum_)), s
        if kind.startswith("act"):
            signs = ["-" if v in W4.ACT[w[4:]][0] else "+" for w, v in verbs]
            got = re.findall(r"[+-]", sum_)
            assert got == ([{"-": "+", "+": "-"}[signs[0]]] if kind == "act0" else signs), s
    assert done > 4000


def test_why_names_every_change():
    assert W4.why("R_A", "56 - 17 + 32", "en") == "17 less, 32 more. "
    assert W4.why("groups_then_left", "8 * 25 - 6", "hl") == "8 baar 25, 6 kam. "
    assert W4.why("R_start", "29 + 59", "en") == "It was 59 less, so go back. "
    assert W4.why("diff", "9 - 4", "en") == ""
    row = {"kind": "left", "lang": "hi", "answer": "<<9 - 4=5>> यानी 5।"}
    assert W4.with_why(row)["answer"] == "4 कम। <<9 - 4=5>> यानी 5।"
