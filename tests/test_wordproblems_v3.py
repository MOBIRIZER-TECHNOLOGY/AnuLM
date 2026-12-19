"""experiments/reasoning/build_wordproblems_v3.py: every verb fills in three languages, and the sum follows the events."""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "reasoning"))
import build_wordproblems_v3 as W   # noqa: E402


def test_every_verb_fills_for_both_genders():
    r = random.Random(0)
    for things, _, away, added, _, _ in W.WORLD.values():
        for texts in [*away.values(), *added.values()]:
            for li, lang in enumerate(("en", "hi", "hl")):
                for thing in things:
                    q = W.fill(texts[li].replace("{x}", "7"), {}, lang, thing, W.NAMES[0], W.NAMES[1], r)
                    assert "7" in q and not re.search(r"[\[\]{}/]", q), q
    assert all(v in W.WORLD[w][2] or v in W.WORLD[w][3] for w, v in W.HELD)


def test_sum_matches_the_events():
    r, done = random.Random(1), 0
    for _ in range(3000):
        shape = r.choice(list(W.SHAPES))
        world = r.choice(list(W.GROUPS)) if shape[0] == "groups" else r.choice(list(W.WORLD))
        s = W.story(r, shape, world, r.randrange(3))
        if not s:
            continue
        done += 1
        q, sum_, x, verbs = s
        assert eval(sum_) == x > 0 and not re.search(r"[\[\]{}]", q), s   # noqa: S307
        assert all(re.search(rf"(?<!\d){n}(?!\d)", q) for n in re.findall(r"\d+", sum_)), s
        signs = ["-" if v in W.WORLD[w][2] else "+" for w, v in verbs]
        got = re.findall(r"[+-]", sum_)
        assert got == ([{"-": "+", "+": "-"}[signs[0]]] if shape[-1] == "start" else signs), s
    assert done > 2000
