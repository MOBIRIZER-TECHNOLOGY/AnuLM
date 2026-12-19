"""experiments/reasoning/build_wordproblems_v1.py: gender forms are filled in and the sum matches the kind."""
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "reasoning"))
import build_wordproblems_v1 as W   # noqa: E402


def test_gender_forms():
    f, m = next(t for t in W.THINGS if t[3] == "f"), next(t for t in W.THINGS if t[3] == "m")
    r = random.Random(0)
    assert W.fill("कितन[े/ी] {o}", {}, "hi", f, W.NAMES[0], W.NAMES[1], r) == "कितनी " + f[1]
    assert W.fill("{n} {m:gaya/gayi} {o}", {}, "hl", m, W.NAMES[1], W.NAMES[0], r) == "Kabir gaya " + m[2]


def test_every_frame_fills_and_names_all_numbers():
    r = random.Random(1)
    for kind, frames in [*W.FR.items(), *W.FR2.items()]:
        for fi, frame in enumerate(frames):
            d, x = W.numbers(kind, r, fi)
            assert x > 0 and eval(W.E[kind].format(**d)) == x   # noqa: S307
            for lang, text in zip(("en", "hi", "hl"), frame):
                q = W.fill(text, d, lang, r.choice(W.THINGS), W.NAMES[0], W.NAMES[1], r)
                assert not re.search(r"[\[\]{}]", q), q
                assert all(re.search(rf"(?<!\d){v}(?!\d)", q) for v in d.values()), (kind, fi, lang, q)
