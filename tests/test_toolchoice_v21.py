"""experiments/toolkit/build_toolchoice_v21.py: every template fills, its arguments are in the message, and other builders stay as they were."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "toolkit"))


def test_rows_fill_and_tables_are_restored():
    import build_toolchoice_v21 as T21
    before = T21.B.T, T21.B.SEED, T21.B.PER, T21.B.CONCEPTS
    train, val = T21.build21(set())
    assert all(a is b for a, b in zip(before, (T21.B.T, T21.B.SEED, T21.B.PER, T21.B.CONCEPTS)))
    assert len(train) > 1000 and not {x["tmpl"] for x in train} & {x["tmpl"] for x in val}
    for x in train + val:
        assert "{" not in x["message"] and x["tool"] == x["answer"].split()[0], x
        if x["tool"] == "add_note":
            assert x["answer"].split('"text": "')[1].rstrip('"}') in x["message"], x
