import json
from pathlib import Path

from anulm.inference.num_words import _HI, to_digits


def test_cases():
    for x in open(Path(__file__).with_name("num_words.jsonl"), encoding="utf-8"):
        r = json.loads(x)
        assert to_digits(r["q"]) == r["a"]


def test_list_is_whole():
    assert len(_HI) == 100 and len(set(_HI)) == 100
