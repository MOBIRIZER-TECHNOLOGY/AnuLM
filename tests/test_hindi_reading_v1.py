"""Hindi reading set: every reading row carries a real passage, and no passage is split between train and validation."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "tutor"))
import build_hindi_reading_v1 as b  # noqa: E402

ROWS = b.build()


def test_reading_rows_have_their_passage():
    for r in ROWS:
        assert (r["kind"] == "reading") == bool(r.get("passage"))
        if r["kind"] == "reading":
            assert len(r["passage"].split()) >= 20 and r["title"]   # the shortest is a six-line poem for Class 3


def test_text_is_hindi():
    for r in ROWS:
        assert not re.search(r"[A-Za-z]", r["question"] + r["answer"] + r.get("passage", "")), r["question"]


def test_no_passage_on_both_sides():
    out = b.OUT
    if not (out / "train.jsonl").exists():
        pytest.skip("data not built here")
    ids = [{json.loads(l).get("passage_id") for l in open(out / f"{n}.jsonl", encoding="utf-8")} - {None} for n in ("train", "validation")]
    assert not ids[0] & ids[1]
