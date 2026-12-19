"""anulm/data/ask.py: nothing the model needs stays outside `question`."""
import json
from pathlib import Path

import pytest

from anulm.data.ask import as_asked

ROOT = Path(__file__).resolve().parents[1]


def test_passage_and_options_go_into_the_question():
    r = as_asked({"id": "x1", "lang": "en", "question": "Who came?", "answer": "Asha", "options": ["Asha", "Ravi"], "passage": "Asha came."})
    assert r["question"].startswith("Asha came.\n\nQuestion: Who came?\n(a) ") and "passage" not in r
    assert sorted(r["options"]) == ["Asha", "Ravi"] and as_asked(r) == r


@pytest.mark.parametrize("name", ["language_v1", "english_own_v1", "hindi_reading_v1", "hindi_grammar_v1", "class1_9_qa_v1", "class10_12_qa_v1", "primary_maths_v1"])
def test_built_sets_hide_nothing(name):
    for part in ("train", "validation"):
        p = ROOT / "data" / "edtech" / name / f"{part}.jsonl"
        if not p.exists():
            pytest.skip("data not built here")
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            assert not r.get("passage") or r["passage"] in r["question"], r["id"]
            assert all(str(o) in r["question"] for o in r.get("options") or []), r["id"]
