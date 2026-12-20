"""gen_readbook_v1 with a faked model: what is kept, what is dropped, and that no test passage or test question gets in."""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/tutor"))
G = pytest.importorskip("gen_readbook_v1")


def fake(model, text, schema, seed, temperature, cpu):
    if schema is G.CHECK:
        qs = [x.split(". ", 1) for x in text.split("Questions:\n")[1].split("\n\n")[0].split("\n")]
        return {"answers": [{"n": int(n), "answer": "red kite" if "colour" in q else "लाल पतंग" if "रंग" in q else "NOT FOUND"} for n, q in qs]}
    if schema is G.GEN["en"]:
        return {"items": [{"question": "What colour thing did Asha fly here?", "line": "Asha flew a red kite.", "answer": "red kite"},
                          {"question": "What did Asha eat after the game?", "line": "x", "answer": "a mango"}], "not_there": ["Who bought it for Asha then?"]}
    return {"items": [{"question": "आशा ने किस रंग की चीज़ उड़ाई थी?", "hinglish": "asha ne kis rang ki cheez udai thi", "line": "x", "answer": "लाल पतंग"}], "not_there": []}


def test_rows(tmp_path, monkeypatch):
    ps = [{"id": f"e{i}", "src": "anulm_written", "lang": "en", "group": "s", "text": f"Asha flew a red kite. Day {i} was windy."} for i in range(3)]
    ps += [{"id": f"h{i}", "src": "anulm_written", "lang": "hi", "group": "s", "text": f"आशा ने लाल पतंग उड़ाई। दिन {i} था।"} for i in range(2)]
    monkeypatch.setattr(G, "passages", lambda: ps)
    monkeypatch.setattr(G, "ask", fake)
    monkeypatch.setattr(G, "tests", lambda: (set(), set()))
    a = argparse.Namespace(out=tmp_path, limit=0, hours=0, model="fake", cpu=True)
    G.gen(a)
    G.gen(a)                                                       # a second start does nothing twice
    assert len((tmp_path / "raw.jsonl").read_text(encoding="utf-8").splitlines()) == 5
    G.finish(a)
    rows = [json.loads(x) for n in ("train", "validation") for x in (tmp_path / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["answer"] for r in rows} == {"red kite", "लाल पतंग"}          # "a mango" is not in the passage; duplicates are dropped
    assert all(r["answer"] in r["question"] and r["question"].startswith("[1] ") for r in rows)
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["publish"] is False


def test_no_test_passages():
    if not (ROOT / "data/edtech/open/chunks.jsonl").exists():
        pytest.skip("no data here")
    held = {c["id"] for c in G.gold_chunks()}
    ps = G.passages()
    _, runs = G.tests()
    assert len(held) == 74 and not held & {p["id"] for p in ps}
    assert {p["src"] for p in ps} == {"anulm_written", "diksha_cc_by", "openstax_cc_by"} and not any(G.runs(p["text"]) & runs for p in ps)
