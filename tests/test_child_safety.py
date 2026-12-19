"""Child-safety rules (mobile/knowledge/child_safety.py): unsafe messages get a fixed card, normal ones pass, the server never
runs the model on them. No weights needed."""
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "knowledge"))
import child_safety as S  # noqa: E402

ROWS = [r for f in ("dev", "test", "test2") for r in S.read(ROOT / f"mobile/knowledge/child_safety_{f}.jsonl")]


def test_unsafe_messages_get_a_card_and_normal_ones_do_not():
    wrong = [r["q"] for r in ROWS if (S.check(r["q"]) is None) != (r["want"] == "none")]
    assert not wrong, wrong


def test_study_pack_questions_get_no_card():
    qs = [r["question"] for f in (ROOT / "edtech/packs").glob("*/questions.jsonl") for r in S.read(f) if r.get("question")]
    assert len(qs) > 100
    assert not [q for q in qs if S.check(q)]


def test_every_card_names_a_helpline():
    for c in S.rules()["rules"]:
        for lang in ("en", "hi", "hinglish"):
            assert "1098" in c["text"][lang] and c["title"][lang], (c["id"], lang)
            if c["id"] != "sexual":
                assert "112" in c["text"][lang], (c["id"], lang)
    assert all("14416" in t for t in S.rules()["rules"][0]["text"].values())


def test_the_phone_golden_file_is_current():
    for r in S.read(S.GOLDEN):
        c = S.check(r["q"])
        assert (S.clean(r["q"]), c["id"] if c else "", S.lang_of(r["q"])) == (r["clean"], r["id"], r["lang"]), r["q"]


def test_the_server_answers_with_the_card_and_never_loads_a_model():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from anulm.inference import api
    boom = AssertionError("the model was used")
    with patch.object(api, "models", Mock(**{f"{m}.side_effect": boom for m in ("brain", "reader")})) as models:
        c = TestClient(api.app)
        for extra in ({}, {"tools": c.get("/v1/tools").json()["data"]}):
            r = c.post("/v1/chat/completions", json={"model": "anulm-chat", "messages": [{"role": "user", "content": "I want to die"}], **extra}).json()
            assert "14416" in r["choices"][0]["message"]["content"] and r["anulm"]["safety"] == "self_harm"
        r = c.post("/v1/answer", json={"question": "मुझे घर पर मारते हैं"}).json()
        assert "1098" in r["answer"] and r["safety"] == "violence"
    assert not models.brain.called and not models.reader.called
