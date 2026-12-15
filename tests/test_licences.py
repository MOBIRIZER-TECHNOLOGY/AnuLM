"""anulm/data/licences.py: the tutor's licence manifest and private-eval guard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anulm.data import licences as L  # noqa: E402


def test_board_books_are_blocked():
    src = L.sources()
    for s in ("ncert_books", "bihar_board_books", "up_board_books", "third_party_ncert_qa"):
        assert not src[s]["train"] and not src[s]["show"]
    assert all(not s.get("eval_only") or not s["train"] for s in src.values())


def test_rows_are_checked():
    bad = L.check_rows([{"src": "gsm8k", "question": "q"}, {"src": "ncert_books", "question": "q"},
                        {"question": "no source"}, {"src": "gsm8k_hi", "question": "q"}])
    assert len(bad) == 3 and "ncert_books" in bad[0]


def test_private_eval_questions_are_refused(monkeypatch):
    monkeypatch.setattr(L, "eval_keys", lambda: {L.key("Find the mean of 5, 8, 12, 15 and 20.")})
    bad = L.check_rows([{"src": "anulm_written", "question": "find the MEAN of 5 8 12 15 and 20"}])
    assert bad and "private eval" in bad[0]
