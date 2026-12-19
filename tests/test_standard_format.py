"""anulm/data/standard.py: every kind of row goes to the one format and back unchanged."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from anulm.data.standard import META, find_media, from_standard, to_standard   # noqa: E402

ROWS = [
    {"question": "2 + 2?", "answer": "4", "lang": "en", "class": 1, "subject": "maths", "id": "x"},
    {"audio": "media/a.wav", "text": "hello", "offset": 0, "seconds": 1.5},
    {"audio": "media/a.wav", "text": "HH AH", "prompt": " phonemes:", "words": "ha"},
    {"image": "media/a.jpg", "text": "a cat", "source": "docci"},
    {"image": "media/a.jpg", "question": "what?", "text": "cat", "answers": ["cat", "a cat"]},
    {"id": "v1", "q": "kal alarm laga do", "lang": "hl", "tool": "set_alarm", "args": {"h": 6}},
    {"prefix": "जर्मन", "answer": "भाषा", "choices": ["भाषा", "पूरे"]},
]


@pytest.mark.parametrize("row", ROWS)
def test_there_and_back(row):
    x = to_standard(row, dataset="d", source="s", license="MIT", split="train", language="en")
    assert all(k in x for k in META) and x["messages"][0]["role"] == "user"
    assert from_standard(json.loads(json.dumps(x, ensure_ascii=False))) == row


def test_old_rows_pass_through():
    assert from_standard(ROWS[0]) is ROWS[0]


def test_media_is_found_above_the_list(tmp_path):
    (tmp_path / "media").mkdir(); (tmp_path / "lists").mkdir()
    (tmp_path / "media" / "a.wav").write_bytes(b"x")
    assert find_media("media/a.wav", tmp_path / "lists" / "l.jsonl") == str((tmp_path / "media" / "a.wav").resolve())
    assert find_media("media/none.wav", tmp_path / "lists" / "l.jsonl") == str(Path("media/none.wav"))


def test_line_separators_cannot_split_a_row():
    import build_data_root as B
    line = B.dump({"text": "a\u2028b\u2029c\x85d"})
    assert len(line.splitlines()) == 1 and json.loads(line)["text"] == "a\u2028b\u2029c\x85d"


def test_a_row_made_from_an_open_book_is_not_called_our_own():
    import build_data_root as B
    lic = {"hindi_wikipedia": "CC BY-SA 4.0", "anulm_written": "Own work"}
    assert B.origin("class1_9_qa_v1", {"src": "hindi_wikipedia", "licence": "CC BY-SA 4.0"}, set(), lic) == ("hindi_wikipedia", "CC-BY-SA-4.0")
    assert B.origin("multistep_v10", {"src": "onestep|massive-hi-IN-train-9"}, set(), lic)[1] == "CC-BY-4.0"
    assert B.origin("tutor_v14", {"src": "anulm_written"}, set(), lic) == ("anulm_written", "own (AnuLM)")
    with pytest.raises(ValueError):
        B.origin("x", {"src": "some_new_book", "licence": "CC BY 4.0"}, set(), lic)


def test_a_code_file_split_by_the_end_marker_keeps_its_credit(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import hashlib

    import pyarrow.parquet as pq

    import build_data_root as B
    pq.write_table(pa.Table.from_pylist([{"text": "a = 1\n<|endoftext|>b = 2\n", "repo_name": "o/r", "path": "x.py", "license": "mit"}]), tmp_path / "part-0000.parquet")
    c = B.code_credits(tmp_path)
    assert all(c[hashlib.md5(t.encode()).digest()] == ("github.com/o/r/x.py", "mit") for t in ("a = 1\n", "b = 2\n"))
