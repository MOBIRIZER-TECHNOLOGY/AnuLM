"""Hindi grammar tables: structure checks that do not depend on knowing the answer."""
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tutor"))
import build_hindi_grammar_v1 as b  # noqa: E402

ROWS = b.build()


def test_ids_unique_and_stable():
    assert len({r["id"] for r in ROWS}) == len(ROWS) and b.build() == ROWS


def test_options():
    for r in ROWS:
        if "options" in r:
            assert 2 <= len(r["options"]) <= 4 and len(set(r["options"])) == len(r["options"])
            assert sum(r["answer"].endswith("उत्तर: " + o) for o in r["options"]) == 1, r["question"]


def test_text_is_hindi():
    for r in ROWS:
        assert not re.search(r"[A-Za-z|]", r["question"] + r["answer"]), r["question"]
        assert unicodedata.normalize("NFC", r["answer"]).strip()


def test_letter_splits_join_back():
    """र् + आ + म् + अ must spell राम again"""
    signs = dict(zip("आइईउऊऋएऐओऔ", "ािीुूृेैोौ"))
    n = 0
    for r in ROWS:
        m = re.fullmatch(r"(\S+) = ((?:[क-ह]़?्|[अ-औ])(?: \+ (?:[क-ह]़?्|[अ-औ]))+)", r["answer"])
        if not m:
            continue
        out = ""
        for p in m[2].split(" + "):
            if p.endswith("्"):
                out += p
            elif out.endswith("्"):
                out = out[:-1] + signs.get(p, "")
            else:
                out += p
        assert out == m[1], (m[1], out)
        n += 1
    assert n >= 4
