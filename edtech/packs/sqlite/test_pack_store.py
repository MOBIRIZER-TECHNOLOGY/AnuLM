"""Tests of the PC pack store (pytest). Skipped without sqlite-vec.

    python -X utf8 -m pytest -q edtech/packs/sqlite/test_pack_store.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACK = ROOT / "mobile/android/app/src/main/assets/packs/class10_maths_hi_v2.pack"
sys.path.insert(0, str(HERE))
sqlite_vec = pytest.importorskip("sqlite_vec")
import pack_store as ps  # noqa: E402


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = ps.build_file(PACK, tmp_path_factory.mktemp("s") / "store.sqlite")
    c = ps.connect(out)
    yield c, ps.read_pack(PACK.read_bytes()), out
    c.close()


def test_schema_and_counts(store):
    c, pack, _ = store
    names = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"meta", "chunks", "chunks_fts", "chunks_vec"} <= names
    cols = [r[1] for r in c.execute("PRAGMA table_info(chunks)")]
    assert cols[:8] == ["id", "text", "class", "subject", "chapter", "page", "language", "source"]
    for t in ("chunks", "chunks_fts", "chunks_vec"):
        assert c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] == 102
    assert c.execute("SELECT count(*) FROM chunks c JOIN chunks_fts f ON f.rowid = c.rowid AND f.id = c.id").fetchone()[0] == 102
    assert c.execute("SELECT count(*) FROM chunks c JOIN chunks_vec v ON v.id = c.id").fetchone()[0] == 102
    m = ps.info(c)
    assert m["schema"] == "1" and m["dims"] == "256" and m["min_cosine"] == "0.4" and m["rrf_k"] == "60" and m["depth"] == "20"
    assert m["pack_sha256"] == pack["sha256"] and m["class"] == "10" and m["subject"] == "maths"
    assert c.execute("SELECT vec_version()").fetchone()[0] == "v0.1.9"


def test_words_rule():
    assert ps.words("नियम") == ps.words("नयिम") == ["नयम"]
    assert ps.query_words("त्रिभुज आसान भाषा में समझाइए") == ["तरभज"]
    assert ps.query_words("AP ka 10th term kaise nikale") == ["ap", "ka", "10th", "term", "nikale"]


def test_keyword_search(store):
    c, _, _ = store
    r = ps.search(c, "गोले का आयतन", "keyword")
    assert r["used"] == "keyword" and r["hits"][0]["chapter_no"] == 12 and r["hits"][0]["accepted"]
    assert math.isnan(r["hits"][0]["cosine"])


def test_vector_self_match_and_fallback(store):
    c, pack, _ = store
    v = pack["vectors"][40]
    r = ps.search(c, "x", "vector", qvec=v)
    assert r["used"] == "vector" and r["hits"][0]["id"] == pack["chunks"][40]["id"]
    assert abs(r["hits"][0]["cosine"] - 1.0) < 1e-3
    assert ps.search(c, "गोले का आयतन", "hybrid", qvec=None)["used"] == "keyword"


def test_filter_both_lists(store):
    c, pack, _ = store
    other = next(ch["chapter"] for ch in pack["chunks"] if ch["chapter"] != pack["chunks"][40]["chapter"])
    r = ps.search(c, pack["chunks"][40]["topic"], "hybrid", {"class": 10, "chapter": other}, qvec=pack["vectors"][40], k=10)
    assert r["hits"] and all(h["chapter"] == other for h in r["hits"])
    assert not ps.search(c, "गोले का आयतन", "keyword", {"class": 9})["hits"]


def test_rrf():
    assert [i for i, _ in ps.rrf([[3, 1, 2], [1, 4]])] == [1, 3, 4, 2]


def test_rebuild_is_identical(store, tmp_path):
    _, _, out = store
    again = ps.build_file(PACK, tmp_path / "again.sqlite")
    assert ps.compare(out, again) == []
