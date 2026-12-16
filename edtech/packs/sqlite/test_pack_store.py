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
    assert m["schema"] == "2" and m["dims"] == "256" and m["min_cosine"] == "0.4" and m["rrf_k"] == "60" and m["depth"] == "20"
    assert m["pack_sha256"] == pack["sha256"] and m["class"] == "10" and m["subject"] == "maths"
    assert c.execute("SELECT vec_version()").fetchone()[0] == "v0.1.9"


def test_words_rule():
    assert ps.words("नियम") == ps.words("नयिम") == ["नयम"]
    # pagetext-v2: joiners removed, NFC (a nukta letter as one code point or two is one word)
    assert ps.words("क्\u200dषेत्रफल") == ps.words("क्\u200cषेत्रफल") == ps.words("क्षेत्रफल") == ["कषतरफल"]
    assert ps.words("\u095bमीन") == ps.words("ज\u093cमीन")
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


def test_meta_pins_the_embedding_and_tokenizer(store):
    c, pack, _ = store
    m = ps.info(c)
    assert m["text_norm"] == "pagetext-v2" and m["tokenize"] == ps.TOKENIZE
    assert m["model_sha256"] == "ad1dfee81a70f7944b9b9d1cc6e48075b832881cf33fab2f2b248be78f3f0043"
    assert m["prompt_doc"] == "title: {chapter}: {topic} | text: {text}"
    assert m["sources"].startswith("chunks.jsonl:") and " vectors.f16:" in m["sources"]
    sql = c.execute("SELECT sql FROM sqlite_master WHERE name = 'chunks_fts'").fetchone()[0]
    assert "remove_diacritics 2 categories 'L* N* Co M*'" in sql
    # the FTS5 tokenizer keeps vowel signs and the virama inside a word (they are not separators)
    assert c.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", ['"नयम"']).fetchone()[0] >= 0
    c2 = __import__("sqlite3").connect(":memory:")
    c2.execute(f"CREATE VIRTUAL TABLE t USING fts5(x, tokenize = \"{ps.TOKENIZE}\")")
    c2.execute("INSERT INTO t VALUES ('त्रिभुज नियम')")
    assert c2.execute("SELECT count(*) FROM t WHERE t MATCH '\"त्रिभुज\"'").fetchone()[0] == 1
    assert c2.execute("SELECT count(*) FROM t WHERE t MATCH '\"भुज\"'").fetchone()[0] == 0     # not split at the virama/sign
    d = __import__("sqlite3").connect(":memory:")
    d.execute("CREATE VIRTUAL TABLE t USING fts5(x)")                                         # default unicode61
    d.execute("INSERT INTO t VALUES ('त्रिभुज नियम')")
    assert d.execute("SELECT count(*) FROM t WHERE t MATCH '\"भुज\"'").fetchone()[0] == 1   # split there


def test_unpinned_vectors_are_not_used(tmp_path):
    import io, json, zipfile
    z = zipfile.ZipFile(PACK)
    man = json.loads(z.read("manifest.json"))
    del man["embedding"]["model_sha256"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as o:
        for n in z.namelist():
            o.writestr(n, json.dumps(man) if n == "manifest.json" else z.read(n))
    p = ps.read_pack(buf.getvalue())
    assert p["vectors"] is None and "not pinned" in p["vector_note"]


def test_embed_store_ships_the_same_store(store, tmp_path):
    _, pack, out = store
    info = ps.embed_store(PACK, tmp_path / "with_store.pack")
    import zipfile, json
    z = zipfile.ZipFile(tmp_path / "with_store.pack")
    man = json.loads(z.read("manifest.json"))
    assert man["store"]["schema"] == 2 and man["store"]["text_norm"] == "pagetext-v2" and "store.sqlite" in man["files"]
    (tmp_path / "shipped.sqlite").write_bytes(z.read("store.sqlite"))
    assert ps.compare(out, tmp_path / "shipped.sqlite") == []      # equal to a fresh build (meta without built_by)
    # the pack with the store still reads, and its chunks/vectors (so the store's sources) are unchanged
    p2 = ps.read_pack((tmp_path / "with_store.pack").read_bytes())
    assert p2["sources"] == pack["sources"] and info["store_bytes"] > 0
