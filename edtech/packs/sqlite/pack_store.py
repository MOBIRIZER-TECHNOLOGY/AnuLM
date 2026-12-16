"""The study-pack SQLite store on the PC: the same schema, rows and search as the Android SDK's PackStore.

    python -X utf8 edtech/packs/sqlite/pack_store.py build <pack.zip or .pack> <out.sqlite>
    python -X utf8 edtech/packs/sqlite/pack_store.py search <store.sqlite> "<question>" [--mode keyword|vector|hybrid]
    python -X utf8 edtech/packs/sqlite/pack_store.py compare <a.sqlite> <b.sqlite>     (e.g. a phone-built store)

Needs sqlite3 with FTS5 (python.org builds have it) and sqlite-vec==0.1.9 (`pip install sqlite-vec`), the version
compiled into the SDK's libanulm_sqlite.so (mobile/android/anulm-sdk/src/main/cpp/VENDORED.txt).
Keep in step with mobile/android/anulm-sdk/src/main/java/ai/anulm/sdk/rag/{PackStore,TextNorm,Search,Pack}.kt:
DDL text, meta keys, the word rule and the search SQL are copies.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sqlite3
import struct
import sys
import zipfile
from pathlib import Path

import regex

SCHEMA_VERSION = 1
TEXT_NORM = "pagetext-v1"

# ---- TextNorm.kt (= the app's PageText.words / StudyPack.query) ----
STOP = {"the", "a", "an", "is", "are", "of", "in", "to", "and", "what", "which", "how", "why",
        "does", "do", "on", "for", "it", "this", "that", "by", "with", "be", "was", "were",
        "का", "की", "के", "है", "हैं", "में", "से", "को", "और", "क्या", "कौन", "कैसे", "क्यों", "यह", "वह", "पर", "एक", "होता", "होती", "होते"}
SIGNS = regex.compile(r"[ऺ-ॏॕ-ॗऀ-ः]")
WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")


def words(t: str) -> list[str]:
    out: list[str] = []
    for w in WORD.findall(t.lower()):
        if len(w) > 1 and w not in STOP:
            s = SIGNS.sub("", w)
            if s and s not in out:
                out.append(s)
    return out


ASK = {w for a in ["समझाइए", "समझाइये", "समझाओ", "समझा", "बताइए", "बताइये", "बताओ", "आसान", "भाषा", "सरल", "कैसे",
                   "निकालें", "निकालते", "निकाले", "निकालो", "करें", "करते", "कीजिए", "ज्ञात", "मतलब", "explain", "simple", "simply",
                   "tell", "please", "about", "find", "kya", "hai", "kaise", "batao", "samjhao"] for w in words(a)}


def query_words(q: str) -> list[str]:
    return [w for w in words(q) if w not in ASK]


def fts_query(ws: list[str]) -> str | None:
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in ws) if ws else None


# ---- PackStore.ddl ----
def ddl(dims: int) -> list[str]:
    out = [
        "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        "CREATE TABLE chunks(id TEXT PRIMARY KEY, text TEXT NOT NULL, class INTEGER NOT NULL, subject TEXT NOT NULL, "
        "chapter TEXT NOT NULL, page TEXT, language TEXT NOT NULL, source TEXT NOT NULL, chapter_no INTEGER, "
        "topic TEXT NOT NULL, keys TEXT NOT NULL)",
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(id UNINDEXED, words, keys, "
        "tokenize = \"unicode61 remove_diacritics 0 categories 'L* N* Co M*'\")",
    ]
    if dims > 0:
        out.append(f"CREATE VIRTUAL TABLE chunks_vec USING vec0(id TEXT PRIMARY KEY, embedding float[{dims}] distance_metric=cosine, "
                   "class INTEGER, subject TEXT, language TEXT, chapter TEXT)")
    return out


def connect(path: str | Path) -> sqlite3.Connection:
    import sqlite_vec
    c = sqlite3.connect(str(path))
    c.enable_load_extension(True)
    sqlite_vec.load(c)
    c.enable_load_extension(False)
    return c


# ---- Pack.kt ----
def read_pack(data: bytes) -> dict:
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            if not n.endswith("/"):
                files[n.rsplit("/", 1)[-1]] = z.read(n)
    man = json.loads(files["manifest.json"].decode("utf-8"))
    for name, f in man["files"].items():
        if name not in files:
            raise ValueError(f"pack is missing {name}")
        if hashlib.sha256(files[name]).hexdigest() != f["sha256"].lower():
            raise ValueError(f"pack file {name} does not match its checksum")
    lang = man.get("lang") or None
    chunks = []
    for line in files["chunks.jsonl"].decode("utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        cn = o.get("chapter_no")
        page = o.get("page")
        chunks.append({"id": o["id"], "text": o["text"], "chapter_no": int(cn) if cn is not None and str(cn).lstrip("-").isdigit() else None,
                       "chapter": o.get("chapter", ""), "topic": o.get("topic", ""), "page": None if page is None else str(page),
                       "language": o.get("lang", lang or ""), "source": o.get("src", ""), "keys": o.get("keys", "")})
    if len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError("pack has duplicate chunk ids")
    vectors, emb = None, None
    e = man.get("embedding")
    if e:
        name = e.get("file", "vectors.f16")
        b = files.get(name) if name in man["files"] else None
        dims, count = int(e.get("dims", 0)), int(e.get("count", len(chunks)))
        if b is not None and dims > 0 and count == len(chunks) and e.get("dtype", "float16") == "float16" and len(b) == len(chunks) * dims * 2:
            import numpy as np
            vectors = np.frombuffer(b, dtype="<f2").astype(np.float32).reshape(len(chunks), dims)
            fusion = e.get("fusion") or {}
            emb = {"dims": dims, "model_sha256": (e.get("model_sha256") or {}).get("onnx/model_q4.onnx", ""),
                   "prompt_query": e.get("prompt_query", "{query}"), "min_cosine": float(e.get("min_cosine", 0.40)),
                   "rrf_k": int(fusion.get("k", 60)), "depth": int(fusion.get("depth", 20))}
    cls = man.get("class")
    return {"sha256": hashlib.sha256(data).hexdigest(), "id": man["pack_id"], "version": str(man.get("version", "")),
            "class": int(cls) if cls is not None and str(cls).isdigit() else None, "subject": man.get("subject") or None,
            "language": lang, "chunks": chunks, "vectors": vectors, "embedding": emb}


def kotlin_double(x: float) -> str:
    """Double.toString() in Kotlin for the values we store (0.4 -> "0.4", 1.0 -> "1.0")."""
    return repr(float(x))


# ---- PackStore.build ----
def build(c: sqlite3.Connection, pack: dict, built_by: str = "pc") -> None:
    e = pack["embedding"] if pack["vectors"] is not None else None
    dims = e["dims"] if e else 0
    cls = pack["class"] or 0
    subj = pack["subject"] or ""
    with c:
        for s in ddl(dims):
            c.execute(s)
        c.executemany("INSERT INTO chunks(rowid, id, text, class, subject, chapter, page, language, source, chapter_no, topic, keys) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      [(i + 1, ch["id"], ch["text"], cls, subj, ch["chapter"], ch["page"], ch["language"], ch["source"],
                        ch["chapter_no"], ch["topic"], ch["keys"]) for i, ch in enumerate(pack["chunks"])])
        c.executemany("INSERT INTO chunks_fts(rowid, id, words, keys) VALUES (?,?,?,?)",
                      [(i + 1, ch["id"], " ".join(words(ch["text"])), " ".join(words(ch["keys"] + " " + ch["topic"] + " " + ch["chapter"])))
                       for i, ch in enumerate(pack["chunks"])])
        if e:
            v = pack["vectors"]
            c.executemany("INSERT INTO chunks_vec(id, embedding, class, subject, language, chapter) VALUES (?,?,?,?,?,?)",
                          [(ch["id"], v[i].astype("<f4").tobytes(), cls, subj, ch["language"], ch["chapter"])
                           for i, ch in enumerate(pack["chunks"])])
        meta = {"schema": str(SCHEMA_VERSION), "pack_id": pack["id"], "pack_version": pack["version"], "pack_sha256": pack["sha256"],
                "chunks": str(len(pack["chunks"])), "class": "" if pack["class"] is None else str(pack["class"]), "subject": subj,
                "language": pack["language"] or "", "dims": str(dims), "model_sha256": e["model_sha256"] if e else "",
                "prompt_query": e["prompt_query"] if e else "", "min_cosine": kotlin_double(e["min_cosine"] if e else 0.40),
                "rrf_k": str(e["rrf_k"] if e else 60), "depth": str(e["depth"] if e else 20), "text_norm": TEXT_NORM, "built_by": built_by}
        c.executemany("INSERT INTO meta(key, value) VALUES (?,?)", list(meta.items()))


def build_file(pack_path: str | Path, out: str | Path, built_by: str = "pc") -> Path:
    out = Path(out)
    if out.exists():
        out.unlink()
    c = connect(out)
    try:
        build(c, read_pack(Path(pack_path).read_bytes()), built_by)
    finally:
        c.close()
    return out


# ---- PackStore.search (the same SQL) ----
def info(c: sqlite3.Connection) -> dict:
    return dict(c.execute("SELECT key, value FROM meta").fetchall())


def filter_sql(prefix: str, f: dict | None) -> tuple[str, list]:
    conds, args = [], []
    for key, col in (("class", "class"), ("subject", "subject"), ("language", "language"), ("chapter", "chapter")):
        if f and f.get(key) is not None:
            conds.append(f"{prefix}{col} = ?")
            args.append(f[key])
    return "".join(" AND " + x for x in conds), args


def rrf(lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    s: dict[int, float] = {}
    for lst in lists:
        for r, i in enumerate(lst):
            s[i] = s.get(i, 0.0) + 1.0 / (k + r + 1)
    return sorted(s.items(), key=lambda x: (-x[1], x[0]))


def truncate(v, dims: int):
    import numpy as np
    v = np.asarray(v[:dims], dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def accept(shared: int, qn: int, cos: float, min_cos: float) -> bool:
    return (shared >= 2 and shared * 2 >= qn) or (not math.isnan(cos) and cos >= min_cos)


def _shared(qs: set[str], w: str | None, k: str | None) -> int:
    have = set((w or "").split(" ")) | set((k or "").split(" "))
    return sum(1 for x in qs if x in have)


def search(c: sqlite3.Connection, q: str, mode: str = "hybrid", flt: dict | None = None, qvec=None, k: int = 3,
           min_shared: int = 1, key_weight: float = 2.0) -> dict:
    m = info(c)
    dims, depth, rrf_k, min_cos = int(m["dims"]), int(m["depth"]), int(m["rrf_k"]), float(m["min_cosine"])
    qw = query_words(q)
    qv = truncate(qvec, dims) if (mode != "keyword" and qvec is not None and dims > 0) else None
    used = "keyword" if (mode != "keyword" and qv is None) else mode
    kw: list[tuple[int, float, int]] = []
    if used != "vector":
        match = fts_query(qw)
        if match:
            cond, args = filter_sql("c.", flt)
            lim_n = k if used == "keyword" else depth
            lim = f" LIMIT {lim_n}" if min_shared <= 1 else ""
            sql = (f"SELECT c.rowid, bm25(chunks_fts, 0.0, 1.0, {key_weight:.4f}) AS s, chunks_fts.words, chunks_fts.keys "
                   f"FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ?{cond} ORDER BY s, c.rowid{lim}")
            qs = set(qw)
            kw = [(r, -s, _shared(qs, w, kk)) for r, s, w, kk in c.execute(sql, [match] + args)]
            kw = [x for x in kw if x[2] >= min_shared][:lim_n]
    vec: list[tuple[int, float]] = []
    if qv is not None:
        cond, args = filter_sql("", flt)
        sql = (f"WITH knn AS (SELECT id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?{cond}) "
               "SELECT c.rowid, knn.distance FROM knn JOIN chunks c ON c.id = knn.id ORDER BY knn.distance, c.rowid")
        vec = [(r, 1.0 - d) for r, d in c.execute(sql, [qv.astype("<f4").tobytes(), k if used == "vector" else depth] + args)]
    if used == "keyword":
        chosen = [(r, s) for r, s, _ in kw]
    elif used == "vector":
        chosen = vec
    else:
        chosen = rrf([[r for r, _, _ in kw], [r for r, _ in vec]], rrf_k)[:k]
    kw_by = {r: (i + 1, sh) for i, (r, _, sh) in enumerate(kw)}
    vec_by = {r: (i + 1, cs) for i, (r, cs) in enumerate(vec)}
    hits = []
    for r, score in chosen:
        cid, chapter_no, chapter = c.execute("SELECT id, chapter_no, chapter FROM chunks WHERE rowid = ?", (r,)).fetchone()
        if r in kw_by:
            shared = kw_by[r][1]
        else:
            w, kk = c.execute("SELECT words, keys FROM chunks_fts WHERE rowid = ?", (r,)).fetchone()
            shared = _shared(set(qw), w, kk)
        if r in vec_by:
            cos = vec_by[r][1]
        elif qv is not None:
            cos = 1.0 - c.execute("SELECT vec_distance_cosine(embedding, ?) FROM chunks_vec WHERE id = ?",
                                  (qv.astype("<f4").tobytes(), cid)).fetchone()[0]
        else:
            cos = float("nan")
        hits.append({"id": cid, "chapter_no": chapter_no, "chapter": chapter, "score": score, "shared": shared, "cosine": cos,
                     "accepted": accept(shared, len(qw), cos, min_cos)})
    return {"used": used, "hits": hits, "query_words": len(qw)}


# ---- compare two stores (PC-built vs phone-built) ----
def dump(path: str | Path) -> dict:
    c = connect(path)
    try:
        schema = sorted(r[0] for r in c.execute(
            "SELECT sql FROM sqlite_master WHERE name IN ('meta','chunks','chunks_fts','chunks_vec') AND sql IS NOT NULL"))
        meta = {k: v for k, v in c.execute("SELECT key, value FROM meta") if k != "built_by"}
        chunks = c.execute("SELECT rowid, * FROM chunks ORDER BY rowid").fetchall()
        fts = c.execute("SELECT rowid, id, words, keys FROM chunks_fts ORDER BY rowid").fetchall()
        has_vec = c.execute("SELECT count(*) FROM sqlite_master WHERE name = 'chunks_vec'").fetchone()[0]
        vec = c.execute("SELECT id, embedding, class, subject, language, chapter FROM chunks_vec ORDER BY id").fetchall() if has_vec else []
        return {"schema": schema, "meta": meta, "chunks": chunks, "fts": fts, "vec": vec}
    finally:
        c.close()


def compare(a: str | Path, b: str | Path) -> list[str]:
    da, db = dump(a), dump(b)
    return [k for k in da if da[k] != db[k]]


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("pack"); b.add_argument("out")
    s = sub.add_parser("search"); s.add_argument("store"); s.add_argument("q"); s.add_argument("--mode", default="keyword")
    s.add_argument("--k", type=int, default=3)
    cp = sub.add_parser("compare"); cp.add_argument("a"); cp.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "build":
        out = build_file(a.pack, a.out)
        c = connect(out)
        print(json.dumps(info(c), ensure_ascii=False, indent=1))
        print("rows:", {t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("chunks", "chunks_fts")})
        c.close()
    elif a.cmd == "search":
        c = connect(a.store)
        qv = None
        if a.mode != "keyword":
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vectors"))
            from embed import Embedder, PROMPT_QUERY  # noqa: E402
            qv = Embedder().embed(PROMPT_QUERY + a.q)
        print(json.dumps(search(c, a.q, a.mode, qvec=qv, k=a.k), ensure_ascii=False, indent=1))
    else:
        diff = compare(a.a, a.b)
        print("identical (schema, meta without built_by, chunks, fts rows, vectors)" if not diff else f"differ in: {diff}")
        return 1 if diff else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
