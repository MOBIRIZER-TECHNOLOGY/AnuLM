"""The study-pack SQLite store on the PC: the same schema, rows and search as the Android SDK's PackStore.

    python -X utf8 edtech/packs/sqlite/pack_store.py build <pack.zip or .pack> <out.sqlite>
    python -X utf8 edtech/packs/sqlite/pack_store.py search <store.sqlite> "<question>" [--mode keyword|vector|hybrid]
    python -X utf8 edtech/packs/sqlite/pack_store.py compare <a.sqlite> <b.sqlite>     (e.g. a phone-built store)
    python -X utf8 edtech/packs/sqlite/pack_store.py embed-store <in.pack> <out.pack>   (ship the PC-built store in the pack)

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
import unicodedata
import zipfile
from pathlib import Path

import regex

SCHEMA_VERSION = 2          # 2: Hindi-safe words (NFC, no ZWJ/ZWNJ), remove_diacritics 2, more meta keys
TEXT_NORM = "pagetext-v2"
# Marks (Mn, Mc) stay inside a word, so a vowel sign or a virama never splits a Hindi word (the default unicode61
# treats them as separators); remove_diacritics 2 folds Latin accents and leaves Devanagari alone.
TOKENIZE = "unicode61 remove_diacritics 2 categories 'L* N* Co M*'"
STORE_FILE = "store.sqlite"

# ---- TextNorm.kt (= the app's PageText.words / StudyPack.query) ----
STOP = {"the", "a", "an", "is", "are", "of", "in", "to", "and", "what", "which", "how", "why",
        "does", "do", "on", "for", "it", "this", "that", "by", "with", "be", "was", "were",
        "का", "की", "के", "है", "हैं", "में", "से", "को", "और", "क्या", "कौन", "कैसे", "क्यों", "यह", "वह", "पर", "एक", "होता", "होती", "होते"}
SIGNS = regex.compile(r"[ऺ-ॏॕ-ॗऀ-ः]")
WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")
ZW = regex.compile("[\u200c\u200d]")


def clean(t: str) -> str:
    """TextNorm.clean: ZWJ / ZWNJ removed, then Unicode NFC (index and query alike)."""
    return unicodedata.normalize("NFC", ZW.sub("", t))


def words(t: str) -> list[str]:
    out: list[str] = []
    for w in WORD.findall(clean(t).lower()):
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
        f"tokenize = \"{TOKENIZE}\")",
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
    shas = {}
    for name, f in man["files"].items():
        if name not in files:
            raise ValueError(f"pack is missing {name}")
        if hashlib.sha256(files[name]).hexdigest() != f["sha256"].lower():
            raise ValueError(f"pack file {name} does not match its checksum")
        shas[name] = f["sha256"].lower()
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
    vectors, emb, note, vfile = _vectors(man, files, len(chunks))
    sources = "chunks.jsonl:" + shas.get("chunks.jsonl", hashlib.sha256(files["chunks.jsonl"]).hexdigest()) + \
        (f" {vfile}:{shas[vfile]}" if vfile else "")
    cls = man.get("class")
    ver = man.get("version", "")
    return {"sha256": hashlib.sha256(data).hexdigest(), "id": man["pack_id"], "version": "" if ver is None else str(ver),
            "class": int(cls) if cls is not None and str(cls).isdigit() else None, "subject": man.get("subject") or None,
            "language": lang, "chunks": chunks, "vectors": vectors, "embedding": emb, "vector_note": note, "sources": sources}


def _vectors(man: dict, files: dict[str, bytes], n: int):
    """Pack.vectorsOf: (vectors, embedding, note, file). Used only when the manifest pins the model and every vector
    is finite with length 1 (float16 rounding allowed); otherwise (None, None, why, None)."""
    import numpy as np
    e = man.get("embedding")
    if not e:
        return None, None, None, None
    name = e.get("file", "vectors.f16")

    def none(why):
        return None, None, f"vectors not used: {why}", None
    if name not in man["files"]:
        return none(f"{name} is not listed in the manifest")
    b = files.get(name)
    if b is None:
        return none(f"{name} is missing")
    dims, count = int(e.get("dims", 0) or 0), int(e.get("count", n))
    if dims <= 0:
        return none("no dims")
    if count != n:
        return none(f"{count} vectors for {n} chunks")
    if e.get("dtype", "float16") != "float16":
        return none(f"dtype {e.get('dtype')} (want float16)")
    if len(b) != n * dims * 2:
        return none(f"{name} has {len(b)} bytes, want {n * dims * 2}")
    sha = ((e.get("model_sha256") or {}).get("onnx/model_q4.onnx") or "").lower()
    if not regex.fullmatch(r"[0-9a-f]{64}", sha):
        return none("the embedding model is not pinned (model_sha256)")
    v = np.frombuffer(b, dtype="<f2").astype(np.float32).reshape(n, dims)
    for i in range(n):
        if not np.all(np.isfinite(v[i])):
            return none(f"vector {i + 1} is not finite")
        norm = float(np.sqrt(np.sum(v[i].astype(np.float64) ** 2)))
        if abs(norm - 1.0) > 0.01:
            return none(f"vector {i + 1} has length {norm:.3f}, not 1")
    fusion = e.get("fusion") or {}
    model = " @ ".join(x for x in (e.get("model") or "", e.get("revision") or "") if x)
    emb = {"dims": dims, "model_sha256": sha,
           "prompt_query": e.get("prompt_query", "{query}"), "min_cosine": float(e.get("min_cosine", 0.40)),
           "rrf_k": int(fusion.get("k", 60)), "depth": int(fusion.get("depth", 20)),
           "prompt_doc": e.get("prompt_doc") or "", "model": model, "prompt_version": e.get("prompt_version") or ""}
    return v, emb, None, name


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
        c.executemany("INSERT INTO meta(key, value) VALUES (?,?)", list(meta_rows(pack, built_by).items()))


def meta_rows(pack: dict, built_by: str) -> dict:
    """PackStore.meta: the store's meta rows for this pack."""
    e = pack["embedding"] if pack["vectors"] is not None else None
    return {"schema": str(SCHEMA_VERSION), "pack_id": pack["id"], "pack_version": pack["version"], "pack_sha256": pack["sha256"],
            "chunks": str(len(pack["chunks"])), "class": "" if pack["class"] is None else str(pack["class"]),
            "subject": pack["subject"] or "", "language": pack["language"] or "", "dims": str(e["dims"] if e else 0),
            "model_sha256": e["model_sha256"] if e else "", "prompt_query": e["prompt_query"] if e else "",
            "min_cosine": kotlin_double(e["min_cosine"] if e else 0.40), "rrf_k": str(e["rrf_k"] if e else 60),
            "depth": str(e["depth"] if e else 20), "text_norm": TEXT_NORM, "built_by": built_by,
            "prompt_doc": e["prompt_doc"] if e else "", "embed_model": e["model"] if e else "",
            "prompt_version": e["prompt_version"] if e else "", "sources": pack["sources"], "tokenize": TOKENIZE}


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


def embed_store(pack_path: str | Path, out_pack: str | Path) -> dict:
    """Writes <out_pack>: the pack with the PC-built store added as store.sqlite (manifest files + "store"), so the
    phone copies it instead of building (PackStores.open, Source.PREBUILT). The store's meta pack_sha256 is the
    input pack's; the phone sets it to the new pack's after checking every other meta row."""
    import tempfile
    data = Path(pack_path).read_bytes()
    with tempfile.TemporaryDirectory() as td:
        db = build_file(pack_path, Path(td) / STORE_FILE, "pc")
        sb = db.read_bytes()
    zin = zipfile.ZipFile(io.BytesIO(data))
    man = json.loads(zin.read("manifest.json").decode("utf-8"))
    man["files"] = {k: v for k, v in man["files"].items() if k != STORE_FILE}
    man["files"][STORE_FILE] = {"sha256": hashlib.sha256(sb).hexdigest(), "size": len(sb)}
    man["store"] = {"file": STORE_FILE, "schema": SCHEMA_VERSION, "text_norm": TEXT_NORM, "tokenize": TOKENIZE,
                    "sqlite_vec": "v0.1.9", "built_by": "edtech/packs/sqlite/pack_store.py"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for info_ in zin.infolist():
            name = info_.filename.rsplit("/", 1)[-1]
            if name in ("manifest.json", STORE_FILE):
                continue
            zout.writestr(info_, zin.read(info_.filename))
        zout.writestr("manifest.json", json.dumps(man, ensure_ascii=False, indent=1))
        zout.writestr(STORE_FILE, sb)
    Path(out_pack).write_bytes(buf.getvalue())
    return {"store_bytes": len(sb), "pack_bytes_in": len(data), "pack_bytes_out": len(buf.getvalue()),
            "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}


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
    es = sub.add_parser("embed-store"); es.add_argument("pack"); es.add_argument("out")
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
    elif a.cmd == "embed-store":
        print(json.dumps(embed_store(a.pack, a.out), indent=1))
    else:
        diff = compare(a.a, a.b)
        print("identical (schema, meta without built_by, chunks, fts rows, vectors)" if not diff else f"differ in: {diff}")
        return 1 if diff else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
