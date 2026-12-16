"""Keyword (FTS5) search on Hindi questions: the schema-1 word rule and tokenizer against schema 2's.

    python -X utf8 edtech/packs/sqlite/hindi_fts_bench.py [--out out/hindi_fts_pc.json] [--phone-queries out/hindi_fts_queries.jsonl]

Queries: hindi_queries.jsonl here, 32 Hindi questions: 21 on the class 10 maths pack and 11 on the class 6 packs,
pack questions (questions.jsonl, ids in "src") and our own paraphrases ("own"); each has the chapter and the chunk
that answers it. Nothing is tuned on them. Each query is searched in its own pack's store, keyword mode, k 3, the
store's SQL (bm25 weights words 1, keys 2), at least one shared word.

Two query sets:
  clean   the questions as written (NFC, no joiners: as most keyboards type them)
  typed   the same questions as some keyboards and OCR give them (synthetic): every nukta letter as one code point
          (ज़ U+095B instead of ज + ़ U+093C) and a zero-width joiner / non-joiner after the first two viramas
          that join consonants (क्‍ष, explicit half forms). Only questions with such places change.

Configurations (words column and query words from the same rule, the FTS5 tokenizer of the table):
  default    raw text, plain `unicode61` (the research doc's case: vowel signs and virama split words)
  schema1    TextNorm pagetext-v1, unicode61 remove_diacritics 0 categories 'L* N* Co M*'  (stores until now)
  schema2    TextNorm pagetext-v2 (NFC, no ZWJ/ZWNJ), unicode61 remove_diacritics 2 categories 'L* N* Co M*'
  schema2_marks  as schema2 but vowel signs and virama kept in words (no OCR-tolerant stripping), for comparison
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import pack_store as ps  # noqa: E402

ASSETS = ROOT / "mobile/android/app/src/main/assets/packs"
OLD_TOKENIZE = "unicode61 remove_diacritics 0 categories 'L* N* Co M*'"


def words_v1(t: str) -> list[str]:
    """pagetext-v1: the rule without clean() (no NFC, joiners kept, so they split a word)."""
    out: list[str] = []
    for w in ps.WORD.findall(t.lower()):
        if len(w) > 1 and w not in ps.STOP:
            s = ps.SIGNS.sub("", w)
            if s and s not in out:
                out.append(s)
    return out


def words_marks(t: str) -> list[str]:
    out: list[str] = []
    for w in ps.WORD.findall(ps.clean(t).lower()):
        if len(w) > 1 and w not in ps.STOP and w not in out:
            out.append(w)
    return out


def words_raw(t: str) -> list[str]:
    return t.lower().split()


ASK_V1 = {w for a in ["समझाइए", "समझाइये", "समझाओ", "समझा", "बताइए", "बताइये", "बताओ", "आसान", "भाषा", "सरल", "कैसे",
                      "निकालें", "निकालते", "निकाले", "निकालो", "करें", "करते", "कीजिए", "ज्ञात", "मतलब", "explain", "simple",
                      "simply", "tell", "please", "about", "find", "kya", "hai", "kaise", "batao", "samjhao"] for w in words_v1(a)}
ASK_MARKS = {w for a in ["समझाइए", "बताइए", "बताओ", "कैसे", "निकालें", "निकालते", "करें", "कीजिए", "ज्ञात"] for w in words_marks(a)}

CONFIGS = {
    "default": ("unicode61", words_raw, lambda q: words_raw(q)),
    "schema1": (OLD_TOKENIZE, words_v1, lambda q: [w for w in words_v1(q) if w not in ASK_V1]),
    "schema2": (ps.TOKENIZE, ps.words, ps.query_words),
    "schema2_marks": (ps.TOKENIZE, words_marks, lambda q: [w for w in words_marks(q) if w not in ASK_MARKS]),
}

NUKTA = {"क": "क़", "ख": "ख़", "ग": "ग़", "ज": "ज़", "ड": "ड़", "ढ": "ढ़", "फ": "फ़", "य": "य़"}


def typed(q: str) -> str:
    """The keyboard / OCR form described in the module doc (deterministic)."""
    s = q
    for base, one in NUKTA.items():
        s = s.replace(base + "़", one)
    out, joins = [], 0
    for i, ch in enumerate(s):
        out.append(ch)
        if ch == "्" and joins < 2 and i + 1 < len(s) and unicodedata.category(s[i + 1]) == "Lo":
            out.append("‍" if joins == 0 else "‌")
            joins += 1
    return "".join(out)


def build(pack: dict, tokenize: str, wfn) -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, chapter_no INTEGER)")
    c.execute(f"CREATE VIRTUAL TABLE chunks_fts USING fts5(id UNINDEXED, words, keys, tokenize = \"{tokenize}\")")
    for i, ch in enumerate(pack["chunks"]):
        c.execute("INSERT INTO chunks(rowid, id, chapter_no) VALUES (?,?,?)", (i + 1, ch["id"], ch["chapter_no"]))
        c.execute("INSERT INTO chunks_fts(rowid, id, words, keys) VALUES (?,?,?,?)",
                  (i + 1, ch["id"], " ".join(wfn(ch["text"])), " ".join(wfn(ch["keys"] + " " + ch["topic"] + " " + ch["chapter"]))))
    return c


def search(c: sqlite3.Connection, qw: list[str], k: int = 3) -> list[tuple[str, int]]:
    match = ps.fts_query(qw)
    if not match:
        return []
    sql = ("SELECT c.id, c.chapter_no, bm25(chunks_fts, 0.0, 1.0, 2.0) AS s, chunks_fts.words, chunks_fts.keys FROM chunks_fts "
           "JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ? ORDER BY s, c.rowid LIMIT ?")
    try:
        return [(i, ch) for i, ch, _, _, _ in c.execute(sql, (match, k))]
    except sqlite3.OperationalError:
        return []


def score(rows: list[dict], res: list[list[tuple[str, int]]]) -> dict:
    n = len(rows)
    t1 = sum(1 for r, h in zip(rows, res) if h and h[0][1] == r["chapter_no"])
    t3 = sum(1 for r, h in zip(rows, res) if any(ch == r["chapter_no"] for _, ch in h[:3]))
    k1 = sum(1 for r, h in zip(rows, res) if h and h[0][0] == r["chunk"])
    k3 = sum(1 for r, h in zip(rows, res) if any(i == r["chunk"] for i, _ in h[:3]))
    none = sum(1 for h in res if not h)
    p = lambda x: round(100.0 * x / n, 1)  # noqa: E731
    return {"n": n, "chapter_top1": p(t1), "chapter_top3": p(t3), "chunk_top1": p(k1), "chunk_top3": p(k3), "no_hit": none}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(HERE / "hindi_queries.jsonl"))
    ap.add_argument("--out", default=str(HERE / "out/hindi_fts_pc.json"))
    ap.add_argument("--phone-queries", default=str(HERE / "out/hindi_fts_queries.jsonl"),
                    help="the queries with their typed form, for DevRagBench (--es hindibench)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.queries, encoding="utf-8") if l.strip()]
    packs = {p: ps.read_pack((ASSETS / f"{p}.pack").read_bytes()) for p in sorted({r["pack"] for r in rows})}
    sets = {"clean": [r["q"] for r in rows], "typed": [typed(r["q"]) for r in rows]}
    changed = sum(1 for x, y in zip(sets["clean"], sets["typed"]) if x != y)
    out: dict = {"queries": len(rows), "typed_changed": changed, "packs": list(packs), "scores": {}, "per_query": {}}
    for name, (tok, wfn, qfn) in CONFIGS.items():
        dbs = {p: build(pk, tok, wfn) for p, pk in packs.items()}
        for sname, qs in sets.items():
            res = [search(dbs[r["pack"]], qfn(q)) for r, q in zip(rows, qs)]
            out["scores"][f"{name}/{sname}"] = score(rows, res)
            out["per_query"][f"{name}/{sname}"] = [h[0][0] if h else None for h in res]
    # schema2 here must equal the store code's own keyword search (pack_store.search on a full store)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        same = 0
        stores = {p: ps.connect(ps.build_file(ASSETS / f"{p}.pack", Path(td) / f"{p}.sqlite")) for p in packs}
        for i, r in enumerate(rows):
            h = ps.search(stores[r["pack"]], r["q"], "keyword")["hits"]
            same += (h[0]["id"] if h else None) == out["per_query"]["schema2/clean"][i]
        for c in stores.values():
            c.close()
    out["schema2_equals_store_search"] = f"{same}/{len(rows)}"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.phone_queries, "w", encoding="utf-8") as f:
        for r, t in zip(rows, sets["typed"]):
            f.write(json.dumps({**r, "typed": t}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} queries, typed form changed {changed}; schema2 = store search on {out['schema2_equals_store_search']}")
    print(f"{'config/set':24} ch@1   ch@3   chunk@1 chunk@3 no-hit")
    for k, s in out["scores"].items():
        print(f"{k:24} {s['chapter_top1']:5}  {s['chapter_top3']:5}  {s['chunk_top1']:5}   {s['chunk_top3']:5}   {s['no_hit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
