"""Does the book search stay quiet when the passage is near the question but does not answer it? (20 Dec 2026)

    python -X utf8 edtech/packs/vectors/near_miss_bench.py

near_miss_queries.jsonl: 60 questions on the Class 6 science pack (dev: the rule may be chosen on these) and 60 on social science (test:
reported only). Half are answered by a passage of the pack, half are on the same subject and not answered there ("why do plants need
sunlight"). Prints how many of each a rule accepts. Runs on the CPU. Writes out/near_miss_hits.json.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "sqlite")]
import pack_store as ps            # noqa: E402
from embed import Embedder         # noqa: E402

PACKS = ROOT / "mobile/android/app/src/main/assets/packs"


def collect() -> list[dict]:
    """Every question with the facts of its three hits: words shared, the rarity-weighted share of the question they cover, cosine."""
    rows, emb, open_ = [json.loads(x) for x in open(HERE / "near_miss_queries.jsonl", encoding="utf-8")], Embedder(threads=4), {}
    for r in rows:
        if r["pack"] not in open_:
            db = Path(tempfile.mkdtemp()) / "s.sqlite"
            ps.build_file(PACKS / f"{r['pack']}_v1.pack", db)
            c = ps.connect(db)
            docs = [set(w.split()) | set(k.split()) for w, k in c.execute("SELECT words, keys FROM chunks_fts ORDER BY rowid")]
            open_[r["pack"]] = c, docs, {i: n for n, i in c.execute("SELECT rowid, id FROM chunks")}
        c, docs, row = open_[r["pack"]]
        qw = ps.query_words(r["q"])
        idf = {w: math.log((len(docs) + 1) / (sum(w in d for d in docs) + 0.5)) for w in qw}
        res = ps.search(c, r["q"], "hybrid", None, emb.embed(ps.info(c)["prompt_query"].replace("{query}", r["q"])))
        r["n"], r["hits"] = len(qw), []
        for h in res["hits"]:
            d = docs[row[h["id"]] - 1]
            r["hits"].append({"id": h["id"], "shared": sum(w in d for w in qw), "cos": h["cosine"],
                              "cover": sum(idf[w] for w in qw if w in d) / (sum(idf.values()) or 1), "accepted": h["accepted"]})
    return rows


def main():
    rows = collect()
    words = lambda n, h: h["shared"] >= 2 and h["shared"] * 2 >= n
    rules = {"now: words or cos 0.40": lambda n, h: words(n, h) or h["cos"] >= 0.40, "words only": words}
    for t in (0.40, 0.45, 0.50, 0.55, 0.60):
        rules[f"cos {t:.2f}"] = lambda n, h, t=t: h["cos"] >= t
    for t, u in ((0.45, 0.35), (0.50, 0.35), (0.50, 0.40), (0.55, 0.40), (0.55, 0.45)):
        rules[f"cos {t:.2f}, or words and cos {u:.2f}"] = lambda n, h, t=t, u=u: h["cos"] >= t or (words(n, h) and h["cos"] >= u)
    for t, u in ((0.45, 0.6), (0.50, 0.6), (0.50, 0.7), (0.55, 0.6), (0.55, 0.7)):
        rules[f"cos {t:.2f}, or rare words {u:.1f} and cos 0.40"] = lambda n, h, t=t, u=u: h["cos"] >= t or (h["shared"] >= 2 and h["cover"] >= u and h["cos"] >= 0.40)
    print("| rule | dev: answered / near miss accepted | test: answered / near miss accepted |\n|---|---|---|")
    for name, f in rules.items():
        n = lambda part, ok: sum(any(f(r["n"], h) for h in r["hits"]) for r in rows if r["part"] == part and r["in_pack"] == ok)
        print(f"| {name} | {n('dev', True)} / {n('dev', False)} of 30 | {n('test', True)} / {n('test', False)} of 30 |")
    for part in ("dev", "test"):
        for ok in (True, False):
            v = sorted(max(h["cos"] for h in r["hits"]) for r in rows if r["part"] == part and r["in_pack"] == ok)
            print(part, "answered by the pack" if ok else "near miss", "best cosine: min %.2f, quarter %.2f, middle %.2f, three quarters %.2f, max %.2f" % (v[0], v[7], v[15], v[22], v[-1]))
    with open(HERE / "out" / "near_miss_hits.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
