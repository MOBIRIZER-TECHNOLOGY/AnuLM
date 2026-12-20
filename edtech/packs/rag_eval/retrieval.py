"""Book search as the app runs it: all five Class 6 packs together, then the accept rule. Recall, MRR and wrong accepts. CPU only.

    python -X utf8 edtech/packs/rag_eval/retrieval.py
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
sys.path[:0] = [str(H), str(H.parent / "vectors")]
import retrieval_bench as rb            # noqa: E402  the exact port of StudyPack.search

rb.ASK |= {w for a in "many much have has does did can could will would should there कितने कितनी कितना होते होता होती".split() for w in rb.words(a)}
PACKS = [f"class6_{s}" for s in ("english", "hindi", "maths", "science", "social")]       # the app loads them by name


def load():
    out = []
    for p in PACKS:
        with zipfile.ZipFile(ROOT / f"mobile/android/app/src/main/assets/packs/{p}_v1.pack") as z:
            ch = [json.loads(x) for x in z.read("chunks.jsonl").decode("utf-8").splitlines() if x.strip()]
            qa = [json.loads(x) for x in z.read("qa.jsonl").decode("utf-8").splitlines() if x.strip()]
            out.append((ch, np.frombuffer(z.read("vectors.f16"), "<f2").astype(np.float32).reshape(len(ch), -1), qa))
    return out


def topic(chunk_id: str) -> str:
    a, _, c, d = chunk_id.split("_")
    return f"{a[2:]}_{c}_{d}"


def query_vectors(qs: list[str]) -> dict:
    f = H / "out/query_vecs.npz"
    have = dict(np.load(f)) if f.exists() else {}
    new = [q for q in dict.fromkeys(qs) if q not in have]
    if new:
        from embed import Embedder
        e = Embedder(threads=4)
        have |= {q: e.query(q, 256) for q in new}
        with open(f, "wb") as o:
            np.savez(o, **{q: v for q, v in have.items()})
    return have


class Now:
    """Assistant.fromPack on 20 Dec 2026: each pack ranked alone (k 3), accepted hits put together by fused rank, the first two used."""
    def __init__(self, packs):
        self.p = [(c, v, rb.BM25(c)) for c, v, _ in packs]

    def hits(self, q, v, k=3):
        out, n = [], len(rb.query_words(q))
        for c, m, b in self.p:
            cos = m @ v
            kw = b.search(q, 20, 1)
            fused = {}
            for lst in ([i for i, _ in kw], list(np.argsort(-cos, kind="stable")[:20])):
                for r, i in enumerate(lst):
                    fused[int(i)] = fused.get(int(i), 0) + 1 / (61 + r)
            for i, s in sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]:
                sh = sum(w in b.docs[i] for w in rb.query_words(q))
                out.append({"id": c[i]["id"], "score": s, "shared": sh, "n": n, "cos": float(cos[i])})
        return sorted(out, key=lambda h: -h["score"])                # stable: the pack's place in the list breaks ties

    def ok(self, h):
        return (h["shared"] >= 2 and h["shared"] * 2 >= h["n"]) or h["cos"] >= 0.40


def measure(name, engine, rows, vec, show=False):
    print(f"\n{name}\n| part | in the books | found 1st | in first 3 | MRR | given to the child: right first | right in the two used | wrong only | nothing | not in books: refused |\n|" + "---|" * 10)
    res = {}
    for part in ("dev", "test", "final"):
        for lang in ("all", "en", "hi", "hl"):
            a = [r for r in rows if r["part"] == part and (lang == "all" or r["lang"] == lang)]
            s = dict(n=0, r1=0, r3=0, mrr=0.0, first=0, two=0, wrong=0, none=0, m=0, refused=0)
            for r in a:
                h = engine.hits(r["q"], vec[r["q"]])
                used = [x for x in h if engine.ok(x)][:2]
                if not r["gold"]:
                    s["m"] += 1
                    s["refused"] += not used
                    if show and lang == "all" and used:
                        print("   accepted though not in the books:", r["part"], r["q"], "->", used[0]["id"], round(used[0]["cos"], 2), used[0]["shared"], used[0]["n"])
                    continue
                rank = next((i + 1 for i, x in enumerate(h) if topic(x["id"]) in r["gold"]), 0)
                good = [topic(x["id"]) in r["gold"] for x in used]
                s["n"] += 1
                s["r1"] += rank == 1
                s["r3"] += 0 < rank <= 3
                s["mrr"] += 1 / rank if rank else 0
                s["first"] += bool(good and good[0])
                s["two"] += any(good)
                s["wrong"] += bool(good and not any(good))
                s["none"] += not good
                if show and lang == "all" and not (good and good[0]):
                    print("   missed:", r["part"], r["q"], "| rank", rank, "|", [(x["id"], round(x["cos"], 2), x["shared"], x["n"]) for x in (used or h[:1])])
            n = max(s["n"], 1)
            res[part, lang] = s
            print(f"| {part} {lang} | {s['n']} | {s['r1'] / n:.0%} | {s['r3'] / n:.0%} | {s['mrr'] / n:.2f} | {s['first'] / n:.0%} | {s['two'] / n:.0%} | {s['wrong']} | {s['none']} | {s['refused']} of {s['m']} |")
    return res


if __name__ == "__main__":
    rows = [json.loads(x) for x in open(H / "questions.jsonl", encoding="utf-8")]
    packs = load()
    ids = {topic(c["id"]) for ch, _, _ in packs for c in ch}
    assert all(g in ids for r in rows for g in r["gold"])
    measure("Today", Now(packs), rows, query_vectors([r["q"] for r in rows]), show=True)
