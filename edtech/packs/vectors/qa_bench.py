"""How well EmbeddingGemma matches a child's reworded question to the answer bank (qa.jsonl of the Class 6
packs), to pick the cosine a vector match needs. Bank questions are embedded with the QUERY prompt (both
sides are questions). Dev set: qa_paraphrases.jsonl (our own rewordings of bank questions and off-topic
questions; not an eval set).

    <venv python> -X utf8 edtech/packs/vectors/qa_bench.py [dims]
    <venv python> -X utf8 edtech/packs/vectors/qa_bench.py fixture <out.jsonl>   (the JVM test's query vectors)
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from embed import Embedder  # noqa: E402

PACKS = ROOT / "mobile/android/app/src/main/assets/packs"


def bank() -> list[dict]:
    rows = []
    for s in ("english", "hindi", "maths", "science", "social"):
        with zipfile.ZipFile(PACKS / f"class6_{s}_v1.pack") as z:
            rows += [json.loads(l) | {"subject": s} for l in z.read("qa.jsonl").decode("utf-8").splitlines() if l.strip()]
    return rows


def main():
    dims = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    rows = bank()
    cache = HERE / "out" / f"qa_vecs_{dims}.npy"
    e = Embedder(threads=4)
    if cache.exists() and np.load(cache).shape[0] == len(rows):
        V = np.load(cache)
    else:
        V = np.stack([e.query(r["question"], dims) for r in rows]).astype(np.float32)
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, V)
    tests = [json.loads(l) for l in (HERE / "qa_paraphrases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r["id"] for r in rows]
    res = []
    for t in tests:
        q = e.query(t["q"], dims)
        s = V @ q
        same = np.array([r["lang"] == t["lang"] for r in rows])
        s2 = np.where(same, s, -1)
        k = int(s2.argmax())
        res.append({"q": t["q"], "want": t["id"], "got": ids[k], "cos": round(float(s2[k]), 3),
                    "rank_of_want": (int((s2 > s2[ids.index(t["id"])]).sum()) + 1) if t["id"] in ids else None,
                    "got_q": rows[k]["question"][:80]})
    for r in res:
        print(("OK " if r["want"] == r["got"] else ("-- " if r["want"] is None else "XX ")), r["cos"], r["rank_of_want"], "|", r["q"][:60], "->", r["got_q"])
    close = [r for r in res if r["want"]]
    far = [r for r in res if not r["want"]]
    for T in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        hit = sum(r["want"] == r["got"] and r["cos"] >= T for r in close)
        wrong = sum(r["want"] != r["got"] and r["cos"] >= T for r in close)
        fa = sum(r["cos"] >= T for r in far)
        print(f"T={T}: close right {hit}/{len(close)}, close wrong {wrong}, far accepted {fa}/{len(far)}")



def fixture(out: str, dims: int = 256) -> None:
    """The dev questions with their query vectors, for the app's JVM test (AnswerBankTest): the phone's matcher
    must give the PC's answers on the same vectors."""
    e = Embedder(threads=4)
    tests = [json.loads(l) for l in (HERE / "qa_paraphrases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    with open(out, "w", encoding="utf-8") as f:
        for t in tests:
            f.write(json.dumps({**t, "vec": [round(float(x), 6) for x in e.query(t["q"], dims)]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "fixture":
        fixture(sys.argv[2])
    else:
        main()
