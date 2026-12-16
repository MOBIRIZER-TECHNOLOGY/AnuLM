"""Scores keyword / vector / hybrid search on the pack store (PC), and compares with the phone's report.

    python -X utf8 edtech/packs/sqlite/score_store.py [--pack <.pack>] [--phone out/ragbench_oppo.json]

Queries: edtech/packs/vectors/student_queries.jsonl (72 student paraphrases with chapter labels; scoring only,
nothing is tuned on them) and the 22 off-topic questions of retrieval_bench.py. Settings are the pack's own
(fusion k 60, depth 20, min_cosine 0.40), unchanged. Query vectors: EmbeddingGemma q4 on the CPU (embed.py).
Writes out/pc_scores.json and out/ragbench_queries.jsonl (the phone bench's input: the same 94 questions).
With --phone, also prints how often the phone's top-3 equals the PC's for each mode.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vectors"))
import pack_store as ps  # noqa: E402

MODES = [("keyword_min2", "keyword", 2), ("keyword", "keyword", 1), ("vector", "vector", 1), ("hybrid", "hybrid", 1)]


def score(rows: list[dict], results: dict[str, list[dict]]) -> dict:
    """rows: the queries ({q, chapter_no|None, chunk|None}); results[mode][i] = {"hits": [...]}."""
    out = {}
    lab = [r for r in rows if r.get("chapter_no") is not None]
    off = [i for i, r in enumerate(rows) if r.get("chapter_no") is None]
    idx = [i for i, r in enumerate(rows) if r.get("chapter_no") is not None]
    for mode, res in results.items():
        t1 = t3 = k1 = k3 = ans = right = 0
        for i in idx:
            r, hits = rows[i], res[i]["hits"]
            chs = [h["chapter_no"] for h in hits[:3]]
            ids = [h["id"] for h in hits[:3]]
            t1 += bool(chs and chs[0] == r["chapter_no"]); t3 += r["chapter_no"] in chs
            k1 += bool(ids and ids[0] == r.get("chunk")); k3 += r.get("chunk") in ids
            first = next((h for h in hits[:3] if h["accepted"]), None)
            ans += first is not None; right += first is not None and first["chapter_no"] == r["chapter_no"]
        n = len(lab)
        out[mode] = {"n": n, "chapter_top1": 100 * t1 / n, "chapter_top3": 100 * t3 / n, "chunk_top1": 100 * k1 / n,
                     "chunk_top3": 100 * k3 / n, "answered": 100 * ans / n, "right": 100 * right / n,
                     "offtopic_answered": sum(1 for i in off if any(h["accepted"] for h in res[i]["hits"][:3])), "offtopic_n": len(off)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(ROOT / "mobile/android/app/src/main/assets/packs/class10_maths_hi_v2.pack"))
    ap.add_argument("--phone", help="the phone's ragbench JSON, to compare")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    from retrieval_bench import OFF_TOPIC
    sq = [json.loads(l) for l in open(HERE.parent / "vectors" / "student_queries.jsonl", encoding="utf-8") if l.strip()]
    rows = [{"q": r["q"], "lang": r["lang"], "chapter_no": int(r["chapter_no"]), "chunk": r["chunk"]} for r in sq]
    rows += [{"q": q, "lang": "offtopic", "chapter_no": None, "chunk": None} for q in OFF_TOPIC]
    (HERE / "out").mkdir(exist_ok=True)
    with open(HERE / "out" / "ragbench_queries.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tmp = Path(tempfile.mkdtemp()) / "store.sqlite"
    t0 = time.perf_counter(); ps.build_file(a.pack, tmp); build_ms = 1000 * (time.perf_counter() - t0)
    c = ps.connect(tmp)
    m = ps.info(c)

    from embed import Embedder
    emb = Embedder(threads=a.threads)
    prompt = m["prompt_query"]
    vecs, emb_ms = [], []
    for r in rows:
        t = time.perf_counter(); vecs.append(emb.embed(prompt.replace("{query}", r["q"]))); emb_ms.append(1000 * (time.perf_counter() - t))

    results, lat = {}, {}
    for name, mode, min_shared in MODES:
        res, ms = [], []
        for r, v in zip(rows, vecs):
            t = time.perf_counter()
            res.append(ps.search(c, r["q"], mode, {"class": 10, "subject": "maths"}, None if mode == "keyword" else v, k=3, min_shared=min_shared))
            ms.append(1000 * (time.perf_counter() - t))
        results[name], lat[name] = res, statistics.median(ms)
    s = score(rows, results)
    for name, _, _ in MODES:
        s[name]["search_ms_median"] = lat[name]
    report = {"build_ms": build_ms, "embed_ms_median": statistics.median(emb_ms), "store": m, "scores": s,
              "top3": {name: [[h["id"] for h in x["hits"]] for x in res] for name, res in results.items()},
              "used": {name: sorted({x["used"] for x in res}) for name, res in results.items()}}
    json.dump(report, open(HERE / "out" / "pc_scores.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"PC store build {build_ms:.0f} ms; embed median {report['embed_ms_median']:.1f} ms")
    print("| mode | ch top-1 | ch top-3 | chunk top-1 | answered | right | off-topic answered | search ms |")
    print("|---|---|---|---|---|---|---|---|")
    for name, v in s.items():
        print(f"| {name} | {v['chapter_top1']:.1f} | {v['chapter_top3']:.1f} | {v['chunk_top1']:.1f} | {v['answered']:.1f} | "
              f"{v['right']:.1f} | {v['offtopic_answered']}/{v['offtopic_n']} | {v['search_ms_median']:.2f} |")
    if a.phone:
        ph = json.load(open(a.phone, encoding="utf-8"))
        for name in report["top3"]:
            p = ph["top3"].get(name)
            if p is None:
                continue
            same = sum(1 for x, y in zip(report["top3"][name], p) if x == y)
            same1 = sum(1 for x, y in zip(report["top3"][name], p) if x[:1] == y[:1])
            print(f"phone vs PC, {name}: top-3 identical {same}/{len(p)}, top-1 identical {same1}/{len(p)}")
    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
