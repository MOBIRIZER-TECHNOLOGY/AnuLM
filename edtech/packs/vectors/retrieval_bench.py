"""Keyword (BM25, the app's StudyPack.search) vs EmbeddingGemma vectors vs hybrid, on the pack's own questions.

    python -X utf8 edtech/packs/vectors/retrieval_bench.py [--pack-dir edtech/packs/class10_maths_hi] [--threads 4]

Queries: the pack's questions.jsonl (each has chapter_no) and student_queries.jsonl here (72 paraphrased
student questions in Hindi, English and Hinglish, written for this test, each labelled with chapter and
chunk). No eval or test set is read. Prints CPU speed, RAM, the accuracy table (markdown) and writes
out/bench.json next to this file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import regex

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# ---- port of PageText.words / StudyPack.search (Kotlin), kept exact ----
STOP = {"the", "a", "an", "is", "are", "of", "in", "to", "and", "what", "which", "how", "why",
        "does", "do", "on", "for", "it", "this", "that", "by", "with", "be", "was", "were",
        "का", "की", "के", "है", "हैं", "में", "से", "को", "और", "क्या", "कौन", "कैसे", "क्यों", "यह", "वह", "पर", "एक", "होता", "होती", "होते"}
SIGNS = regex.compile(r"[ऺ-ॏॕ-ॗऀ-ः]")
WORD = regex.compile(r"[\p{L}\p{M}\p{N}]+")


def words(t: str) -> list[str]:
    out = []
    for w in WORD.findall(t.lower()):
        if len(w) > 1 and w not in STOP:
            w = SIGNS.sub("", w)
            if w and w not in out:
                out.append(w)
    return out


ASK = {w for a in ["समझाइए", "समझाइये", "समझाओ", "समझा", "बताइए", "बताइये", "बताओ", "आसान", "भाषा", "सरल", "कैसे",
                   "निकालें", "निकालते", "निकाले", "निकालो", "करें", "करते", "कीजिए", "ज्ञात", "मतलब", "explain", "simple", "simply",
                   "tell", "please", "about", "find", "kya", "hai", "kaise", "batao", "samjhao"] for w in words(a)}


def query_words(q: str) -> set[str]:
    return {w for w in words(q) if w not in ASK}


class BM25:
    def __init__(self, chunks: list[dict]):
        self.docs = []
        for c in chunks:
            m: dict[str, int] = {}
            for w in words(c["text"]): m[w] = m.get(w, 0) + 1
            for w in words(c.get("keys", "") + " " + c.get("topic", "") + " " + c.get("chapter", "")): m[w] = m.get(w, 0) + 2
            self.docs.append(m)
        self.df: dict[str, int] = {}
        for m in self.docs:
            for w in m: self.df[w] = self.df.get(w, 0) + 1
        self.avg = max(sum(sum(m.values()) for m in self.docs) / len(self.docs), 1.0)

    def search(self, q: str, k: int, min_shared: int) -> list[tuple[int, float]]:
        qw = query_words(q)
        if not qw: return []
        n = len(self.docs); out = []
        for i, m in enumerate(self.docs):
            shared = sum(1 for w in qw if w in m)
            if shared < min_shared: continue
            ln_ = sum(m.values()); s = 0.0
            for w in qw:
                tf = m.get(w)
                if tf is None: continue
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * ln_ / self.avg))
            out.append((i, s))
        out.sort(key=lambda x: -x[1])        # stable, like Kotlin sortedByDescending
        return out[:k]


OFF_TOPIC = ["What is the capital of India", "भारत की राजधानी क्या है", "aaj mausam kaisa hai", "set an alarm for 6 am",
             "photosynthesis kya hai", "प्रकाश संश्लेषण क्या है", "who wrote Ramayana", "Newton ka pehla niyam", "ohm's law explain",
             "mujhe ek joke sunao", "call mummy", "विद्युत धारा का SI मात्रक", "what is an acid", "how to make tea",
             "भारत का प्रधानमंत्री कौन है", "translate hello to hindi", "cricket score batao", "periodic table first element",
             "write a letter to principal for leave", "कोशिका किसे कहते हैं", "speed of light", "padhai me mann kaise lagaye"]
MIN_COSINE = 0.40


def rrf(lists: list[list[int]], k: int = 60) -> list[int]:
    s: dict[int, float] = {}
    for lst in lists:
        for r, i in enumerate(lst):
            s[i] = s.get(i, 0.0) + 1.0 / (k + r + 1)
    return [i for i, _ in sorted(s.items(), key=lambda x: (-x[1], x[0]))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", default=str(HERE.parent / "class10_maths_hi"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    pd = Path(a.pack_dir)
    chunks = [json.loads(l) for l in open(pd / "chunks.jsonl", encoding="utf-8") if l.strip()]
    pq = [json.loads(l) for l in open(pd / "questions.jsonl", encoding="utf-8") if l.strip()]
    sq = [json.loads(l) for l in open(HERE / "student_queries.jsonl", encoding="utf-8") if l.strip()]
    sets = {
        "pack questions (173)": [(q["question"], int(q["chapter_no"]), None) for q in pq],
        "student paraphrases (72)": [(q["q"], int(q["chapter_no"]), q["chunk"]) for q in sq],
    }
    ch_of = [int(c["chapter_no"]) for c in chunks]
    id_of = [c["id"] for c in chunks]

    from embed import Embedder, PROMPT_QUERY, doc_text, truncate, MODEL_DIR
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter(); emb = Embedder(threads=a.threads); t_load = time.perf_counter() - t0
    rss_load = proc.memory_info().rss

    # tokenizer parity with the reference HF tokenizer on every prompt we embed
    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    texts = [doc_text(c, t) for c in chunks for t in (True, False)] + [PROMPT_QUERY + q for s in sets.values() for q, _, _ in s]
    tok_bad = sum(1 for t in texts if emb.tok.encode(t) != hf.encode(t).ids)
    ntok = [len(emb.tok.encode(t)) for t in texts]

    t0 = time.perf_counter(); D_title = np.stack([emb.embed(doc_text(c, True)) for c in chunks]); t_docs = time.perf_counter() - t0
    D_none = np.stack([emb.embed(doc_text(c, False)) for c in chunks])
    Q, qtimes = {}, []
    for name, s in sets.items():
        vs = []
        for q, _, _ in s:
            t1 = time.perf_counter(); vs.append(emb.query(q)); qtimes.append(time.perf_counter() - t1)
        Q[name] = np.stack(vs)
    rss_peak = proc.memory_info().peak_wset if hasattr(proc.memory_info(), "peak_wset") else proc.memory_info().rss
    bm = BM25(chunks)

    def trunc_rows(M, d):
        M = M[:, :d]; return M / np.linalg.norm(M, axis=1, keepdims=True)

    def rank_vec(qv, D): return list(np.argsort(-(D @ qv), kind="stable"))

    schemes = {}
    for dims in (768, 512, 256, 128):
        schemes[f"vector {dims}d"] = ("vec", dims, True)
    schemes["vector 256d, title none"] = ("vec", 256, False)
    schemes["vector 256d fp16"] = ("vec16", 256, True)
    for dims in (768, 256, 128):
        schemes[f"hybrid RRF bm25+vec {dims}d"] = ("rrf", dims, True)

    rows = []
    def score(rank_fn, s, qvecs):
        c1 = c3 = k1 = k3 = 0; nk = 0
        for j, (q, ch, cid) in enumerate(s):
            r = rank_fn(q, qvecs[j] if qvecs is not None else None)
            top = [ch_of[i] for i in r[:3]]
            c1 += bool(top[:1] and top[0] == ch); c3 += ch in top
            if cid:
                nk += 1; ids = [id_of[i] for i in r[:3]]
                k1 += bool(ids[:1] and ids[0] == cid); k3 += cid in ids
        n = len(s)
        return (100 * c1 / n, 100 * c3 / n, (100 * k1 / nk) if nk else None, (100 * k3 / nk) if nk else None)

    out = {}
    for name, s in sets.items():
        res = {}
        res["BM25 app (min 2 shared words)"] = score(lambda q, v: [i for i, _ in bm.search(q, 10, 2)], s, None)
        res["BM25 (min 1 shared word)"] = score(lambda q, v: [i for i, _ in bm.search(q, 10, 1)], s, None)
        for sname, (kind, dims, title) in schemes.items():
            D = trunc_rows(D_title if title else D_none, dims)
            if kind == "vec16": D = D.astype(np.float16).astype(np.float32)
            Qd = trunc_rows(Q[name], dims)
            if kind in ("vec", "vec16"):
                res[sname] = score(lambda q, v: rank_vec(v, D), s, Qd)
            else:
                res[sname] = score(lambda q, v: rrf([[i for i, _ in bm.search(q, 20, 1)], rank_vec(v, D)[:20]]), s, Qd)
        out[name] = res

    print(f"tokenizer: {len(texts)} prompts, {tok_bad} differ from HF tokenizer.json; tokens per prompt median "
          f"{int(np.median(ntok))}, max {max(ntok)}")
    print(f"CPU ({a.threads} threads): load {t_load:.2f} s; query {1000*np.median(qtimes):.1f} ms median, "
          f"{1000*np.percentile(qtimes, 95):.1f} ms p95; {len(chunks)} chunks embedded in {t_docs:.1f} s "
          f"({1000*t_docs/len(chunks):.0f} ms each)")
    print(f"RAM: +{(rss_load-rss0)/2**20:.0f} MB after load, peak working set {rss_peak/2**20:.0f} MB (whole process)")
    # how often the app's keyword search finds nothing at all
    for name, s in sets.items():
        none = sum(1 for q, _, _ in s if not bm.search(q, 3, 2))
        print(f"{name}: keyword search (min 2) returns nothing for {none}/{len(s)}")
    print()
    print("| scheme | " + " | ".join(f"{n}: ch top-1 / top-3" for n in sets) + " | paraphrases: chunk top-1 / top-3 |")
    print("|---|" + "---|" * (len(sets) + 1))
    for sname in out[next(iter(sets))]:
        cells = [f"{out[n][sname][0]:.1f} / {out[n][sname][1]:.1f}" for n in sets]
        k = out["student paraphrases (72)"][sname]
        print(f"| {sname} | " + " | ".join(cells) + f" | {k[2]:.1f} / {k[3]:.1f} |")

    # The answer decision as the app makes it (Assistant.fromPack without the chapter-name path): keyword hits need
    # >= 2 shared words and >= half the question's words; hybrid (StudyPack.accept) also takes cosine >= MIN_COSINE.
    D = trunc_rows(D_title, 256)
    def shared_n(q, i):
        qw = query_words(q); return sum(1 for w in qw if w in bm.docs[i]), len(qw)
    def app_answer(q, v):
        hs = [(i, sh) for i, _ in bm.search(q, 3, 2) for sh in [shared_n(q, i)[0]]]
        qn = len(query_words(q))
        hs = [i for i, sh in hs if sh >= 2 and sh * 2 >= qn]
        return hs[0] if hs else None
    def hybrid_answer(q, v):
        v = truncate(v, 256); cos = D @ v
        order = rrf([[i for i, _ in bm.search(q, 20, 1)], list(np.argsort(-cos, kind="stable"))[:20]])[:3]
        for i in order:
            sh, qn = shared_n(q, i)
            if (sh >= 2 and sh * 2 >= qn) or cos[i] >= MIN_COSINE: return i
        return None
    offv = [emb.query(q) for q in OFF_TOPIC]
    print()
    print("| answer decision (256d) | " + " | ".join(f"{n}: answered / right chapter" for n in sets) + f" | off-topic ({len(OFF_TOPIC)}): answered |")
    print("|---|" + "---|" * (len(sets) + 1))
    decision = {}
    for label, fn in (("keyword only (app today)", app_answer), ("hybrid + accept", hybrid_answer)):
        cells = []
        for name, s_ in sets.items():
            got = [fn(q, Q[name][j]) for j, (q, _, _) in enumerate(s_)]
            ans = sum(g is not None for g in got); right = sum(g is not None and ch_of[g] == ch for g, (_, ch, _) in zip(got, s_))
            cells.append(f"{100*ans/len(s_):.1f}% / {100*right/len(s_):.1f}%")
            decision[f"{label} | {name}"] = (ans, right, len(s_))
        offa = sum(fn(q, v) is not None for q, v in zip(OFF_TOPIC, offv))
        decision[f"{label} | off-topic"] = offa
        print(f"| {label} | " + " | ".join(cells) + f" | {offa} |")
    out["decision"] = decision
    (HERE / "out").mkdir(exist_ok=True)
    json.dump({"load_s": t_load, "query_ms_median": 1000 * float(np.median(qtimes)), "doc_ms": 1000 * t_docs / len(chunks),
               "rss_load_mb": (rss_load - rss0) / 2**20, "peak_mb": rss_peak / 2**20, "tok_mismatch": tok_bad,
               "results": out}, open(HERE / "out" / "bench.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
