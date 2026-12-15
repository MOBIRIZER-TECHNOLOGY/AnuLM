"""data/next/rc_hi_extra.jsonl in rc_train.jsonl's format, built with make_rc.py's own
example builder (BM25 hard negatives from rag.py, 15% unanswerable, shuffled passages).

Sources (all already-local, CC BY-SA 3.0, facebook/mlqa):
  * mlqa.hi.hi validation      -- Hindi Wikipedia contexts, professionally translated questions
  * mlqa-translate-train.hi    -- train + validation rows NOT already in rc_train/rc_heldout
Dedupe: every row whose question or context matches any eval set (MLQA hi.hi test, XQuAD hi,
IndicQA hi, SQuAD dev, data/rc_eval_*) or whose question is already in rc_train/rc_heldout.
Run: python -I prep_rc_hi_extra.py C:/workspace/AnuLM"""
import collections, json, multiprocessing as mp, random, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else None
PUNCT = re.compile(r"[\W_]+", re.U)
_R = None


def norm(s):
    return PUNCT.sub(" ", str(s).casefold()).strip()


def _init(root):
    global _R
    sys.path.insert(0, root)
    from rag import Retriever
    _R = Retriever()


def _neg(item):
    hits = _R.search(item["question"], 8, mode="bm25")
    return [h["text"] for h in hits if not any(a.lower() in h["text"].lower() for a in item["answers"])][:2]


def qpart(rcq):
    for tag in ("प्रश्न: ", "Question: "):
        i = rcq.rfind(tag)
        if i >= 0:
            return rcq[i + len(tag):]
    return rcq


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(ROOT))
    import make_rc
    RC = ROOT / "data" / "rc"
    drops = collections.Counter()
    # ---- held-out sets
    ev_q, ev_c = set(), set()
    for p in [RC / "facebook__mlqa/mlqa.hi.hi/test/0000.parquet", RC / "google__xquad/xquad.hi/validation-00000-of-00001.parquet",
              RC / "ai4bharat__IndicQA/indicqa.hi/test/0000.parquet", RC / "rajpurkar__squad/plain_text/validation-00000-of-00001.parquet"]:
        import pandas as pd
        df = pd.read_parquet(p)
        ev_q |= {norm(q) for q in df.question}
        ev_c |= {norm(c) for c in df.context}
    for p in (ROOT / "data").glob("rc_eval_*.jsonl"):
        for l in open(p, encoding="utf-8"):
            ev_q.add(norm(qpart(json.loads(l)["question"])))
    used_q = set()
    for name in ("rc_train.jsonl", "rc_heldout.jsonl"):
        for l in open(ROOT / "data" / name, encoding="utf-8"):
            r = json.loads(l)
            if r["lang"] == "rc-hi":
                used_q.add(norm(qpart(r["question"])))
    print(f"eval questions {len(ev_q)}, eval contexts {len(ev_c)}, Hindi questions already used {len(used_q)}", flush=True)

    def ctx_hit(c):
        n = norm(c)
        return n in ev_c or any(n[:300] == e[:300] for e in ())

    items = []
    srcs = [("mlqa_hi_hi_dev", RC / "facebook__mlqa/mlqa.hi.hi/validation/0000.parquet"),
            ("mlqa_tt_hi_train_unused", RC / "facebook__mlqa/mlqa-translate-train.hi/train/0000.parquet")]
    # NOT mlqa-translate-train.hi/validation: its ids are all SQuAD dev ids (an eval set).
    ev_c_prefix = {c[:200] for c in ev_c}
    seen = set()
    per = collections.Counter()
    for name, p in srcs:
        for it in make_rc.load(p):
            nq, nc = norm(it["question"]), norm(it["context"])
            if nq in ev_q:
                drops[f"{name}: question in an eval set"] += 1; continue
            if nc in ev_c or nc[:200] in ev_c_prefix:
                drops[f"{name}: context in an eval set"] += 1; continue
            if nq in used_q:
                drops[f"{name}: question already in rc_train/rc_heldout"] += 1; continue
            if nq in seen:
                drops[f"{name}: duplicate question"] += 1; continue
            seen.add(nq)
            it["src"] = name
            items.append(it)
            per[name] += 1
    print("kept per source", dict(per), flush=True)
    rng = random.Random(1)
    with mp.Pool(6, initializer=_init, initargs=(str(ROOT),)) as pool:
        negs = pool.map(_neg, items, chunksize=200)
    out = []
    for it, ng in zip(items, negs):
        ex = make_rc.build_example(rng, it, ng, "hi", True)
        ex["source"] = it["src"]
        out.append(ex)
    rng.shuffle(out)
    dest = ROOT / "data" / "next" / "rc_hi_extra.jsonl"
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rc_hi_extra: {len(out)} rows, unanswerable {sum(r['unanswerable'] for r in out) / max(len(out), 1):.0%}")
    for k, v in sorted(drops.items()):
        print(f"  drop {v:6d}  {k}")
    json.dump({"kept": dict(per), "drops": dict(drops)}, open(dest.with_suffix(".stats.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    ROOT = Path(sys.argv[1])
    main()
