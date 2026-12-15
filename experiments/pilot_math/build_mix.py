"""The 400M math pilot's corpus (datasets/README.md, "What to try first"): ~0.3B tokens with the
digit tokenizer (data/multi32k_digits.json), written as data/pilot_math/{train,val}.u16 + meta.json.

    python experiments/pilot_math/build_mix.py

Mix, by tokens:
  - general (~70%): whole documents sampled from data/v2/train.u16, decoded with multi32k and
    re-encoded with the digit tokenizer, so English, Hindi and code keep v2's proportions;
  - FineMath-4+ (~25%): one shard, HuggingFaceTB/finemath@e92b25a6, ODC-BY;
  - GSM8K train (MIT, openai/gsm8k@740312ad), 3 passes, calculator marks removed, any question
    also in GSM8K test dropped;
  - worked steps in English, Hindi and Hinglish from experiments/reasoning/build_train.py
    (seed 21), off the reasoning test set and off reasoning_validation.
Validation: v2's val.u16 re-encoded, plus 2% of FineMath documents (held out by document).

Not committed until the dataset scripts are reviewed.
"""
import json
import random
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "reasoning"))
OUT = ROOT / "data" / "pilot_math"
RAW = OUT / "raw"
TOK_NEW = ROOT / "data" / "multi32k_digits.json"
TOK_OLD = ROOT / "data" / "multi32k.json"
EOS = 32767
GENERAL_TOKENS = 210_000_000
FINEMATH_TOKENS = 75_000_000
VAL_GENERAL = 4_000_000
SEED = 2026

_tok = _old = None


def _init():
    global _tok, _old
    from anulm.bpe import BPE
    _tok, _old = BPE.load(TOK_NEW), BPE.load(TOK_OLD)


def enc(text: str) -> np.ndarray:
    ids = _tok.encode(text)
    ids.append(EOS)
    return np.asarray(ids, dtype=np.uint16)


def reenc(old_ids: np.ndarray) -> np.ndarray:
    return enc(_old.decode(old_ids.tolist()))


def docs_from_u16(path: Path, want_old_tokens: int, rng: random.Random):
    """Whole documents from random places in an old-tokenizer .u16 file, about want_old_tokens."""
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    got, out = 0, []
    while got < want_old_tokens:
        start = rng.randrange(0, len(mm) - 200_000)
        block = np.asarray(mm[start:start + 200_000])
        ends = np.flatnonzero(block == EOS)
        if len(ends) < 2:
            continue
        for a, b in zip(ends[:-1], ends[1:]):
            d = block[a + 1:b]
            if len(d) > 8:
                out.append(d)
                got += len(d)
        # one 200k-token window holds dozens of documents: take them all, then jump
    return out


def gsm8k_text():
    import pyarrow.parquet as pq
    test_q = {r["question"].strip() for r in pq.read_table(RAW / "main/test-00000-of-00001.parquet").to_pylist()}
    rows = [r for r in pq.read_table(RAW / "main/train-00000-of-00001.parquet").to_pylist()
            if r["question"].strip() not in test_q]
    texts = []
    for r in rows:
        steps, _, final = r["answer"].rpartition("####")
        steps = re.sub(r"<<[^>]*>>", "", steps).strip()
        texts.append(f"Question: {r['question'].strip()}\nAnswer: {steps}\nThe answer is {final.strip()}.")
    return texts, len(rows)


def worked_steps():
    from build_train import build
    val = {json.loads(l)["question"] for l in open(ROOT / "data/omni/reasoning_validation.jsonl", encoding="utf-8")}
    rows, dropped = build(per=4000, seed=21)
    rows = [r for r in rows if r["question"] not in val]
    q = {"en": ("Question", "Answer"), "hi": ("प्रश्न", "उत्तर"), "hl": ("Sawaal", "Jawaab")}
    return [f"{q[r['lang']][0]}: {r['question']}\n{q[r['lang']][1]}: {r['answer']}" for r in rows], dropped


def finemath_docs(rng: random.Random):
    import pyarrow.parquet as pq
    t = pq.read_table(RAW / "finemath-4plus/train-00000-of-00064.parquet", columns=["text"])
    texts = t.column("text").to_pylist()
    rng.shuffle(texts)
    n_val = len(texts) // 50
    return texts[n_val:], texts[:n_val]


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    pool = Pool(20, initializer=_init)
    sources, train_parts, val_parts = {}, [], []

    def add(name, arrays, val=False):
        n = int(sum(len(a) for a in arrays))
        (val_parts if val else train_parts).extend(arrays)
        sources.setdefault(name, {})["val_tokens" if val else "train_tokens"] = n
        print(f"  {name:10s} {'val' if val else 'train'} {n/1e6:8.2f}M tokens, {len(arrays)} docs  ({time.time()-t0:.0f}s)", flush=True)

    fm_train, fm_val = finemath_docs(rng)
    fm = pool.map(enc, fm_train, chunksize=64)
    keep, n = [], 0
    for a in fm:
        if n >= FINEMATH_TOKENS:
            break
        keep.append(a); n += len(a)
    add("finemath", keep)
    add("finemath", pool.map(enc, fm_val[:1000], chunksize=16), val=True)

    g, n_rows = gsm8k_text()
    add("gsm8k", pool.map(enc, g * 3, chunksize=64))
    sources["gsm8k"]["rows"] = n_rows

    w, dropped = worked_steps()
    add("worked", pool.map(enc, w, chunksize=256))
    sources["worked"].update(rows=len(w), dropped=dropped)

    gen = docs_from_u16(ROOT / "data/v2/train.u16", GENERAL_TOKENS, rng)
    add("general", pool.map(reenc, gen, chunksize=64))
    gval = docs_from_u16(ROOT / "data/v2/val.u16", VAL_GENERAL, rng)
    add("general", pool.map(reenc, gval, chunksize=64), val=True)

    rng.shuffle(train_parts)
    rng.shuffle(val_parts)
    train = np.concatenate([np.asarray([EOS], np.uint16)] + train_parts)
    val = np.concatenate([np.asarray([EOS], np.uint16)] + val_parts)
    train.tofile(OUT / "train.u16")
    val.tofile(OUT / "val.u16")
    # bytes per token, measured on a sample, so bits/byte stays comparable with v2
    from anulm.bpe import BPE
    tok = BPE.load(TOK_NEW)
    sample = train[: 2_000_000]
    bpt = len(tok.decode(sample.tolist()).encode("utf-8")) / len(sample)
    meta = {"format": "uint16", "vocab_size": 32768, "eos_id": EOS, "tokenizer": "data/multi32k_digits.json",
            "train": "train.u16", "val": "val.u16", "train_tokens": int(len(train)), "val_tokens": int(len(val)),
            "bytes_per_token": round(bpt, 3), "sources": sources, "seed": SEED,
            "built_by": "experiments/pilot_math/build_mix.py",
            "downloads": {"openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866 (MIT)",
                          "HuggingFaceTB/finemath": "e92b25a616738fe95dc186b64dfb19f9c8525594 finemath-4plus shard 0 (ODC-BY)"}}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train)/1e6:.1f}M, val {len(val)/1e6:.1f}M tokens, {bpt:.3f} bytes/token, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
