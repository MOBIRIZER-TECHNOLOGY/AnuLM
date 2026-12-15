"""GSM8K test, free-form: a chat checkpoint answers each of the 1,319 questions in question mode
(greedy, the app's settings); the last number in the reply is compared with the gold "#### N".

    python experiments/pilot_math/eval_gsm8k.py --ckpt ckpt_pilot_chat.pt [--limit 300]

Writes experiments/pilot_math/out/gsm8k_<ckpt>.jsonl (resumable) and prints accuracy.
GSM8K: openai/gsm8k @ 740312ad, MIT; the test split is never trained on (build_mix.py drops
every train question that is also a test question).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TEST = ROOT / "data/pilot_math/raw/main/test-00000-of-00001.parquet"


def last_number(s: str):
    nums = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return nums[-1] if nums else None


def same(a, b) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    import torch
    from anulm.inference.serve import Engine
    rows = pq.read_table(TEST).to_pylist()
    if a.limit:
        rows = rows[: a.limit]
    out = ROOT / "experiments/pilot_math/out" / f"gsm8k_{Path(a.ckpt).stem}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.exists():
        for l in open(out, encoding="utf-8"):
            r = json.loads(l); done[r["i"]] = r
    eng = Engine(str(ROOT / a.ckpt), a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if i in done:
                continue
            gold = r["answer"].rpartition("####")[2].strip()
            t = time.time()
            reply = eng.generate(r["question"], 200, 0.0, 0, 0, mode="question", repetition_penalty=1.1)["completion"].strip()
            rec = {"i": i, "gold": gold, "pred": last_number(reply), "ok": same(last_number(reply), gold),
                   "reply": reply, "seconds": round(time.time() - t, 2)}
            done[i] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(rows)}  acc so far {100*sum(x['ok'] for x in done.values())/len(done):.1f}%", flush=True)
    acc = 100 * sum(x["ok"] for x in done.values()) / len(done)
    print(f"{a.ckpt}: GSM8K test {acc:.1f}% ({sum(x['ok'] for x in done.values())}/{len(done)}) -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
