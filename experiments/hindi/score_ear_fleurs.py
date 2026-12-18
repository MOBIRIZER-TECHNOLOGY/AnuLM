"""Hindi ear (indic-lekhan, sherpa-onnx) on FLEURS hi dev: the validation set for Hindi speech work.

Not the 50 phone clips (an eval set). Writes one row per clip (ref, hyp, errors) and prints WER, both plain and
with the Hindi spelling folds the app uses (nukta, chandrabindu), so a change can be measured before and after.

    C:/Users/mobirizer/.venvs/train/Scripts/python.exe -X utf8 experiments/hindi/score_ear_fleurs.py \
        --set data/fleurs_hi/dev.jsonl --out logs/hindi/ear_fleurs_dev.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mobile" / "speech"))
from anulm.eval.eval_speech import wer  # noqa: E402
import bench_indic_lekhan as B  # noqa: E402


def fold(s: str) -> str:
    return s.replace("\u093c", "").replace("\u0901", "\u0902")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/fleurs_hi/dev.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rec = B.make("320ms", 1, False)
    rows = [json.loads(l) for l in open(a.set, encoding="utf-8")][: a.limit or None]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    E = N = Ef = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            wav, sr = sf.read(r["audio"], dtype="float32")
            if wav.ndim > 1: wav = wav.mean(1)
            if sr != B.RATE:
                x = np.arange(0, len(wav), sr / B.RATE); wav = np.interp(x, np.arange(len(wav)), wav).astype(np.float32)
            hyp = B.run(rec, wav)["hyp"]
            e, n = wer(r["text"], hyp); ef, _ = wer(fold(r["text"]), fold(hyp))
            E += e; N += n; Ef += ef
            f.write(json.dumps({"audio": r["audio"], "ref": r["text"], "hyp": hyp, "errors": e, "words": n}, ensure_ascii=False) + "\n")
    print(f"clips {len(rows)}  WER {100*E/N:.1f}%  folded {100*Ef/N:.1f}%")


if __name__ == "__main__":
    main()
