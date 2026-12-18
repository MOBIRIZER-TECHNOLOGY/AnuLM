"""Hindi speech on the OPPO, on FLEURS hi dev (validation, not the 50 eval clips): both ears.

Every clip goes through the model's own ear and through the app's Hindi ear (indic-lekhan), with the app's own
--es asr runner (DevTools.runAsr), so the numbers are what a child gets. Writes logs/hindi/phone_fleurs_<tag>.jsonl
and prints WER for each ear, plain and with the nukta/chandrabindu fold.

    ANDROID_SERIAL=TSUKZTW8MR6LOV7P python -X utf8 experiments/hindi/phone_fleurs.py --tag v16 [--limit 120]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "mobile" / "eval"))
import check_all as C  # noqa: E402
from anulm.eval.eval_speech import wer  # noqa: E402


def fold(s: str) -> str:
    return s.replace("़", "").replace("ँ", "ं")


def pcm16(src: Path, dst: Path):
    import numpy as np, soundfile as sf
    x, sr = sf.read(src, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    if sr != 16000:
        x = np.interp(np.arange(0, len(x), sr / 16000), np.arange(len(x)), x).astype("float32")
    sf.write(dst, np.clip(x, -1, 1), 16000, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="data/fleurs_hi/dev.jsonl")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ears", default="model,hindi")
    a = ap.parse_args()
    clips = [json.loads(l) for l in open(ROOT / a.set, encoding="utf-8")][: a.limit or None]
    ears = a.ears.split(",")
    rows = []
    tmp = ROOT / "logs/hindi/pcm"; tmp.mkdir(parents=True, exist_ok=True)
    for k, c in enumerate(clips):
        name = f"fl_{k:03d}.wav"
        pcm16(Path(c["audio"]), tmp / name)       # the app reads 16-bit PCM only (FLEURS files are float)
        C.push(tmp / name, name)
        if "model" in ears: rows.append({"id": f"fl{k}", "wav": name})
        if "hindi" in ears: rows.append({"id": f"fl{k}#ear", "wav": name, "ear": "hindi"})
    f = ROOT / "logs/hindi/fleurs_asr.jsonl"; f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    C.push(f)
    C.phone_run(["--es", "asr", f.name], "ASR DONE", 7200)
    got = {r["id"]: r for r in C.pull_jsonl(f.name + ".out.jsonl")}
    out = ROOT / f"logs/hindi/phone_fleurs_{a.tag}.jsonl"
    tot = {}
    with open(out, "w", encoding="utf-8") as w:
        for k, c in enumerate(clips):
            for ear, rid in (("model", f"fl{k}"), ("hindi", f"fl{k}#ear")):
                if rid not in got: continue
                hyp = got[rid].get("hyp", "") or ""
                e, n = wer(c["text"], hyp); ef, _ = wer(fold(c["text"]), fold(hyp))
                t = tot.setdefault(ear, [0, 0, 0]); t[0] += e; t[1] += n; t[2] += ef
                w.write(json.dumps({"ear": ear, "ref": c["text"], "hyp": hyp, "errors": e, "words": n,
                                    "ms": got[rid].get("dec_ms")}, ensure_ascii=False) + "\n")
    for ear, (e, n, ef) in tot.items():
        print(f"{a.tag} {ear:6} clips {len(clips)}  WER {100*e/n:.1f}%  folded {100*ef/n:.1f}%")
    for i in range(len(clips)):
        C.adb("shell", "rm", "-f", f"{C.PHONE_DIR}/fl_{i:03d}.wav")


if __name__ == "__main__":
    main()
