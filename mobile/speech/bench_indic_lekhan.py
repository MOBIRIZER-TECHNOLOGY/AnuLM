"""Measure the indic-lekhan streaming Hindi recogniser (sherpa-onnx, CPU) on the repo's speech clips.

Measuring only: nothing here tunes or selects anything on the eval clips. The model files live
outside git (data/models/indic-lekhan, see docs/REVIEW_indic_lekhan_asr.md).

    C:/Users/mobirizer/.venvs/train/Scripts/python.exe -X utf8 mobile/speech/bench_indic_lekhan.py \
        --chunk 320ms --threads 1 --out mobile/speech/out/indic_lekhan_320ms.jsonl [--extra <dir with wav+txt>]

Audio is fed in 0.1 s pieces, as LiveVoice reads the microphone. Per clip it records the transcript,
compute time, the audio position at which the first non-empty partial appeared, the compute needed to
finish once the speaker stops, and where sherpa-onnx's endpoint rule fired.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import psutil
import sherpa_onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from anulm.eval.eval_speech import normalise, wer  # noqa: E402

MODELS = Path("C:/workspace/AnuLM/data/models/indic-lekhan")
RATE = 16000
LANG_TAG = re.compile(r"<?(hi|ta|te|ur)>")  # sherpa-onnx 2.0.4 prints the <hi> token as "hi>"


def cer(ref: str, hyp: str) -> tuple[int, int]:
    """(edits, reference characters) over grapheme-ish units: code points of the normalised text, no spaces."""
    r, h = list(normalise(ref).replace(" ", "")), list(normalise(hyp).replace(" ", ""))
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[len(h)], len(r)


def clips(extra: Path | None):
    """(id, lang, kind, reference, wav path) for the 50 demo clips, the stress set and any extra clips."""
    for line in open(ROOT / "mobile/speech/out/clips.jsonl", encoding="utf-8"):
        c = json.loads(line)
        yield c["id"], c["lang"], "demo", c["reference"], ROOT / "examples/samples/media" / f"{c['id']}.wav"
    media = ROOT / "mobile/eval/stress/media"
    for line in open(ROOT / "mobile/eval/stress/clips.jsonl", encoding="utf-8"):
        c = json.loads(line)
        if c["id"].startswith("s-") or c["id"].startswith("long-") or c["id"].startswith("c-"):
            yield c["id"], c.get("lang", "en"), c.get("kind", "?"), c.get("reference", ""), media / f"{c['id']}.wav"
    for i in ("silence-3s", "noise-3s"):
        if (media / f"{i}.wav").exists():
            yield i, "-", "silence/noise", "", media / f"{i}.wav"
    if extra:
        for w in sorted(extra.glob("*.wav")):
            t = w.with_suffix(".txt")
            ref = t.read_text(encoding="utf-8").strip() if t.exists() else ""
            yield w.stem, "mix" if w.stem.startswith("mix") else "en", "made", ref, w


def make(chunk: str, threads: int, endpoint: bool):
    d = MODELS / chunk
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner-hi.int8.onnx"),
        num_threads=threads, sample_rate=RATE, feature_dim=80, decoding_method="greedy_search",
        provider="cpu", enable_endpoint_detection=endpoint,
        rule1_min_trailing_silence=2.4, rule2_min_trailing_silence=0.8, rule3_min_utterance_length=20.0)


def text(rec, s) -> str:
    return LANG_TAG.sub("", rec.get_result(s)).strip()


def run(rec, wav: np.ndarray) -> dict:
    s = rec.create_stream()
    step = RATE // 10
    compute = 0.0
    first = None                                  # audio seconds when the first word appeared
    for k in range(0, len(wav), step):
        t0 = time.perf_counter()
        s.accept_waveform(RATE, wav[k:k + step])
        while rec.is_ready(s):
            rec.decode_stream(s)
        compute += time.perf_counter() - t0
        if first is None and text(rec, s):
            first = (k + len(wav[k:k + step])) / RATE
    partial_at_end = text(rec, s)
    # The speaker stopped: tail padding pushes the last chunk through, then finish.
    t0 = time.perf_counter()
    s.accept_waveform(RATE, np.zeros(int(0.66 * RATE), dtype=np.float32))
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    finish = time.perf_counter() - t0
    return {"hyp": text(rec, s), "partial_at_end": partial_at_end, "compute_s": compute + finish,
            "finish_ms": 1000 * finish, "first_partial_s": first}


def endpoint_at(rec, wav: np.ndarray) -> float | None:
    """Audio seconds after the clip ends at which the endpoint rule fires (clip + 3 s of silence)."""
    s = rec.create_stream()
    x = np.concatenate([wav, np.zeros(3 * RATE, dtype=np.float32)])
    step = RATE // 10
    for k in range(0, len(x), step):
        s.accept_waveform(RATE, x[k:k + step])
        while rec.is_ready(s):
            rec.decode_stream(s)
        if rec.is_endpoint(s):
            return round((k + step) / RATE - len(wav) / RATE, 2)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", default="320ms", choices=["320ms", "640ms"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    rec = make(a.chunk, a.threads, endpoint=False)
    load_s = time.perf_counter() - t0
    rss_loaded = proc.memory_info().rss
    rec_ep = make(a.chunk, a.threads, endpoint=True)
    rows = []
    for n, (cid, lang, kind, ref, path) in enumerate(clips(a.extra)):
        if a.limit and n >= a.limit:
            break
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        assert sr == RATE, (path, sr)
        r = run(rec, wav)
        r.update(id=cid, lang=lang, kind=kind, reference=ref, seconds=round(len(wav) / RATE, 2),
                 rtf=r["compute_s"] / (len(wav) / RATE))
        if ref:
            r["wer"] = wer(ref, r["hyp"]); r["cer"] = cer(ref, r["hyp"])
        if kind in ("demo",) and lang == "hi":
            r["endpoint_after_s"] = endpoint_at(rec_ep, wav)
        rows.append(r)
        print(f"{cid:26} {r['rtf']:.3f} {r['hyp'][:70]}", flush=True)
    mem = proc.memory_info()
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {"chunk": a.chunk, "threads": a.threads, "load_s": round(load_s, 2),
               "rss_before_mb": rss0 >> 20, "rss_loaded_mb": rss_loaded >> 20,
               "rss_end_mb": mem.rss >> 20, "peak_mb": getattr(mem, "peak_wset", 0) >> 20}
    print(json.dumps(summary))
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
