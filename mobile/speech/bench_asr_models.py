"""Compare small offline speech recognisers on the same clips: today's indic-lekhan, Shruti, AksharSTT v4 and IndicConformer Hindi (int8).

Measuring only; FLEURS Hindi *dev* plus our own demo and stress clips, never the FLEURS test split. Word and character errors with the repo's scorer.
Models live outside git in C:/workspace/AnuLM/data/models/asr_compare (sources: docs/SPEECH_IMAGE_OPTIONS.md).

    C:/Users/mobirizer/.venvs/train/Scripts/python.exe -X utf8 mobile/speech/bench_asr_models.py --model shruti --threads 2
    ... --report
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "mobile/speech")]
D = Path("C:/workspace/AnuLM/data/models/asr_compare")
OUT = ROOT / "mobile/speech/out/asr_compare"
NAMES = ("indic_lekhan", "shruti", "akshar", "indicconformer")


def recogniser(name: str, threads: int):
    """A function (16 kHz mono samples, 'hi' or 'en') -> text."""
    if name == "akshar":
        os.environ.update(NEEDLE_TELEMETRY="0", DO_NOT_TRACK="1")
        sys.path.insert(0, os.environ["NEEDLE_SRC"])
        from needle import Whistle
        m = Whistle(str(D / "akshar/akshar-v4.cact"))
        return lambda x, lang: m.transcribe(x, language=lang)["text"]
    import sherpa_onnx as so
    if name == "indic_lekhan":
        import bench_indic_lekhan as b
        rec = b.make("640ms", threads, endpoint=False)
        return lambda x, lang: b.run(rec, x)["hyp"]
    if name == "shruti":
        d = str(D / "shruti/hi/sherpa-onnx") + "/"
        rec = so.OfflineRecognizer.from_moonshine(preprocessor=d + "preprocess.onnx", encoder=d + "encode.onnx", uncached_decoder=d + "uncached_decode.onnx",
                                                  cached_decoder=d + "cached_decode.onnx", tokens=d + "tokens.txt", num_threads=threads)
    else:
        rec = so.OfflineRecognizer.from_nemo_ctc(model=str(D / "indicconformer/model.int8.onnx"), tokens=str(D / "indicconformer/tokens.txt"), num_threads=threads)

    def ask(x, lang):
        s = rec.create_stream()
        s.accept_waveform(16000, x)
        rec.decode_stream(s)
        return s.result.text
    return ask


def clips():
    import bench_indic_lekhan as b
    for n, line in enumerate(open(ROOT / "data/fleurs_hi/dev.jsonl", encoding="utf-8")):
        c = json.loads(line)
        yield f"fleurs-{n:03d}", "hi", "FLEURS Hindi dev", c["text"], Path(c["audio"])
    for cid, lang, kind, ref, path in b.clips(None):
        yield cid, lang, f"our {kind}" if kind == "demo" else "silence/noise" if kind == "silence/noise" else "our stress", ref, path


def bench(name: str, threads: int) -> None:
    import bench_indic_lekhan as b
    import soundfile as sf
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.jsonl"
    done = {json.loads(x)["id"] for x in open(f, encoding="utf-8")} if f.exists() else set()
    ask = recogniser(name, threads)
    with open(f, "a", encoding="utf-8") as out:
        for cid, lang, group, ref, path in clips():
            if cid in done:
                continue
            x, sr = sf.read(str(path), dtype="float32")
            x = x.mean(axis=1) if x.ndim > 1 else x
            assert sr == 16000, path
            t = time.perf_counter()
            hyp = ask(x, "en" if lang == "en" else "hi")
            r = {"id": cid, "lang": lang, "group": group, "reference": ref, "hyp": hyp, "audio_s": round(len(x) / sr, 2), "compute_s": round(time.perf_counter() - t, 3)}
            if ref:
                r.update(wer=b.wer(ref, hyp), cer=b.cer(ref, hyp))
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
    print(name, "done")


def report() -> None:
    table, speed = collections.defaultdict(dict), []
    for n in NAMES:
        if not (OUT / f"{n}.jsonl").exists():
            print(n, "has no results")
            continue
        g = collections.defaultdict(list)
        for x in open(OUT / f"{n}.jsonl", encoding="utf-8"):
            r = json.loads(x)
            g[r["group"], r["lang"]].append(r)
        a = [r for rows in g.values() for r in rows]
        sec = sorted(r["compute_s"] for r in a)
        speed.append(f"{n}: {len(a)} clips, {sum(r['audio_s'] for r in a):.0f} s of audio in {sum(sec):.0f} s = {sum(r['audio_s'] for r in a) / sum(sec):.1f}x real time; middle clip {sec[len(sec) // 2]:.2f} s")
        for k, rows in g.items():
            if k[0] == "silence/noise":
                table[k][n] = f"{sum(bool(r['hyp'].strip()) for r in rows)} of {len(rows)} wrote words"
                continue
            rows = [r for r in rows if r["reference"]]
            if rows:
                w, c = ([sum(r[m][i] for r in rows) for i in (0, 1)] for m in ("wer", "cer"))
                latin = sum(len(re.findall(r"[A-Za-z]+", r["hyp"])) for r in rows)
                table[k][n] = f"{w[0] / w[1]:.1%} / {c[0] / c[1]:.1%}" + (f" ({latin} Latin words)" if k[1] == "hi" else "") + f" n={len(rows)}"
    print("word errors / character errors\n| clips | " + " | ".join(NAMES) + " |\n|" + "---|" * (len(NAMES) + 1))
    for k, v in table.items():
        print(f"| {k[0]}, {k[1]} | " + " | ".join(v.get(n, "-") for n in NAMES) + " |")
    print("\n".join(speed))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", choices=NAMES)
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    if a.model:
        bench(a.model, a.threads)
    if a.report:
        report()
