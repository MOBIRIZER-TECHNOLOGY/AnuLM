"""Reference Whisper features and encoder states for the demo clips, from faster-whisper (the
same ctranslate2 encoder the model was trained with). Run with the Python that has
faster-whisper; it needs no torch, which Smart App Control blocks on this PC.

    python mobile/speech/ref_states.py   ->  mobile/speech/out/ref_<id>.npz (feats, states)
"""
import json
import sys
from pathlib import Path

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("out")
OUT.mkdir(exist_ok=True)
m = WhisperModel("small", device="cpu", compute_type=sys.argv[1] if len(sys.argv) > 1 else "int8")
items = json.load(open(ROOT / "examples/samples/samples.json", encoding="utf-8"))["items"]
rows = []
for it in items:
    if it["tab"] != "listen":
        continue
    wav = ROOT / "examples/samples" / it["inputs"]["audio"]
    audio = decode_audio(str(wav), sampling_rate=16000)
    feats = m.feature_extractor(np.ascontiguousarray(audio, dtype=np.float32))
    sv = ctranslate2.StorageView.from_array(np.ascontiguousarray(feats[np.newaxis, :, :3000]))
    states = np.asarray(m.model.encode(sv).to_device(ctranslate2.Device.cpu))[0].astype(np.float32)
    np.savez(OUT / f"ref_{it['id']}.npz", audio=audio, feats=feats.astype(np.float32), states=states)
    rows.append({"id": it["id"], "lang": it["language"], "seconds": it["seconds"], "reference": it["reference"],
                 "wav": str(wav), "frames": int(feats.shape[1]), "states": int(states.shape[0])})
    print(it["id"], feats.shape, states.shape, flush=True)
(OUT / "clips.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
