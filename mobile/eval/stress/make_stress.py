"""Make the multimodal stress set: harder versions of the 72 demo items, the kind a real phone gets.

Audio (16 kHz mono WAV):
  - 10 English + 10 Hindi demo clips with background speech at 10 dB and 0 dB SNR (babble made
    from other clips), at -25 dB (far from the phone), and as an 8 kHz phone line;
  - the 14 spoken commands (agent/voice/say-v*.wav) with babble at 10 dB;
  - a 28 s clip (several sentences), a 45 s clip (longer than the 30 s limit), 3 s of silence and
    3 s of noise (the model should write nothing, not invent words).
Images (JPEG/PNG):
  - all 22 demo images darker, rotated, tiny (64 px), heavily compressed, grey, blurred;
  - 4 very large photos (4000x3000) and 2 phone-screenshot shapes (1080x2400), PNG too.

Writes media and the jsonl inputs for the phone's runAsr / runLook into stress/media, and
stress/clips.jsonl with references. Deterministic (seeded).

    python -X utf8 mobile/eval/stress/make_stress.py
"""
import json
import random
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAMPLES = ROOT / "examples/samples/media"
CLIPS = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "mobile/speech/out/clips.jsonl", encoding="utf-8")}
OUT = HERE / "media"
OUT.mkdir(parents=True, exist_ok=True)
rnd = random.Random(7)
np_rng = np.random.default_rng(7)


def read(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def write(name, x):
    x = np.clip(x, -1, 1)
    with wave.open(str(OUT / name), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def babble(n, exclude):
    """Three other speakers talking at once, looped to n samples."""
    others = [i for i in CLIPS if i != exclude]
    b = np.zeros(n, np.float32)
    for i in rnd.sample(others, 3):
        y = read(SAMPLES / f"{i}.wav")
        b += np.resize(y, n)
    return b


def mix(x, noise, snr_db):
    return x + noise * (rms(x) / rms(noise)) / (10 ** (snr_db / 20))


def phone_line(x):
    """8 kHz telephone band: drop to 8 kHz and back (simple averaging, then repeat)."""
    y = x[: len(x) // 2 * 2].reshape(-1, 2).mean(1)
    return np.repeat(y, 2)


asr, clips = [], []


def add(id_, x, ref, lang, kind):
    write(f"{id_}.wav", x)
    asr.append({"id": id_, "wav": f"{id_}.wav"})
    clips.append({"id": id_, "lang": lang, "kind": kind, "reference": ref, "seconds": round(len(x) / 16000, 2)})


for lang in ("en", "hi"):
    for k in range(1, 11):
        i = f"listen-{lang}-{k:02d}"
        x, ref = read(SAMPLES / f"{i}.wav"), CLIPS[i]["reference"]
        add(f"s-{i}-clean", x, ref, lang, "clean")
        add(f"s-{i}-snr10", mix(x, babble(len(x), i), 10), ref, lang, "babble 10 dB")
        add(f"s-{i}-snr0", mix(x, babble(len(x), i), 0), ref, lang, "babble 0 dB")
        add(f"s-{i}-quiet", x * 10 ** (-25 / 20), ref, lang, "quiet -25 dB")
        add(f"s-{i}-phone", phone_line(x), ref, lang, "8 kHz line")

say = [json.loads(l) for l in open(ROOT / "mobile/agent/voice/say.jsonl", encoding="utf-8")]
for r in say:
    x = read(ROOT / "mobile/agent/voice" / r["wav"])
    add(f"c-{r['id']}-snr10", mix(x, babble(len(x), ""), 10), r.get("text") or r.get("q", ""), "en", "command babble 10 dB")

for lang in ("en", "hi"):
    ids = [i for i in CLIPS if CLIPS[i]["lang"] == lang]
    xs, refs, n = [], [], 0
    for i in ids:
        y = read(SAMPLES / f"{i}.wav")
        if n + len(y) > 28 * 16000:
            break
        xs.append(y); refs.append(CLIPS[i]["reference"]); n += len(y)
    add(f"long-{lang}-28s", np.concatenate(xs), " ".join(refs), lang, "long 28 s")
    xs, refs, n = [], [], 0
    for i in ids:
        y = read(SAMPLES / f"{i}.wav")
        xs.append(y); refs.append(CLIPS[i]["reference"]); n += len(y)
        if n > 45 * 16000:
            break
    add(f"long-{lang}-45s", np.concatenate(xs), " ".join(refs), lang, "over 30 s")
add("silence-3s", np.zeros(48000, np.float32), "", "en", "silence")
add("noise-3s", np_rng.normal(0, 0.05, 48000).astype(np.float32), "", "en", "noise")

look = []
imgs = sorted(p for p in SAMPLES.iterdir() if p.suffix == ".jpg")
demo = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "mobile/vision/out/look_demo.jsonl", encoding="utf-8")}
for p in imgs:
    im = Image.open(p).convert("RGB")
    q = demo[p.stem]["q"]
    variants = {
        "orig": im,
        "dark": Image.eval(im, lambda v: int(v * 0.35)),
        "rot90": im.rotate(90, expand=True),
        "tiny": im.resize((64, 64 * im.height // im.width or 1)),
        "grey": ImageOps.grayscale(im).convert("RGB"),
        "blur": im.filter(ImageFilter.GaussianBlur(4)),
    }
    for v, x in variants.items():
        name = f"{p.stem}-{v}.jpg"
        x.save(OUT / name, quality=10 if v == "orig" and False else 90)
        look.append({"id": f"{p.stem}-{v}", "image": name, "q": q, "variant": v})
    x = im.copy(); x.save(OUT / f"{p.stem}-jpeg10.jpg", quality=10)
    look.append({"id": f"{p.stem}-jpeg10", "image": f"{p.stem}-jpeg10.jpg", "q": q, "variant": "jpeg q10"})
for p in imgs[:4]:
    im = Image.open(p).convert("RGB").resize((4000, 3000), Image.BICUBIC)
    im.save(OUT / f"{p.stem}-12mp.jpg", quality=92)
    look.append({"id": f"{p.stem}-12mp", "image": f"{p.stem}-12mp.jpg", "q": "", "variant": "12 MP"})
for p in imgs[4:6]:
    im = Image.open(p).convert("RGB")
    canvas = Image.new("RGB", (1080, 2400), (245, 245, 245))
    canvas.paste(im.resize((1080, 1080 * im.height // im.width)), (0, 600))
    canvas.save(OUT / f"{p.stem}-screen.png")
    look.append({"id": f"{p.stem}-screen", "image": f"{p.stem}-screen.png", "q": "", "variant": "screenshot PNG"})

for name, rows in (("stress_asr.jsonl", asr), ("stress_look.jsonl", look)):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if k != "variant"}, ensure_ascii=False) + "\n" for r in rows)
with open(HERE / "clips.jsonl", "w", encoding="utf-8", newline="\n") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in clips)
with open(HERE / "look.jsonl", "w", encoding="utf-8", newline="\n") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in look)
print(len(asr), "clips,", len(look), "images,", f"{sum(c['seconds'] for c in clips):.0f} s audio")
