"""Reference for the app's speech check and long-recording split (SpeechGate.kt is the port).

1. Is there speech at all? Speech goes up and down (syllables, pauses); silence is flat and low, and
   steady noise (fan, hiss) is flat too. Frame loudness every 20 ms, in dB:
     speech = (loudest 5% of frames) > -60 dBFS  and  (loudest 5%) - (quietest 10%) >= 12 dB
2. Long recordings are cut into pieces of at most 15 s at the quietest moment between 8 s and 15 s
   (loudness smoothed over 0.3 s), so each piece ends in a pause, not mid-word. Pieces without
   speech are dropped. On the phone the model lost many words past about 20 s (stress test).

    python -X utf8 mobile/speech/speech_gate.py      # checks the rule on every test clip
"""
import json
import math
import wave
from pathlib import Path

RATE = 16000
FRAME = 320                 # 20 ms
LOUD_DB = -60.0
RANGE_DB = 12.0
MAX_S, MIN_S = 15.0, 8.0
SMOOTH = 15                 # frames = 0.3 s


def frame_db(x):
    out = []
    for i in range(0, len(x) - FRAME + 1, FRAME):
        e = sum(v * v for v in x[i:i + FRAME]) / FRAME
        out.append(10 * math.log10(e + 1e-10))
    return out


def pct(sorted_v, p):
    return sorted_v[min(len(sorted_v) - 1, int(p * len(sorted_v)))]


def has_speech(x) -> bool:
    db = sorted(frame_db(x))
    if len(db) < 10:
        return False
    hi, lo = pct(db, 0.95), pct(db, 0.10)
    return hi > LOUD_DB and hi - lo >= RANGE_DB


def split(x) -> list[tuple[int, int]]:
    """Sample ranges of at most MAX_S seconds, cut at pauses."""
    n = len(x)
    if n <= MAX_S * RATE:
        return [(0, n)]
    db = frame_db(x)
    sm = [sum(db[max(0, i - SMOOTH // 2):i + SMOOTH // 2 + 1]) / len(db[max(0, i - SMOOTH // 2):i + SMOOTH // 2 + 1])
          for i in range(len(db))]
    pieces, start = [], 0
    while n - start > MAX_S * RATE:
        a, b = (start + int(MIN_S * RATE)) // FRAME, (start + int(MAX_S * RATE)) // FRAME
        cut = min(range(a, min(b, len(sm))), key=lambda i: sm[i]) * FRAME + FRAME // 2
        pieces.append((start, cut))
        start = cut
    pieces.append((start, n))
    return pieces


def read(p):
    with wave.open(str(p)) as w:
        raw = w.readframes(w.getnframes())
    return [int.from_bytes(raw[i:i + 2], "little", signed=True) / 32768 for i in range(0, len(raw), 2)]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    stress = root / "mobile/eval/stress"
    clips = [json.loads(l) for l in open(stress / "clips.jsonl", encoding="utf-8")]
    wrong = 0
    for c in clips:
        x = read(stress / "media" / f"{c['id']}.wav")
        want = bool(c["reference"]) or c["kind"].startswith("command")
        got = has_speech(x)
        db = sorted(frame_db(x))
        if got != want:
            wrong += 1
            print("WRONG", c["id"], c["kind"], f"p95 {pct(db, .95):.1f} p10 {pct(db, .1):.1f}")
        if c["seconds"] > MAX_S:
            print(c["id"], c["seconds"], "s ->", [round((b - a) / RATE, 1) for a, b in split(x)])
    for p in sorted((root / "examples/samples/media").glob("*.wav")) + sorted((root / "mobile/agent/voice").glob("*.wav")):
        if not has_speech(read(p)):
            wrong += 1
            print("WRONG (speech missed)", p.name)
    print("wrong:", wrong)
