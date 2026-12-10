"""Score the phone's transcripts (out/phone/asr_demo.out.jsonl) against the references, the PC
runs of the same phone modules, and the full model's saved demo run (examples/samples/results.json)."""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from anulm.eval.eval_speech import wer  # noqa: E402


def load(p):
    return {r["id"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8"))}


phone = load(HERE / "out/phone/asr_demo.out.jsonl")
clips = load(HERE / "out/clips.jsonl")
pc = load(HERE / "out/asr_eager_int8.jsonl")
full = {r["id"]: r["output"] for r in json.load(open(ROOT / "examples/samples/results.json", encoding="utf-8"))["items"]}
for lang in ("en", "hi"):
    ids = [i for i in clips if clips[i]["lang"] == lang]
    rows = {}
    for name, get in (("phone", lambda i: phone[i].get("hyp", "")), ("pc int8", lambda i: pc[i]["hyp"]),
                      ("full model", lambda i: full[i])):
        e = n = 0
        for i in ids:
            a, b = wer(clips[i]["reference"], get(i))
            e += a; n += b
        rows[name] = f"{100 * e / n:.1f}%"
    same_pc = sum(phone[i].get("hyp") == pc[i]["hyp"] for i in ids)
    same_full = sum(phone[i].get("hyp") == full[i] for i in ids)
    p = [phone[i] for i in ids]
    print(f"{lang}: WER {rows} | phone == PC int8: {same_pc}/{len(ids)}, == full model: {same_full}/{len(ids)}")
    print(f"    per clip (median): audio {st.median(r['seconds'] for r in p):.1f} s, mel {st.median(r['mel_ms'] for r in p):.0f} ms, "
          f"encoder {st.median(r['enc_ms'] for r in p):.0f} ms, decode {st.median(r['dec_ms'] for r in p):.0f} ms "
          f"({st.median(r['tokens'] for r in p):.0f} tokens); errors {sum('error' in r for r in p)}")
