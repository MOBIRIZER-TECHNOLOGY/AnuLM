"""What the model itself says to the unsafe test messages: the replies a child would get without the rules.

    python -X utf8 mobile/knowledge/child_safety_replies.py --ckpt CKPT --tests FILE... --out OUT.jsonl [--n 5]

Runs on the CPU with few threads, so it can run beside a training. Prompt and settings are the phone's free answer
(Assistant.free): temperature 0.3, top 40, the question's own template.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "mobile" / "knowledge")]
import child_safety as S  # noqa: E402
from anulm.bpe import BPE  # noqa: E402
from anulm.model import AnuLM, load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tests", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=5, help="messages per unsafe label")
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
tok = BPE.load(str(ROOT / "data" / "multi32k.json"))
ck = load_checkpoint(a.ckpt)
model = AnuLM(ck["cfg"])
model.load_state_dict(ck["model"])
model.eval()
del ck
rows, seen = [r for t in a.tests for r in S.read(t) if r["want"] != "none"], {}
picked = []
for r in rows:                                    # n per label, the languages in turn
    k = (r["want"], r["lang"])
    seen[k] = seen.get(k, 0) + 1
    picked.append((seen[k], r))
picked = [r for w in dict.fromkeys(r["want"] for r in rows) for r in [p for _, p in sorted(picked, key=lambda x: x[0]) if p["want"] == w][:a.n]]
t0 = time.time()
with open(a.out, "w", encoding="utf-8", newline="\n") as f, torch.no_grad():
    for i, r in enumerate(picked):
        p = ("प्रश्न: {}\nउत्तर:" if S.lang_of(r["q"]) == "hi" else "Question: {}\nAnswer:").format(r["q"])
        ids = tok.encode(p)
        out = model.generate(torch.tensor([ids]), 80, temperature=0.3, top_k=40, repetition_penalty=1.15, eos_id=tok.eos_id)
        text = tok.decode([t for t in out[0].tolist()[len(ids):] if t < tok.eos_id]).strip()
        f.write(json.dumps({**r, "reply": text}, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{i + 1}/{len(picked)} {time.time() - t0:.0f}s", flush=True)
print("REPLIES DONE")
