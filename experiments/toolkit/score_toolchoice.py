"""Score a checkpoint's single tool call on a tool-call validation set (the model alone, inside the
tool grammar, as eval_multistep's single-step decode). Validation sets only: this is for choosing a
checkpoint, never for an eval/test set.

Right = the same tool and, for set_timer, the same duration span. Prints accuracy by kind, tool and
language, and writes every row with its prediction.

  python -X utf8 experiments/toolkit/score_toolchoice.py --ckpt ckpt_agent_multistep_v14.pt \
      [--set data/omni/toolchoice_v16_validation.jsonl] [--device cpu] [--out logs/toolchoice/v14.jsonl]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
import gpu_guard  # noqa: E402

BLOCKED = re.compile(r"_test|reworded|multiquery_eval|reasoning_set|eval_private|mobile[\\/]eval|golden")


def split(call: str) -> tuple[str, dict]:
    tool, _, rest = call.strip().partition(" ")
    try:
        return tool, json.loads(rest) if rest else {}
    except json.JSONDecodeError:
        return tool, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", default="data/omni/toolchoice_v16_validation.jsonl")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    if BLOCKED.search(a.set):
        sys.exit(f"{a.set} is an eval/test set: this scorer is for validation only")
    gpu_guard.check(a.device)
    import torch
    torch.set_num_threads(4)              # leave cores for a training run's data loader
    from anulm.data.make_qa import PROMPT, PROMPTS
    from anulm.data.standard import from_standard
    from anulm.inference.toolcall_decode import constrained_call
    from anulm.multimodal.omni_eval import load
    m, tok, tv = load(str(ROOT / a.ckpt), a.device)
    rows = [from_standard(json.loads(l)) for l in open(ROOT / a.set, encoding="utf-8")]      # our own files or the clean data folder
    if a.limit:
        rows = rows[: a.limit]
    by = defaultdict(Counter)
    conf = Counter()
    out = []
    t0 = time.time()
    for r in rows:
        p = tok.encode(PROMPTS.get(r["lang"], PROMPT).format(q=r["question"]))
        hyp = constrained_call(m, tok, p, r["message"], tv, device=a.device)
        ht, ha = split(hyp)
        gt, ga = split(r["answer"])
        ok = ht == gt and (gt != "set_timer" or ha.get("duration") == ga.get("duration"))
        for k in ("all", f"kind:{r.get('kind', '?')}", f"tool:{gt}", f"lang:{r['lang']}"):
            by[k].update(n=1, ok=int(ok))
        if ht != gt:
            conf[(gt, ht)] += 1
        out.append({**r, "hyp": hyp, "ok": ok})
    for k in sorted(by, key=lambda x: (x != "all", x)):
        c = by[k]
        print(f"{k:22s} {100 * c['ok'] / c['n']:5.1f}%  ({c['ok']}/{c['n']})")
    print("wrong tool (gold -> chosen):", ", ".join(f"{g}->{h} {n}" for (g, h), n in conf.most_common(12)))
    print(f"{len(rows)} rows in {time.time() - t0:.0f}s on {a.device}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
