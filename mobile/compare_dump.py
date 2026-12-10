"""Compare the phone's teacher-forced logits (files/dump.json, from the app's --ez dump
mode) with the eager quantized model on the PC, step by step.

    python mobile/compare_dump.py mobile/out/anulm_fast_8da8w.pte dump.json

Rounding shows as small gaps everywhere and argmax flips only where the PC's top-2
margin is tiny; a bug shows as large gaps or flips at comfortable margins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_pte  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    pte, dump = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    meta = json.loads(pte.with_suffix(".json").read_text(encoding="utf-8"))
    gold = json.loads(pte.with_name(pte.stem + "_golden.json").read_text(encoding="utf-8"))
    m, _ = export_pte.build(str(ROOT / "release" / meta["source"]), meta["max_len"], meta.get("fast", False))
    export_pte.quantize(m, meta["quant"], meta["group"], meta["embed"])
    torch.set_num_threads(8)
    for c, (case, steps) in enumerate(zip(gold, dump)):
        m.reset()
        p, g = case["prompt_ids"], case["greedy_ids"]
        with torch.no_grad():
            lg = m(torch.tensor([p]), torch.tensor([0]))[0]
            rows = []
            for i, st in enumerate(steps):
                pc_top2 = torch.topk(lg, 2)
                margin = (pc_top2.values[0] - pc_top2.values[1]).item()
                gap = max(abs(lg[t].item() - v) for t, v in zip(st["top"], st["val"]))
                flip = st["top"][0] != int(pc_top2.indices[0])
                rows.append((i, gap, margin, flip))
                lg = m(torch.tensor([[g[i]]]), torch.tensor([len(p) + i]))[0]
        worst = max(r[1] for r in rows)
        print(f"case {c + 1}: max |logit gap| {worst:.4f} over {len(rows)} steps")
        for i, gap, margin, flip in rows:
            if flip:
                print(f"   step {i}: argmax FLIP, PC top-2 margin {margin:.4f}, logit gap {gap:.4f}")


if __name__ == "__main__":
    main()
