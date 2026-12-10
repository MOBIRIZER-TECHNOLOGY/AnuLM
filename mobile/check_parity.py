"""Prove MobileAnuLM (fp32, eager) computes what anulm.model.AnuLM computes.

    python mobile/check_parity.py [--ckpt release/AnuLM-Omni-400M] [--rows 20]

For held-out chat rows, the reference model scores the whole sequence in one
pass; the mobile model sees the prompt as one chunk and then the answer ONE
TOKEN AT A TIME through its static cache, which is how the phone runs it.
Reports the largest logit gap, greedy-argmax agreement and the answer loss
of both. Exit code 1 if they disagree beyond fp32 noise.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anulm.model import AnuLM, load_checkpoint          # noqa: E402
from anulm_mobile import MobileAnuLM                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "release" / "AnuLM-Omni-400M"))
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--fast", action="store_true", help="check the llama::custom_sdpa attention path")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(8)

    ck = load_checkpoint(args.ckpt)
    cfg = ck["cfg"]
    vocab = ck.get("speech_text_vocab") or cfg.vocab_size
    ref = AnuLM(cfg)
    ref.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    ref.eval()
    for layer in ref.layers:                     # the plain fp32 path, as on CPU
        if layer.is_moe:
            layer.mlp.impl = "sparse"
    mob = MobileAnuLM.from_anulm_state(cfg, ck["model"], vocab, args.max_len, fast=args.fast)

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(Path(args.ckpt) / "tokenizer.json"))
    eos = tk.token_to_id("<|endoftext|>")
    tmpl = ck["qa_templates"]["en"]
    rows = [json.loads(l) for l in open(ROOT / "data" / "chat_heldout.jsonl", encoding="utf-8")][: args.rows]

    worst, agree, total = 0.0, 0, 0
    nll_ref = nll_mob = 0.0
    for r in rows:
        p = tk.encode(tmpl.format(q=r["question"])).ids
        a = tk.encode(" " + r["answer"]).ids + [eos]
        ids = (p + a)[: args.max_len]
        if len(ids) <= len(p):
            continue
        x = torch.tensor([ids])
        with torch.no_grad():
            h = ref.norm(_hidden(ref, x))
            lr = ref.lm_head(h)[0, :, :vocab]                     # (T, vocab)
            mob.reset()
            lm = [mob(x[:, : len(p)], torch.tensor([0]))[0]]
            for t in range(len(p), len(ids) - 1):
                lm.append(mob(x[:, t: t + 1], torch.tensor([t]))[0])
            lm = torch.stack(lm)                                  # logits for positions len(p)-1 .. T-2
        lr_a = lr[len(p) - 1: len(ids) - 1]
        tgt = x[0, len(p):]
        worst = max(worst, (lr_a - lm).abs().max().item())
        agree += (lr_a.argmax(-1) == lm.argmax(-1)).sum().item()
        total += tgt.numel()
        nll_ref += F.cross_entropy(lr_a, tgt, reduction="sum").item()
        nll_mob += F.cross_entropy(lm, tgt, reduction="sum").item()
    print(f"tokens {total}  max |logit gap| {worst:.2e}  argmax agree {agree / total:.4%}")
    print(f"answer loss  reference {nll_ref / total:.4f}  mobile {nll_mob / total:.4f}")
    ok = worst < 1e-2 and agree / total > 0.999
    print("PARITY OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


def _hidden(model, idx):
    """anulm.model.AnuLM.forward returns only the last position without targets;
    this runs the same layers and keeps every position."""
    x = F.embedding(idx, model._table("in"))
    cos, sin = model.rotary(idx.shape[1], x.device, x.dtype)
    for layer in model.layers:
        x, _ = layer(x, cos, sin, None, 0)
    return x


if __name__ == "__main__":
    main()
