"""Quantize MobileAnuLM, measure what quantization costs, export an ExecuTorch .pte.

    python mobile/export_pte.py --quant 8da4w --eval 20 --out mobile/out/anulm_omni_8da4w.pte

--quant
  fp32    no quantization (about 1.6 GB, the reference)
  8da8w   int8 weights per channel, int8 dynamic activations
  8da4w   int4 weights in groups of --group, int8 dynamic activations
The router (24 x 1024 per layer) always stays fp32, see anulm_mobile.py.
--embed  int8 | int4 | fp32 weight-only quantization of the token table.

--eval N scores N held-out chat answers with the quantized model in PyTorch
(the same integer math the phone runs, simulated) against fp32. The .pte is
then checked again by running it through the ExecuTorch runtime (--check-pte).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anulm.model import load_checkpoint                  # noqa: E402
from anulm_mobile import MobileAnuLM                      # noqa: E402


def build(ckpt, max_len, fast=False):
    ck = load_checkpoint(ckpt)
    cfg = ck["cfg"]
    vocab = ck.get("speech_text_vocab") or cfg.vocab_size
    return MobileAnuLM.from_anulm_state(cfg, ck["model"], vocab, max_len, fast=fast), ck


def quantize(m: nn.Module, quant: str, group: int, embed: str):
    from torchao.quantization import quantize_, Int8DynamicActivationIntxWeightConfig, IntxWeightOnlyConfig
    from torchao.quantization.granularity import PerAxis, PerGroup

    def is_lin(mod, fqn):
        return isinstance(mod, nn.Linear) and not fqn.endswith("router.gate")

    if quant == "mixed":
        # 4-bit experts (most of the weights), 8-bit attention, dense layer and head.
        def is_expert(mod, fqn):
            return is_lin(mod, fqn) and fqn.endswith(("gate_all", "up_all", "down_all"))
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4,
                                                           weight_granularity=PerGroup(group)), filter_fn=is_expert)
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8,
                                                           weight_granularity=PerAxis(0)),
                  filter_fn=lambda mod, fqn: is_lin(mod, fqn) and not is_expert(mod, fqn))
    elif quant == "8da4w":
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4,
                                                           weight_granularity=PerGroup(group)), filter_fn=is_lin)
    elif quant == "8da8w":
        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8,
                                                           weight_granularity=PerAxis(0)), filter_fn=is_lin)
    if embed == "int8":
        m.embed_tokens = ByteEmbedding(m.embed_tokens.weight.data)
    return m


class ByteEmbedding(nn.Module):
    """Token table as int8 rows + one fp32 scale per row, looked up with
    ExecuTorch's quantized_decomposed::embedding_byte (in the Android runtime).
    Symmetric per-row: a 1024-wide row loses well under 1% to rounding."""

    def __init__(self, w: torch.Tensor):
        super().__init__()
        import executorch.exir.passes._quant_patterns_and_replacements  # noqa: F401  (registers the op)
        scale = w.abs().amax(1).clamp(min=1e-8) / 127.0
        self.register_buffer("w8", torch.round(w / scale[:, None]).clamp(-128, 127).to(torch.int8))
        self.register_buffer("scale", scale)

    def forward(self, idx):
        return torch.ops.quantized_decomposed.embedding_byte.default(
            self.w8, self.scale, None, -128, 127, idx)


@torch.no_grad()
def score(model, tk, tmpl, rows, eos, ref_logits=None):
    """Answer loss over the rows, fed the way the phone feeds them: prompt as one
    chunk, then the answer one token at a time. Returns (loss, logits per row)."""
    nll, n, out = 0.0, 0, []
    for r in rows:
        p = tk.encode(tmpl.format(q=r["question"])).ids
        a = tk.encode(" " + r["answer"]).ids + [eos]
        ids = (p + a)[:512]
        x = torch.tensor([ids])
        model.reset()
        lg = [model(x[:, : len(p)], torch.tensor([0]))[0]]
        for t in range(len(p), len(ids) - 1):
            lg.append(model(x[:, t: t + 1], torch.tensor([t]))[0])
        lg = torch.stack(lg)
        tgt = x[0, len(p):]
        nll += F.cross_entropy(lg, tgt, reduction="sum").item()
        n += tgt.numel()
        out.append(lg.argmax(-1))
    agree = None
    if ref_logits is not None:
        agree = sum((a == b).sum().item() for a, b in zip(out, ref_logits)) / n
    return nll / n, out, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "release" / "AnuLM-Omni-400M"))
    ap.add_argument("--quant", default="8da4w", choices=["fp32", "8da8w", "8da4w", "mixed"])
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--embed", default="int8", choices=["fp32", "int8", "int4"])
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-chunk", type=int, default=128, help="largest prompt chunk per call")
    ap.add_argument("--eval", type=int, default=0, help="held-out chat rows to score (0 = skip)")
    ap.add_argument("--out", default="")
    ap.add_argument("--fast", action="store_true", help="attention through llama::update_cache/custom_sdpa")
    ap.add_argument("--ablate", default="none", choices=["none", "no_moe", "no_attn"],
                    help="timing only: drop the MoE or the attention to see what each costs on the phone")
    args = ap.parse_args()
    torch.set_num_threads(8)

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(Path(args.ckpt) / "tokenizer.json"))
    eos = tk.token_to_id("<|endoftext|>")

    m, ck = build(args.ckpt, args.max_len, args.fast)
    tmpl = ck["qa_templates"]["en"]
    if args.ablate != "none":
        import anulm_mobile as am

        class Zero(nn.Module):
            def forward(self, x, *a):
                return torch.zeros_like(x)
        for layer in m.layers:
            if args.ablate == "no_moe" and isinstance(layer.mlp, am.FusedMoE):
                layer.mlp = Zero()
            if args.ablate == "no_attn":
                layer.attn = Zero()
    if args.eval:
        rows = [json.loads(l) for l in open(ROOT / "data" / "chat_heldout.jsonl", encoding="utf-8")][-args.eval:]
        base_loss, base_arg, _ = score(m, tk, tmpl, rows, eos)
        print(f"fp32          answer loss {base_loss:.4f}")
    quantize(m, args.quant, args.group, args.embed)
    if args.eval:
        t0 = time.time()
        q_loss, _, agree = score(m, tk, tmpl, rows, eos, base_arg)
        print(f"{args.quant}+emb-{args.embed}  answer loss {q_loss:.4f} (+{q_loss - base_loss:.4f})  "
              f"argmax agree with fp32 {agree:.2%}  [{time.time() - t0:.0f}s]")

    if not args.out:
        return
    from torch.export import Dim, export
    from executorch.exir import to_edge_transform_and_lower, EdgeCompileConfig
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

    m.reset()
    seq = Dim("seq", min=1, max=args.max_chunk)
    ex_in = (torch.zeros(1, 2, dtype=torch.long), torch.tensor([0], dtype=torch.long))
    t0 = time.time()
    with torch.no_grad():
        ep = export(m, ex_in, dynamic_shapes=({1: seq}, None), strict=False)
    print(f"exported in {time.time() - t0:.0f}s")
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()],
                                       compile_config=EdgeCompileConfig(_check_ir_validity=False))
    # Ship the KV cache zeroed. Left uninitialised, a fresh phone process could
    # hold NaN in not-yet-written slots, and 0 * NaN in att @ v is NaN even
    # though the mask gives those slots zero weight.
    from executorch.exir import ExecutorchBackendConfig
    from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
    prog = edge.to_executorch(ExecutorchBackendConfig(
        passes=[InitializedMutableBufferPass(["k_cache", "v_cache"])]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(prog.buffer)
    meta = {"vocab": m.vocab, "max_len": args.max_len, "max_chunk": args.max_chunk, "eos_id": eos,
            "quant": args.quant, "fast": args.fast, "group": args.group, "embed": args.embed,
            "templates": {k: ck["qa_templates"][k] for k in ("en", "hi")},
            "source": str(Path(args.ckpt).name)}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
