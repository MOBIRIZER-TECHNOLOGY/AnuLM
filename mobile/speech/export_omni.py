"""One phone program for text and speech, three methods (ExecuTorch's multimodal layout):

  token_embedding  tokens (1, S) int64              -> embeds (1, S, 1024)   int8 table
  text_decoder     embeds (1, S, 1024), pos (1,)    -> logits (1, 32768)     owns the KV cache
  audio_encoder    log-mel (1, 80, 8k), k <= 375    -> prefix (1, k + 2, 1024)
                   = <|speech|> + projector(Whisper-small encoder) + <|text|>

Text is token_embedding then text_decoder, so the decoder weights are stored once. The audio
encoder and projector are int8 (weights per channel, activations per token); the decoder is the
same "mixed" quantization the text app ships (4-bit experts, 8-bit the rest).

    python mobile/speech/export_omni.py --eval          # WER of the quantized eager modules
    python mobile/speech/export_omni.py --out mobile/out/anulm_omni_speech.pte
    python mobile/speech/export_omni.py --check mobile/out/anulm_omni_speech.pte
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import pc_asr  # noqa: E402
from pc_asr import ROOT, SRC, TEXT_VOCAB  # noqa: E402
from whisper_encoder import load_whisper_encoder  # noqa: E402
from anulm.eval.eval_speech import wer  # noqa: E402

MAX_K = 375                       # 8 * 375 = 3000 mel frames = 30 s


class AudioFront(nn.Module):
    def __init__(self, enc, proj, speech_bos, text_bos):
        super().__init__()
        self.enc, self.proj = enc, proj
        self.register_buffer("bos", speech_bos.view(1, 1, -1).clone())
        self.register_buffer("eot", text_bos.view(1, 1, -1).clone())

    def forward(self, mel):
        """mel (1, 80, k, 8): the (1, 80, 8k) log-mel in the same memory. ExecuTorch 1.5 stores the
        bound of a derived length like 8*k wrongly (256 instead of 3000), so the length is a plain k."""
        a = self.proj(self.enc(mel.reshape(1, mel.shape[1], -1)))
        return torch.cat([self.bos, a, self.eot], dim=1)


class ImageFront(nn.Module):
    """(1, 3, 224, 224), normalised to [-1, 1] -> <|image|> + 49 projected patch vectors + <|/image|>."""

    def __init__(self, vit, proj, image_bos, image_eos):
        super().__init__()
        self.vit, self.proj = vit, proj
        self.register_buffer("bos", image_bos.view(1, 1, -1).clone())
        self.register_buffer("eoi", image_eos.view(1, 1, -1).clone())

    def forward(self, img):
        return torch.cat([self.bos, self.proj(self.vit(img)), self.eoi], dim=1)


class TokenEmbedding(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def forward(self, tokens):
        return self.emb(tokens)[None] if tokens.dim() == 1 else self.emb(tokens)


def trim8(feats: np.ndarray) -> np.ndarray:
    """The phone's audio_encoder takes a multiple of 8 mel frames (4 stacked states x conv
    stride 2): drop the last 0-7 frames (at most 70 ms)."""
    return feats[:, : feats.shape[1] // 8 * 8]


def build(quant_audio: bool = True, fast: bool = True):
    import export_pte
    from anulm.model import load_checkpoint
    from anulm.multimodal.speech_vocab import vocab_of
    from anulm_mobile import MobileAnuLM
    ck = load_checkpoint(str(SRC), "cpu")
    cfg = ck["cfg"]
    sd = {k: v.float() for k, v in ck["model"].items()}
    dec = MobileAnuLM.from_anulm_state(cfg, sd, TEXT_VOCAB, max_len=1024, fast=fast, embeds_in=True).eval()
    export_pte.quantize(dec, "mixed", 32, "int8")
    tok = TokenEmbedding(dec.embed_tokens).eval()
    dec.embed_tokens = None
    proj = pc_asr.AudioProjector().eval()
    proj.load_state_dict({k: v.float() for k, v in ck["proj"].items()})
    v = vocab_of(ck)
    enc = load_whisper_encoder()
    enc.conv_as_matmul = True             # XNNPACK's conv lowering caps the dynamic length at 32
    front = AudioFront(enc, proj, sd["embed_tokens.weight"][v.speech_bos],
                       sd["embed_tokens.weight"][v.text_bos]).eval()
    sys.path.insert(0, str(HERE.parent / "vision"))
    from siglip import ImageProjector, load_siglip
    iproj = ImageProjector().eval()
    iproj.load_state_dict({k: v.float() for k, v in ck["vision_proj"].items()})
    eye = ImageFront(load_siglip(), iproj, sd["embed_tokens.weight"][v.image_bos],
                     sd["embed_tokens.weight"][v.image_eos]).eval()
    if quant_audio:
        from torchao.quantization import quantize_, Int8DynamicActivationIntxWeightConfig
        from torchao.quantization.granularity import PerAxis
        for m in (front, eye):
            quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8, weight_granularity=PerAxis(0)),
                      filter_fn=lambda m, f: isinstance(m, nn.Linear))
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(pc_asr.TOKENIZER))
    return dec, tok, front, eye, tk, ck


def greedy(dec_step, embed, prefix, eos, max_new=64, n=3, chunk=128, rep=1.0):
    """pc_asr.greedy_mobile over callables: dec_step(embeds (1,S,D), pos (1,)) -> logits (1,V)."""
    p, logits = 0, None
    while p < prefix.shape[1]:
        e = min(p + chunk, prefix.shape[1])
        logits = dec_step(prefix[:, p:e].contiguous(), torch.tensor([p]))
        p = e
    out = []
    for _ in range(max_new):
        s = logits[0].clone()
        if rep != 1.0 and out:
            ids = torch.tensor(sorted(set(out)))
            seen = s[ids]
            s[ids] = torch.where(seen > 0, seen / rep, seen * rep)
        if n and len(out) >= n - 1:
            tail = tuple(out[len(out) - (n - 1):])
            for j in range(len(out) - n + 1):
                if tuple(out[j:j + n - 1]) == tail:
                    s[out[j + n - 1]] = float("-inf")
        nxt = int(s.argmax())
        if nxt == eos or p >= 1024:
            break
        out.append(nxt)
        logits = dec_step(embed(torch.tensor([[nxt]])), torch.tensor([p]))
        p += 1
    return out


def clips():
    return [json.loads(l) for l in open(HERE / "out" / "clips.jsonl", encoding="utf-8")]


def run_set(name, front_fn, dec_step, embed, reset, tk, limit=0):
    eos = tk.token_to_id("<|endoftext|>")
    tot, rows, secs = {}, [], []
    for c in clips()[: limit or None]:
        z = np.load(HERE / "out" / f"ref_{c['id']}.npz")
        mel = torch.from_numpy(trim8(z["feats"]))[None]
        reset()
        t0 = time.time()
        prefix = front_fn(mel.reshape(1, 80, -1, 8))
        t1 = time.time()
        hyp = tk.decode(greedy(dec_step, embed, prefix, eos)).strip().split("\n")[0]
        secs.append((t1 - t0, time.time() - t1))
        e, n = wer(c["reference"], hyp)
        t = tot.setdefault(c["lang"], [0, 0])
        t[0] += e
        t[1] += n
        rows.append({"id": c["id"], "lang": c["lang"], "reference": c["reference"], "hyp": hyp})
        print(f"{c['id']}: {hyp[:70]}", flush=True)
    (HERE / "out" / f"asr_{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"\n[{name}] encoder {np.mean([a for a, _ in secs]):.2f}s, decode {np.mean([b for _, b in secs]):.2f}s per clip")
    for lang, (e, n) in sorted(tot.items()):
        print(f"  WER {lang}: {100 * e / n:.1f}%  ({e}/{n})")
    return rows


def look_set(name, eye_fn, dec_step, embed, reset, tk):
    """The 22 demo images: 10 captions (greedy, repetition penalty 1.2, 40 tokens) and 12
    questions (" Question: ... Answer:", 16 tokens), as vision_encoder.caption does."""
    sys.path.insert(0, str(HERE.parent / "vision"))
    from siglip import look_items
    eos = tk.token_to_id("<|endoftext|>")
    pc = {json.loads(l)["id"]: json.loads(l)["pc"] for l in open(HERE.parent / "vision/out/pc_look.jsonl", encoding="utf-8")}
    same, rows = 0, []
    for it, saved in look_items(ROOT):
        q = (it["inputs"].get("question") or "").strip()
        reset()
        pix = torch.from_numpy(np.load(HERE.parent / "vision/out" / f"pix_{it['id']}.npy"))
        prefix = eye_fn(pix)
        if q:
            prefix = torch.cat([prefix, embed(torch.tensor([tk.encode(f" Question: {q} Answer:").ids]))], 1)
        out = greedy(dec_step, embed, prefix, eos, max_new=16 if q else 40, n=0, rep=1.2)
        text = tk.decode(out).strip().split("\n")[0]
        same += text == pc[it["id"]]
        rows.append({"id": it["id"], "question": q, "answers": it.get("answers"), "hyp": text})
        print(f"{it['id']}: {text[:80]}", flush=True)
    (HERE.parent / "vision/out" / f"look_{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"[{name}] images: {same}/{len(rows)} identical to the fp32 PC run")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--check", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(8)

    if args.check:
        return check(Path(args.check), args.limit)
    dec, tok, front, eye, tk, ck = build(fast=not args.eval)
    if args.eval:
        look_set("eager_int8", eye, lambda e, p: dec(e, p), tok, dec.reset, tk)
        run_set("eager_int8", front, lambda e, p: dec(e, p), tok, dec.reset, tk, args.limit)
    if not args.out:
        return

    import fbs_py
    fbs_py.install()                  # flatc.exe is blocked by Smart App Control on this PC
    from torch.export import Dim, export
    from executorch.exir import (EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower)
    from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    dec.reset()
    t0 = time.time()
    progs = {
        "text_decoder": export(dec, (torch.zeros(1, 2, 1024), torch.tensor([0])),
                               dynamic_shapes=({1: Dim("seq", min=1, max=128)}, None), strict=False),
        "token_embedding": export(tok, (torch.zeros(1, 2, dtype=torch.long),),
                                  dynamic_shapes=({1: Dim("tseq", min=1, max=1024)},), strict=False),
        "image_encoder": export(eye, (torch.zeros(1, 3, 224, 224),), strict=False),
        "audio_encoder": export(front, (torch.zeros(1, 80, 20, 8),),
                                dynamic_shapes=({2: Dim("k", min=1, max=MAX_K)},), strict=False),
    }
    print(f"exported in {time.time() - t0:.0f}s")
    edge = to_edge_transform_and_lower(progs, partitioner={k: [XnnpackPartitioner()] for k in progs},
                                       compile_config=EdgeCompileConfig(_check_ir_validity=False))
    prog = edge.to_executorch(ExecutorchBackendConfig(
        passes=[InitializedMutableBufferPass(["k_cache", "v_cache"])]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(prog.buffer)
    eos = tk.token_to_id("<|endoftext|>")
    meta = {"vocab": TEXT_VOCAB, "max_len": 1024, "max_chunk": 128, "eos_id": eos, "quant": "mixed",
            "fast": True, "group": 32, "embed": "int8", "audio": {"max_mel_frames": 8 * MAX_K, "mel_multiple": 8,
                                                                  "encoder": "whisper-small int8", "stack": 4},
            "image": {"side": 224, "resize_short": 248, "mean": 0.5, "std": 0.5, "encoder": "siglip-b16-224 int8",
                      "caption_rep_penalty": 1.2, "caption_max": 40, "answer_max": 16,
                      "question": " Question: {q} Answer:"},
            "methods": ["token_embedding", "text_decoder", "audio_encoder", "image_encoder"],
            "templates": {k: ck["qa_templates"][k] for k in ("en", "hi")}, "source": SRC.name,
            # trained on mobile/agent/toolcall/: the app then lets the model write tool calls (ToolCall.kt)
            "toolcall": "toolcall" in json.dumps(ck.get("tasks", ""), default=str),
            # and on the multi-step traces (AGENT_DISTILL_PLAN.md): the app may run its loop (MultiStep.kt)
            "multistep": "multistep" in json.dumps(ck.get("tasks", ""), default=str)}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


def check(pte: Path, limit: int):
    """Run the .pte through the ExecuTorch runtime on the PC: every clip, plus the text golden
    prompts of the shipped text model (must give the same greedy tokens)."""
    import et_llama_ops
    et_llama_ops.register()           # llama::custom_sdpa / update_cache kernels for the runtime
    from executorch.runtime import Runtime
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(pc_asr.TOKENIZER))
    prog = Runtime.get().load_program(str(pte))
    emb_m = prog.load_method("token_embedding")
    aud_m = prog.load_method("audio_encoder")
    state = {}

    def reset():
        state["dec"] = prog.load_method("text_decoder")    # fresh method = zeroed cache

    reset()
    embed = lambda t: emb_m.execute([t])[0]                 # noqa: E731
    step = lambda e, p: state["dec"].execute([e, p])[0]     # noqa: E731
    gold = json.loads((ROOT / "mobile/out/anulm_fast_mixed_golden.json").read_text(encoding="utf-8"))
    same = 0
    for g in gold:
        reset()
        out, p = [], 0
        logits = step(embed(torch.tensor([g["prompt_ids"]])), torch.tensor([0]))
        p = len(g["prompt_ids"])
        for _ in range(len(g["greedy_ids"])):
            t = int(logits[0].argmax())
            out.append(t)
            logits = step(embed(torch.tensor([[t]])), torch.tensor([p]))
            p += 1
        ok = out == g["greedy_ids"]
        same += ok
        print(f"text golden {'same' if ok else 'DIFFERS'}: {tk.decode(out)[:70]!r}")
    print(f"text golden: {same}/{len(gold)} identical to the shipped text model\n")
    run_set("pte", lambda m: aud_m.execute([m])[0], step, embed, reset, tk, limit)


if __name__ == "__main__":
    main()
