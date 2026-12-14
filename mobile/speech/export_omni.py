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

One file, switchable adapter (--adapter CKPT, a checkpoint with a "lora" dict, e.g.
ckpt_agent_multistep_v3.pt): the decoder keeps the base weights of ANULM_EXPORT_SRC, quantised
exactly as without it, and every adapted Linear gets a float side branch
y = W x + g * s * B (A x). text_decoder then takes a third input, g (1,) float: 0 = the base
model (chat, reading, speech, photos, intent labels), 1 = the adapter's model (tool calls,
multi-step). The sidecar says "adapter": true.

    ANULM_EXPORT_SRC=ckpt_omni_tools.pt python mobile/speech/export_omni.py \
        --adapter ckpt_agent_multistep_v3.pt --out mobile/out/anulm_omni_onefile.pte
    ANULM_EXPORT_SRC=ckpt_omni_tools.pt python mobile/speech/export_omni.py \
        --adapter ckpt_agent_multistep_v3.pt --parity mobile/out/anulm_omni_onefile.pte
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
import torch.nn.functional as F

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


class GatedLoRA(nn.Module):
    """base(x) + g * (x A^T) (s B)^T: anulm.lora.LoRALinear with a runtime switch. The base keeps
    whatever quantisation it has; A (r, in) and s * B (out, r) stay float32. g = 0 adds an exact
    zero, so the output is the base layer's to the bit; g = 1 is W + s B A to float rounding."""

    def __init__(self, base: nn.Module, a: torch.Tensor, b: torch.Tensor, scale: float):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(a.float().contiguous(), requires_grad=False)
        self.lora_b = nn.Parameter((b.float() * scale).contiguous(), requires_grad=False)
        self.gate = None                  # set by AdapterDecoder for the length of one call

    def forward(self, x):
        h = F.linear(x, self.lora_a) * self.gate         # (.., r): the gate on the narrow side
        return self.base(x) + F.linear(h, self.lora_b)


class AdapterDecoder(nn.Module):
    """text_decoder(embeds, pos, gate (1,) float) -> logits; gate None means 0 (the base model)."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec
        self.loras = [m for m in dec.modules() if isinstance(m, GatedLoRA)]   # a plain list: not registered twice

    def forward(self, embeds, pos, gate=None):
        g = torch.zeros(1) if gate is None else gate
        for m in self.loras:
            m.gate = g
        try:
            return self.dec(embeds, pos)
        finally:
            for m in self.loras:
                m.gate = None

    def reset(self):
        self.dec.reset()


def load_adapter(path, base_sd: dict) -> dict:
    """The "lora" dict of an adapter checkpoint, checked against the base it is meant for: every
    weight the adapter does not touch must equal the base's (router biases included), and base +
    s * B @ A must give the adapter checkpoint's merged weights. s (alpha / r, not stored in the
    checkpoint) is fitted on the first layer and then checked on all of them."""
    from anulm.model import load_checkpoint
    ad = load_checkpoint(str(path), "cpu")
    lora = ad["lora"]
    pre = sorted({k.rsplit(".", 1)[0] for k in lora}, key=lambda p: (int(p.split(".")[1]), p))
    adapted = {p + ".weight" for p in pre}
    other = [k for k in ad["model"] if k not in adapted and not torch.equal(ad["model"][k].float(), base_sd[k])]
    if other:
        raise SystemExit(f"{path}: {len(other)} weights besides the adapted ones differ from the base "
                         f"({other[:3]}...): this adapter was not trained on this base")
    d = (ad["model"][pre[0] + ".weight"].float() - base_sd[pre[0] + ".weight"]).flatten()
    ba = (lora[pre[0] + ".lora_b"].float() @ lora[pre[0] + ".lora_a"].float()).flatten()
    scale = float(round(float(d @ ba / (ba @ ba)) * 1e4) / 1e4)
    worst = max((base_sd[p + ".weight"] + scale * lora[p + ".lora_b"].float() @ lora[p + ".lora_a"].float()
                 - ad["model"][p + ".weight"].float()).abs().max().item() for p in pre)
    if worst > 1e-5:
        raise SystemExit(f"{path}: base + {scale} * B @ A misses the merged weights by {worst:.2e}")
    r = lora[pre[0] + ".lora_a"].shape[0]
    print(f"adapter {Path(path).name}: {len(pre)} layers, r {r}, scale {scale:g}, "
          f"merge check max |diff| {worst:.1e}, {sum(v.numel() for v in lora.values()) / 1e6:.2f}M params")
    return {"lora": lora, "prefixes": pre, "scale": scale, "r": r, "ck": ad}


def attach_adapter(dec, adapter: dict) -> int:
    """Wrap each adapted Linear of a (quantised) MobileAnuLM in a GatedLoRA."""
    lora, s = adapter["lora"], adapter["scale"]
    for p in adapter["prefixes"]:
        owner, _, leaf = p.rpartition(".")
        mod = dec.get_submodule(owner)
        setattr(mod, leaf, GatedLoRA(getattr(mod, leaf), lora[p + ".lora_a"], lora[p + ".lora_b"], s))
    return len(adapter["prefixes"])


def trim8(feats: np.ndarray) -> np.ndarray:
    """The phone's audio_encoder takes a multiple of 8 mel frames (4 stacked states x conv
    stride 2): drop the last 0-7 frames (at most 70 ms)."""
    return feats[:, : feats.shape[1] // 8 * 8]


def build(quant_audio: bool = True, fast: bool = True, adapter_path: str = ""):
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
    if adapter_path:
        ad = load_adapter(adapter_path, sd)
        attach_adapter(dec, ad)
        dec = AdapterDecoder(dec).eval()
        ck["adapter"] = {"source": Path(adapter_path).name, "r": ad["r"], "scale": ad["scale"],
                         "targets": sorted({p.split(".", 2)[2] for p in ad["prefixes"]}),
                         "tasks": ad["ck"].get("tasks", "")}
        del ad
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
    ap.add_argument("--adapter", default="", help="a checkpoint with a 'lora' dict: one file, switchable adapter")
    ap.add_argument("--parity", nargs="?", const="-", default="",
                    help="with --adapter: logits of g=0 / g=1 against the base and the adapter's merged model "
                         "(eager); given the exported .pte, also through the ExecuTorch runtime")
    args = ap.parse_args()
    torch.set_num_threads(8)

    if args.parity:
        return parity(args.adapter, "" if args.parity == "-" else args.parity)
    if args.check:
        return check(Path(args.check), args.limit)
    dec, tok, front, eye, tk, ck = build(fast=not args.eval, adapter_path=args.adapter)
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
    seq = Dim("seq", min=1, max=128)
    progs = {
        # with an adapter: a third input, the gate g (1,) float
        "text_decoder": export(dec, (torch.zeros(1, 2, 1024), torch.tensor([0]), torch.zeros(1)),
                               dynamic_shapes=({1: seq}, None, None), strict=False) if args.adapter else
                        export(dec, (torch.zeros(1, 2, 1024), torch.tensor([0])),
                               dynamic_shapes=({1: seq}, None), strict=False),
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
    if args.adapter:
        a = ck["adapter"]
        tasks = json.dumps(a.pop("tasks"), default=str)
        # the adapter's model writes the tool calls and the multi-step steps (the app sets g = 1 there)
        meta["toolcall"] = meta["toolcall"] or "toolcall" in tasks
        meta["multistep"] = meta["multistep"] or "multistep" in tasks
        meta["adapter"] = True
        meta["adapter_info"] = {**a, "gate_input": "text_decoder input 3, (1,) float: 0 off, 1 on"}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


PARITY_PROMPTS = ["Question: What is the capital of India?\nAnswer:",
                  "प्रश्न: भारत की राजधानी क्या है?\nउत्तर:",
                  "Question: फ़ोन टूल कॉल: set an alarm for 6 am and remind me at 9 pm to take medicine\nAnswer:",
                  "प्रश्न: फ़ोन टूल कॉल: पापा को कॉल करो\nउत्तर:"]


@torch.no_grad()
def parity(adapter_path: str, pte: str, n_new: int = 16):
    """g = 0 against the base, g = 1 against the adapter's merged model, on PARITY_PROMPTS: each
    model is teacher-forced on the fp32 reference's greedy continuation (n_new tokens) and its
    logits compared at every position. The quantisation noise of today's exports (the base and
    the merged model each quantised whole) is printed beside, as the yardstick."""
    import export_pte
    from anulm.model import load_checkpoint
    from anulm_mobile import MobileAnuLM
    from tokenizers import Tokenizer
    if not adapter_path:
        raise SystemExit("--parity needs --adapter")
    tk = Tokenizer.from_file(str(pc_asr.TOKENIZER))
    ck = load_checkpoint(str(SRC), "cpu")
    cfg = ck["cfg"]
    base_sd = {k: v.float() for k, v in ck["model"].items()}
    ad = load_adapter(adapter_path, base_sd)
    on_sd = {k: v.float() for k, v in ad["ck"]["model"].items()}

    def mk(sd, quant):
        m = MobileAnuLM.from_anulm_state(cfg, sd, TEXT_VOCAB, max_len=1024, fast=quant, embeds_in=True).eval()
        if quant:
            export_pte.quantize(m, "mixed", 32, "int8")
        return m

    def eager(m, gate=None):
        dec = m if gate is None else m.dec
        emb = dec.embed_tokens

        def run(ids):
            m.reset()
            kw = () if gate is None else (torch.tensor([float(gate)]),)
            out = [m(emb(torch.tensor([ids[:-n_new]])), torch.tensor([0]), *kw)[0]]
            for i in range(len(ids) - n_new, len(ids)):
                out.append(m(emb(torch.tensor([[ids[i]]])), torch.tensor([i]), *kw)[0])
            return torch.stack(out)
        return run

    def greedy_ids(m, prompt):
        ids = list(prompt)
        m.reset()
        lg = m(m.embed_tokens(torch.tensor([ids])), torch.tensor([0]))[0]
        for _ in range(n_new):
            ids.append(int(lg.argmax()))
            lg = m(m.embed_tokens(torch.tensor([[ids[-1]]])), torch.tensor([len(ids) - 1]))[0]
        return ids

    t0 = time.time()
    base32, on32 = mk(base_sd, False), mk(on_sd, False)
    baseq, onq = mk(base_sd, True), mk(on_sd, True)
    one = mk(base_sd, True)
    one_emb = one.embed_tokens
    attach_adapter(one, ad)
    one = AdapterDecoder(one).eval()
    one.dec.embed_tokens = one_emb
    print(f"models built in {time.time() - t0:.0f}s")
    seqs = {}
    for i, p in enumerate(PARITY_PROMPTS):
        pid = tk.encode(p).ids
        seqs[("off", i)] = greedy_ids(base32, pid)
        seqs[("on", i)] = greedy_ids(on32, pid)
        print(f"prompt {i}: off -> {tk.decode(seqs[('off', i)][len(pid):])!r}\n          on  -> "
              f"{tk.decode(seqs[('on', i)][len(pid):])!r}")

    runs = {"base_fp32": ("off", eager(base32)), "base_q (today's anulm_omni_tools export)": ("off", eager(baseq)),
            "onefile g=0": ("off", eager(one, 0)),
            "v3_fp32": ("on", eager(on32)), "v3_q (today's anulm_omni_agent_v3 export)": ("on", eager(onq)),
            "onefile g=1": ("on", eager(one, 1))}
    # The graph torch.export captures (what the .pte is lowered from): the gate must be a live input.
    from torch.export import Dim, export
    one.reset()
    ep = export(one, (torch.zeros(1, 2, 1024), torch.tensor([0]), torch.zeros(1)),
                dynamic_shapes=({1: Dim("seq", min=1, max=128)}, None, None), strict=False)
    gm = ep.module()

    def exported(gate):
        def run(ids):
            with torch.no_grad():
                for k, b in gm.named_buffers():
                    if "cache" in k:
                        b.zero_()
            g = torch.tensor([float(gate)])
            out = [gm(one_emb(torch.tensor([ids[:-n_new]])), torch.tensor([0]), g)[0]]
            for i in range(len(ids) - n_new, len(ids)):
                out.append(gm(one_emb(torch.tensor([[ids[i]]])), torch.tensor([i]), g)[0])
            return torch.stack(out)
        return run
    runs["exported graph g=0"] = ("off", exported(0))
    runs["exported graph g=1"] = ("on", exported(1))
    if pte:
        import et_llama_ops
        et_llama_ops.register()
        try:
            from executorch.runtime import Runtime
            rt = Runtime.get()
        except ImportError as e:      # Smart App Control blocks the pybind runtime's _C DLL on this PC
            print(f"ExecuTorch runtime unavailable, .pte not run on the PC: {e}")
            pte = ""
    if pte:

        def runtime(path, gate):
            prog = rt.load_program(str(path))
            emb_m = prog.load_method("token_embedding")

            def run(ids):
                dec = prog.load_method("text_decoder")                   # fresh method = zeroed cache
                g = [] if gate is None else [torch.tensor([float(gate)])]
                emb = lambda t: emb_m.execute([torch.tensor([t])])[0]   # noqa: E731
                out = [dec.execute([emb(ids[:-n_new]), torch.tensor([0]), *g])[0][0]]
                for i in range(len(ids) - n_new, len(ids)):
                    out.append(dec.execute([emb([ids[i]]), torch.tensor([i]), *g])[0][0])
                return torch.stack(out)
            return run
        outdir = ROOT / "mobile" / "out"
        runs["pte onefile g=0"] = ("off", runtime(pte, 0))
        runs["pte onefile g=1"] = ("on", runtime(pte, 1))
        for name, mode, f in (("pte anulm_omni_tools", "off", "anulm_omni_tools.pte"),
                              ("pte anulm_omni_agent_v3", "on", "anulm_omni_agent_v3.pte")):
            if (outdir / f).exists():
                runs[name] = (mode, runtime(outdir / f, None))
    logits = {}
    for name, (mode, run) in runs.items():
        t0 = time.time()
        logits[name] = [run(seqs[(mode, i)]) for i in range(len(PARITY_PROMPTS))]
        print(f"ran {name} in {time.time() - t0:.0f}s", flush=True)

    def cmp(a, b):
        la, lb = torch.cat(logits[a]), torch.cat(logits[b])
        d = (la - lb).abs()
        agree = (la.argmax(-1) == lb.argmax(-1)).float().mean().item()
        return {"a": a, "b": b, "max_abs": round(d.max().item(), 5), "mean_abs": round(d.mean().item(), 6),
                "argmax_agree": round(agree, 4), "positions": la.shape[0]}

    pairs = [("onefile g=0", "base_q (today's anulm_omni_tools export)"), ("onefile g=0", "base_fp32"),
             ("base_q (today's anulm_omni_tools export)", "base_fp32"),
             ("onefile g=1", "v3_fp32"), ("v3_q (today's anulm_omni_agent_v3 export)", "v3_fp32"),
             ("onefile g=1", "v3_q (today's anulm_omni_agent_v3 export)"),
             ("exported graph g=0", "onefile g=0"), ("exported graph g=1", "onefile g=1")]
    if pte:
        pairs += [("pte onefile g=0", "onefile g=0"), ("pte onefile g=1", "onefile g=1"),
                  ("pte onefile g=0", "base_fp32"), ("pte onefile g=1", "v3_fp32")]
        if "pte anulm_omni_tools" in logits:
            pairs += [("pte onefile g=0", "pte anulm_omni_tools"), ("pte anulm_omni_tools", "base_fp32")]
        if "pte anulm_omni_agent_v3" in logits:
            pairs += [("pte onefile g=1", "pte anulm_omni_agent_v3"), ("pte anulm_omni_agent_v3", "v3_fp32")]
    rows = [cmp(a, b) for a, b in pairs]
    # how far apart the two models are, so the numbers above have a scale
    off_on = torch.cat([logits["base_fp32"][i] - eager(on32)(seqs[("off", i)]) for i in range(len(PARITY_PROMPTS))])
    print(f"\nscale: |base_fp32 - v3_fp32| on the same tokens: max {off_on.abs().max():.3f}, "
          f"mean {off_on.abs().mean():.4f}")
    for r in rows:
        print(f"{r['a']:>42} vs {r['b']:<42} max {r['max_abs']:8.5f}  mean {r['mean_abs']:.6f}  "
              f"argmax agree {100 * r['argmax_agree']:.1f}% ({r['positions']} positions)")
    return rows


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
    side = pte.with_suffix(".json")
    gate = [torch.zeros(1)] if side.exists() and json.loads(side.read_text(encoding="utf-8")).get("adapter") else []
    step = lambda e, p: state["dec"].execute([e, p, *gate])[0]     # noqa: E731  (adapter off)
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
