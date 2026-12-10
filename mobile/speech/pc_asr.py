"""Speech on the PC, three ways, on the 50 demo clips (25 English, 25 Hindi):

  ref     the original model (anulm.model.AnuLM.decode_from_embeds), ct2 encoder states
  mobile  the phone model (MobileAnuLM, embeds in, fp32), the same states
  pte-sim (with --states torch) states from our own PyTorch Whisper encoder, as the phone will run it

Prompt layout (speech_encoder.ContinuousSpeech): <|speech|> [projected audio] <|text|>,
greedy, no repeated trigram, stop at EOS. Run with the et151 venv after ref_states.py.

    python mobile/speech/pc_asr.py [--states ct2|torch] [--quant none|mixed]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from anulm.model import AnuLM, load_checkpoint  # noqa: E402
from anulm.eval.eval_speech import wer  # noqa: E402
from anulm_mobile import MobileAnuLM  # noqa: E402

# ANULM_EXPORT_SRC: another Omni checkpoint (a .pt or exported folder), e.g. ckpt_omni_tools.pt.
SRC = Path(os.environ["ANULM_EXPORT_SRC"]) if os.environ.get("ANULM_EXPORT_SRC") else ROOT / "release" / "AnuLM-Omni-400M"
# The tokenizer is the same for every Omni checkpoint; a bare .pt has no folder to hold it.
TOKENIZER = (SRC if SRC.is_dir() else ROOT / "release" / "AnuLM-Omni-400M") / "tokenizer.json"
TEXT_VOCAB = 32768
STACK = 4


class AudioProjector(nn.Module):
    """speech_encoder.AudioProjector: stack 4 Whisper states -> Linear, GELU, Linear, LayerNorm."""

    def __init__(self, in_dim=768, out_dim=1024, stack=STACK):
        super().__init__()
        d = in_dim * stack
        self.stack = stack
        self.net = nn.Sequential(nn.Linear(d, max(out_dim, d)), nn.GELU(), nn.Linear(max(out_dim, d), out_dim),
                                 nn.LayerNorm(out_dim))

    def forward(self, states):                      # (1, T, 768) -> (1, T // 4, 1024)
        B, T, D = states.shape
        T = T - T % self.stack
        return self.net(states[:, :T].reshape(B, T // self.stack, D * self.stack))


def load(quant: str = "none"):
    from dataclasses import replace
    ck = load_checkpoint(str(SRC), "cpu")
    cfg = replace(ck["cfg"], moe_impl="sparse")
    sd = {k: v.float() for k, v in ck["model"].items()}
    ref = AnuLM(cfg).eval()
    ref.load_state_dict(sd, strict=False)
    proj = AudioProjector().eval()
    proj.load_state_dict({k: v.float() for k, v in ck["proj"].items()})
    mob = MobileAnuLM.from_anulm_state(cfg, sd, TEXT_VOCAB, max_len=1024, fast=False, embeds_in=True).eval()
    if quant != "none":
        import export_pte
        export_pte.quantize(mob, quant, 32, "fp32")
    emb = sd["embed_tokens.weight"]
    from anulm.multimodal.speech_vocab import vocab_of
    v = vocab_of(ck)
    markers = {"speech_bos": emb[v.speech_bos], "text_bos": emb[v.text_bos],
               "image_bos": emb[v.image_bos], "image_eos": emb[v.image_eos]}
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER))
    return ref, mob, proj, markers, emb[:TEXT_VOCAB], tok, v


def prefix_of(states, proj, markers):
    with torch.no_grad():
        a = proj(torch.from_numpy(states)[None])[0]
    return torch.cat([markers["speech_bos"][None], a, markers["text_bos"][None]], 0)


def greedy_mobile(mob, emb, prefix, eos, max_new=64, n=3, rep=1.0):
    """decode_from_embeds' loop on the phone model: prefill in 128-position chunks."""
    mob.reset()
    with torch.no_grad():
        p = 0
        while p < prefix.shape[0]:
            e = min(p + 128, prefix.shape[0])
            logits = mob(prefix[None, p:e], torch.tensor([p]))
            p = e
        out = []
        for _ in range(max_new):
            s = logits[0].clone()
            if rep != 1.0 and out:                          # CTRL rule over emitted tokens (captions)
                ids = torch.tensor(sorted(set(out)))
                seen = s[ids]
                s[ids] = torch.where(seen > 0, seen / rep, seen * rep)
            if n and len(out) >= n - 1:
                tail = tuple(out[len(out) - (n - 1):])
                for j in range(len(out) - n + 1):
                    if tuple(out[j:j + n - 1]) == tail:
                        s[out[j + n - 1]] = float("-inf")
            nxt = int(s.argmax())
            if nxt == eos:
                break
            out.append(nxt)
            logits = mob(emb[nxt][None, None], torch.tensor([p]))
            p += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="ct2", choices=["ct2", "torch"])
    ap.add_argument("--quant", default="none")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-ref", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", "12")))
    ref, mob, proj, markers, emb, tok, v = load(args.quant)
    eos = tok.token_to_id("<|endoftext|>")
    enc = None
    if args.states == "torch":
        from whisper_encoder import load_whisper_encoder
        enc = load_whisper_encoder()
    clips = [json.loads(l) for l in open(HERE / "out" / "clips.jsonl", encoding="utf-8")]
    if args.limit:
        clips = clips[:args.limit]
    rows, tot = [], {}
    for c in clips:
        z = np.load(HERE / "out" / f"ref_{c['id']}.npz")
        states = z["states"]
        if enc is not None:
            with torch.no_grad():
                states = enc(torch.from_numpy(z["feats"])[None])[0].numpy()
        prefix = prefix_of(states, proj, markers)
        r = {"id": c["id"], "lang": c["lang"], "reference": c["reference"]}
        if not args.skip_ref:
            with torch.no_grad():
                out = ref.decode_from_embeds(prefix, 64, stop=lambda t: t == eos or t >= TEXT_VOCAB, no_repeat_ngram=3)
            r["ref"] = tok.decode(out).strip().split("\n")[0]
        t0 = time.time()
        r["mobile"] = tok.decode(greedy_mobile(mob, emb, prefix, eos)).strip().split("\n")[0]
        r["sec"] = round(time.time() - t0, 1)
        for k in ("ref", "mobile"):
            if k in r:
                e, n = wer(c["reference"], r[k])
                t = tot.setdefault((c["lang"], k), [0, 0])
                t[0] += e
                t[1] += n
        rows.append(r)
        print(c["id"], "| ref:", r.get("ref", "")[:60], "| mob:", r["mobile"][:60], flush=True)
    tag = f"{args.states}_{args.quant}"
    (HERE / "out" / f"pc_asr_{tag}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    same = sum(r.get("ref") == r["mobile"] for r in rows)
    print(f"\n[{tag}] identical ref/mobile transcripts: {same}/{len(rows)}")
    for (lang, k), (e, n) in sorted(tot.items()):
        print(f"  WER {lang} {k:6}: {100 * e / max(n, 1):.1f}%  ({e}/{n})")


if __name__ == "__main__":
    main()
