"""Whisper-small's encoder in plain PyTorch, for export to the phone.

The model was trained on ctranslate2's encoder states (faster-whisper), which accepts a
clip's own length: a 3 s clip gives 301 mel frames -> 151 states, not 30 s of padding.
Hugging Face's WhisperEncoder insists on exactly 3,000 frames, so this re-implements the
same network (conv, conv/2, + positions[:T], 12 pre-LN blocks, final LN) for any even
number of frames up to 3,000, from openai/whisper-small's weights (MIT).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

D, HEADS, LAYERS, MELS, MAX_STATES = 768, 12, 12, 80, 1500


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D)
        self.o = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D)
        self.fc1 = nn.Linear(D, 4 * D)
        self.fc2 = nn.Linear(4 * D, D)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.ln1(x)
        hd = D // HEADS
        q = self.q(h).view(B, T, HEADS, hd).transpose(1, 2)
        k = self.k(h).view(B, T, HEADS, hd).transpose(1, 2)
        v = self.v(h).view(B, T, HEADS, hd).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-1, -2)) * hd ** -0.5, dim=-1)
        x = x + self.o((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class WhisperEncoder(nn.Module):
    """(1, 80, F) log-mel, F even and <= 3000 -> (1, F/2, 768) states."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(MELS, D, 3, padding=1)
        self.conv2 = nn.Conv1d(D, D, 3, stride=2, padding=1)
        self.pos = nn.Parameter(torch.zeros(MAX_STATES, D), requires_grad=False)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.ln = nn.LayerNorm(D)
        # For export: ExecuTorch 1.5's XNNPACK conv lowering caps a dynamic length at 32, so the
        # two kernel-3 convolutions run as three shifted slices and one matrix multiply.
        self.conv_as_matmul = False

    @staticmethod
    def _conv(x, conv, stride):
        """(1, C, T) -> (1, T // stride, out): the same numbers as conv (kernel 3, padding 1)."""
        T = x.shape[2]
        xp = F.pad(x, (1, 1))
        if stride == 1:
            taps = [xp[:, :, i:i + T] for i in range(3)]
        else:                                                 # T even: pick every second position
            taps = [xp[:, :, i:i + T].reshape(1, x.shape[1], T // 2, 2)[..., 0] for i in range(3)]
        cols = torch.cat(taps, dim=1).transpose(1, 2)         # (1, T', 3C), tap-major
        w = conv.weight.permute(0, 2, 1).reshape(conv.weight.shape[0], -1)   # (out, 3C), tap-major
        return F.linear(cols, w, conv.bias)

    def forward(self, mel):
        if self.conv_as_matmul:
            x = F.gelu(self._conv(mel, self.conv1, 1)).transpose(1, 2)
            x = F.gelu(self._conv(x, self.conv2, 2)).transpose(1, 2)
            x = x.transpose(1, 2)
        else:
            x = F.gelu(self.conv1(mel))
            x = F.gelu(self.conv2(x)).transpose(1, 2)          # (1, T, D)
        x = x + self.pos[: x.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.ln(x)


def weights_path() -> Path:
    snaps = Path.home() / ".cache/huggingface/hub/models--openai--whisper-small/snapshots"
    return next(snaps.glob("*/model.safetensors"))


def load_whisper_encoder() -> WhisperEncoder:
    from safetensors.torch import load_file
    sd = load_file(str(weights_path()))
    p = "model.encoder."
    m = WhisperEncoder()
    new = {"conv1.weight": sd[p + "conv1.weight"], "conv1.bias": sd[p + "conv1.bias"],
           "conv2.weight": sd[p + "conv2.weight"], "conv2.bias": sd[p + "conv2.bias"],
           "pos": sd[p + "embed_positions.weight"],
           "ln.weight": sd[p + "layer_norm.weight"], "ln.bias": sd[p + "layer_norm.bias"]}
    names = {"ln1": "self_attn_layer_norm", "q": "self_attn.q_proj", "k": "self_attn.k_proj",
             "v": "self_attn.v_proj", "o": "self_attn.out_proj", "ln2": "final_layer_norm",
             "fc1": "fc1", "fc2": "fc2"}
    for i in range(LAYERS):
        for ours, theirs in names.items():
            for t in ("weight", "bias"):
                key = f"{p}layers.{i}.{theirs}.{t}"
                if key in sd:
                    new[f"blocks.{i}.{ours}.{t}"] = sd[key]
    m.load_state_dict({k: v.float() for k, v in new.items()})
    return m.eval()


if __name__ == "__main__":
    import json
    import numpy as np
    here = Path(__file__).resolve().parent / "out"
    enc = load_whisper_encoder()
    worst = 0.0
    for line in open(here / "clips.jsonl", encoding="utf-8"):
        c = json.loads(line)
        z = np.load(here / f"ref_{c['id']}.npz")
        with torch.no_grad():
            got = enc(torch.from_numpy(z["feats"])[None])[0].numpy()
        ref = z["states"]
        n = min(len(got), len(ref))
        cos = (got[:n] * ref[:n]).sum(1) / (np.linalg.norm(got[:n], axis=1) * np.linalg.norm(ref[:n], axis=1))
        worst = max(worst, float(np.abs(got[:n] - ref[:n]).max()))
        print(f"{c['id']}: states {got.shape[0]} vs ct2 {ref.shape[0]}, cosine min {cos.min():.4f} mean {cos.mean():.4f}")
    print("max abs diff", worst)
