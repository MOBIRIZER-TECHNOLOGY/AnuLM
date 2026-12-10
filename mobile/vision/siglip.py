"""SigLIP ViT-B/16 (224) in plain PyTorch, for export to the phone, plus the image projector.

The model's eye is timm's vit_base_patch16_siglip_224 (Apache 2.0, frozen) read with
forward_features: 196 patch tokens after the final LayerNorm (no class token, the attention-pool
head unused). timm needs a torch this PC's Smart App Control blocks, so this is the same network
from the same weights: patchify (as a reshape + matmul), + pos_embed, 12 pre-LN blocks (exact
GELU, LayerNorm eps 1e-6), final LayerNorm. Then the projector pools 2x2 patches -> 49 vectors.

Preprocessing, as timm's eval transform for this model: shortest side to 248 (bicubic), centre
crop 224, (x - 0.5) / 0.5.

    python mobile/vision/prep_images.py  # PIL lives in another Python here: images -> out/pix_*.npy
    python mobile/vision/siglip.py      # caption / answer the 22 demo images on the PC
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D, HEADS, LAYERS, PATCH, SIDE = 768, 12, 12, 16, 224
GRID = SIDE // PATCH                       # 14
POOL = 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, eps=1e-6)
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)
        self.norm2 = nn.LayerNorm(D, eps=1e-6)
        self.fc1 = nn.Linear(D, 4 * D)
        self.fc2 = nn.Linear(4 * D, D)

    def forward(self, x):
        B, T, _ = x.shape
        hd = D // HEADS
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, HEADS, hd).permute(2, 0, 3, 1, 4)
        att = torch.softmax((q @ k.transpose(-1, -2)) * hd ** -0.5, dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class SigLIP(nn.Module):
    """(1, 3, 224, 224) normalised -> (1, 196, 768) patch states."""

    def __init__(self):
        super().__init__()
        self.patch_w = nn.Parameter(torch.zeros(D, 3 * PATCH * PATCH), requires_grad=False)
        self.patch_b = nn.Parameter(torch.zeros(D), requires_grad=False)
        self.pos = nn.Parameter(torch.zeros(1, GRID * GRID, D), requires_grad=False)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(D, eps=1e-6)

    def forward(self, img):
        x = img.reshape(1, 3, GRID, PATCH, GRID, PATCH).permute(0, 2, 4, 1, 3, 5)
        x = F.linear(x.reshape(1, GRID * GRID, 3 * PATCH * PATCH), self.patch_w, self.patch_b) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class ImageProjector(nn.Module):
    """vision_encoder.ImageProjector: 2x2 pooling of the 14x14 grid, then Linear, GELU, Linear, LN."""

    def __init__(self, in_dim=D, out_dim=1024, pool=POOL):
        super().__init__()
        d = in_dim * pool * pool
        self.pool = pool
        self.net = nn.Sequential(nn.Linear(d, max(out_dim, d)), nn.GELU(), nn.Linear(max(out_dim, d), out_dim),
                                 nn.LayerNorm(out_dim))

    def forward(self, patches):                     # (1, 196, 768) -> (1, 49, 1024)
        g, p = GRID, self.pool
        x = patches.reshape(g // p, p, g // p, p, D).permute(0, 2, 1, 3, 4)
        return self.net(x.reshape(1, (g // p) ** 2, D * p * p))


def weights_path() -> Path:
    snaps = Path.home() / ".cache/huggingface/hub/models--timm--vit_base_patch16_siglip_224.v2_webli/snapshots"
    return next(snaps.glob("*/model.safetensors"))


def load_siglip() -> SigLIP:
    from safetensors.torch import load_file
    sd = load_file(str(weights_path()))
    m = SigLIP()
    new = {"patch_w": sd["patch_embed.proj.weight"].reshape(D, -1), "patch_b": sd["patch_embed.proj.bias"],
           "pos": sd["pos_embed"], "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"]}
    names = {"norm1": "norm1", "qkv": "attn.qkv", "proj": "attn.proj", "norm2": "norm2",
             "fc1": "mlp.fc1", "fc2": "mlp.fc2"}
    for i in range(LAYERS):
        for ours, theirs in names.items():
            for t in ("weight", "bias"):
                new[f"blocks.{i}.{ours}.{t}"] = sd[f"blocks.{i}.{theirs}.{t}"]
    m.load_state_dict({k: v.float() for k, v in new.items()})
    return m.eval()


def preprocess(path) -> torch.Tensor:
    """timm's eval transform for this model: Resize(248, bicubic) on the short side, centre crop 224."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = 248 / min(w, h)
    nw, nh = (248, int(h * s)) if w <= h else (int(w * s), 248)     # torchvision truncates
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = int(round((nw - SIDE) / 2.0)), int(round((nh - SIDE) / 2.0))
    img = img.crop((left, top, left + SIDE, top + SIDE))
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return ((x - 0.5) / 0.5)[None]


def look_items(root: Path):
    items = json.load(open(root / "examples/samples/samples.json", encoding="utf-8"))["items"]
    saved = {r["id"]: r for r in json.load(open(root / "examples/samples/results.json", encoding="utf-8"))["items"]}
    return [(it, saved.get(it["id"], {}).get("output")) for it in items if it["tab"] == "look"]


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    sys.path.insert(0, str(here.parent / "speech"))
    sys.path.insert(0, str(here.parent))
    sys.path.insert(0, str(root))
    import pc_asr
    from anulm.model import load_checkpoint
    torch.set_num_threads(8)
    _, mob, _, markers, emb, tok, _ = pc_asr.load()
    ck = load_checkpoint(str(pc_asr.SRC), "cpu")
    proj = ImageProjector().eval()
    proj.load_state_dict({k: v.float() for k, v in ck["vision_proj"].items()})
    vit = load_siglip()
    eos = tok.token_to_id("<|endoftext|>")
    same = 0
    rows = []
    for it, saved in look_items(root):
        q = it["inputs"].get("question") or ""
        with torch.no_grad():
            pix = torch.from_numpy(np.load(here / "out" / f"pix_{it['id']}.npy"))   # prep_images.py (PIL)
            parts = [markers["image_bos"][None], proj(vit(pix))[0],
                     markers["image_eos"][None]]
            if q:
                parts.append(emb[tok.encode(f" Question: {q.strip()} Answer:").ids])
            prefix = torch.cat(parts, 0)
            out = pc_asr.greedy_mobile(mob, emb, prefix, eos, max_new=16 if q else 40, n=0, rep=1.2)
        text = tok.decode(out).strip().split("\n")[0]
        same += text == saved
        rows.append({"id": it["id"], "question": q, "reference": it.get("reference"), "saved": saved, "pc": text})
        print(f"{it['id']}: {text!r}\n   saved: {saved!r}  {'SAME' if text == saved else ''}", flush=True)
    (here / "out").mkdir(exist_ok=True)
    (here / "out" / "pc_look.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                encoding="utf-8")
    print(f"\nidentical to the saved full-model outputs: {same}/{len(rows)}")
