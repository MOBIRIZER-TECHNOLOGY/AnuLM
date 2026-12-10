"""Demo images -> normalised (1, 3, 224, 224) arrays, out/pix_<id>.npy, with siglip.preprocess.
Separate because PIL and torch live in different Pythons on this PC (Smart App Control)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
for it in json.load(open(ROOT / "examples/samples/samples.json", encoding="utf-8"))["items"]:
    if it["tab"] != "look":
        continue
    img = Image.open(ROOT / "examples/samples" / it["inputs"]["image"]).convert("RGB")
    w, h = img.size
    s = 248 / min(w, h)
    nw, nh = (248, int(h * s)) if w <= h else (int(w * s), 248)
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = int(round((nw - 224) / 2.0)), int(round((nh - 224) / 2.0))
    img = img.crop((left, top, left + 224, top + 224))
    x = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5
    np.save(OUT / f"pix_{it['id']}.npy", x.transpose(2, 0, 1)[None].astype(np.float32))
