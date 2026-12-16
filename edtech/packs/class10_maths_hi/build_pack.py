"""Builds the offline content pack data/packs/class10_maths_hi_v<N>.pack (a zip) from this folder.

    python -X utf8 edtech/packs/class10_maths_hi/build_pack.py [--skip-check] [--vectors]

Runs check_pack.py first (refuses to build on a failure), then writes manifest.json, chunks.jsonl and
questions.jsonl into the zip with fixed timestamps, so the same sources give the same bytes. data/ is git-ignored.

Without --vectors: v1, keyword search only (byte-identical to the v1 pack the app ships).
With --vectors (needs onnxruntime and the EmbeddingGemma files, see edtech/packs/vectors/embed.py): v2, which
adds vectors.f16, one EmbeddingGemma vector per chunk in chunks.jsonl order (256 dims, float16 little-endian,
L2-normalised), and a manifest "embedding" entry naming the model by sha256. The app then ranks by keyword +
vector (reciprocal rank fusion); a phone without the embedding model still reads v2 and uses keywords only.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data" / "packs"
PACK_ID = "class10_maths_hi"
VECTORS = "--vectors" in sys.argv
VERSION = 2 if VECTORS else 1
FILES = ["chunks.jsonl", "questions.jsonl"]
DIMS = 256            # Matryoshka cut; edtech/packs/REVIEW_vector_search.md has the numbers behind it
MIN_COSINE = 0.40     # below this a vector-only hit is not an answer (off-topic questions top out near 0.37)
CREATED = "2026-12-16"  # fixed, so a rebuild of unchanged sources is byte-identical; bump with VERSION


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def add_vectors(chunks_file: Path, n: int, data: dict[str, bytes]) -> dict:
    """Embeds every chunk into data["vectors.f16"] by running edtech/packs/vectors/embed.py in a Python that has
    onnxruntime (ANULM_EMBED_PY, default the train venv). The zip itself is written by this Python, so build with
    the repo's usual Python (its zlib-ng) to get the same pack bytes. CPU only, one thread: the floats repeat."""
    import os
    py = os.environ.get("ANULM_EMBED_PY", "C:/Users/mobirizer/.venvs/train/Scripts/python.exe")
    out = OUT / f"{PACK_ID}_v{VERSION}.vectors.f16"          # kept next to the pack as a cache / for inspection
    OUT.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([py, "-X", "utf8", str(HERE.parent / "vectors" / "embed.py"), "vectors", str(chunks_file),
                        str(DIMS), str(out)], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("embedding failed:\n" + r.stderr[-2000:])
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    data["vectors.f16"] = out.read_bytes()
    assert len(data["vectors.f16"]) == n * DIMS * 2 and meta["count"] == n
    return {
        "model": meta["model"], "revision": meta["revision"],
        "licence": "Gemma Terms of Use (https://gemma.ai/resources/terms, was ai.google.dev/gemma/terms); notice: Gemma is provided under and "
                   "subject to the Gemma Terms of Use found at gemma.ai/resources/terms",
        "model_sha256": meta["model_sha256"],
        "file": "vectors.f16", "dtype": "float16", "dims": DIMS, "count": n, "normalised": True,
        "prompt_doc": meta["prompt_doc"], "prompt_query": meta["prompt_query"],
        "pooling": "model output sentence_embedding, first dims kept, L2-normalised again",
        "fusion": {"method": "rrf", "k": 60, "depth": 20},
        "min_cosine": MIN_COSINE,
    }


def main() -> int:
    if "--skip-check" not in sys.argv:
        r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "check_pack.py")], cwd=ROOT)
        if r.returncode != 0:
            print("check_pack.py failed: pack not built")
            return 1
    data = {f: (HERE / f).read_bytes() for f in FILES}
    rows = {f: [json.loads(l) for l in data[f].decode("utf-8").splitlines() if l.strip()] for f in FILES}
    embedding = None
    if VECTORS:
        embedding = add_vectors(HERE / "chunks.jsonl", len(rows["chunks.jsonl"]), data)
    manifest = {
        "pack_id": PACK_ID,
        "class": 10,
        "subject": "maths",
        "lang": "hi",
        "version": VERSION,
        "created": CREATED,
        "licence": {
            "src": sorted({r["src"] for f in FILES for r in rows[f]}),
            "summary": "Own work of the AnuLM team (edtech/licences.json source 'anulm_written': train and show "
                       "allowed). Explanations, examples and questions written from general mathematical knowledge; "
                       "no NCERT, Bihar Board or UP Board text.",
        },
        "counts": {"chunks": len(rows["chunks.jsonl"]), "questions": len(rows["questions.jsonl"]),
                   "chapters": len({r["chapter_no"] for r in rows["chunks.jsonl"]})},
        "files": {f: {"sha256": sha(data[f]), "size": len(data[f])} for f in data},
        "min_app_version": "0.3.0",
        "retrieval": "bm25-v1+vec-rrf-v1" if VECTORS else "bm25-v1",
        "embedding": embedding,
    }
    mbytes = (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{PACK_ID}_v{VERSION}.pack"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, b in [("manifest.json", mbytes)] + [(f, data[f]) for f in data]:
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 16, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, b)
    b = path.read_bytes()
    print(f"{path}  size {len(b)} bytes  sha256 {sha(b)}")
    print(f"chunks {manifest['counts']['chunks']}, questions {manifest['counts']['questions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
