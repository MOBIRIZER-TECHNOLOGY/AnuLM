"""Builds the offline content pack data/packs/class10_maths_hi_v1.pack (a zip) from this folder.

    python -X utf8 edtech/packs/class10_maths_hi/build_pack.py [--skip-check]

Runs check_pack.py first (refuses to build on a failure), then writes manifest.json, chunks.jsonl and
questions.jsonl into the zip with fixed timestamps, so the same sources give the same bytes. data/ is git-ignored.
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
PACK_ID, VERSION = "class10_maths_hi", 1
FILES = ["chunks.jsonl", "questions.jsonl"]
CREATED = "2026-12-16"  # fixed, so a rebuild of unchanged sources is byte-identical; bump with VERSION


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    if "--skip-check" not in sys.argv:
        r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "check_pack.py")], cwd=ROOT)
        if r.returncode != 0:
            print("check_pack.py failed: pack not built")
            return 1
    data = {f: (HERE / f).read_bytes() for f in FILES}
    rows = {f: [json.loads(l) for l in data[f].decode("utf-8").splitlines() if l.strip()] for f in FILES}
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
        "files": {f: {"sha256": sha(data[f]), "size": len(data[f])} for f in FILES},
        "min_app_version": "0.3.0",
        "retrieval": "bm25-v1",
        "embedding": None,
    }
    mbytes = (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{PACK_ID}_v{VERSION}.pack"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, b in [("manifest.json", mbytes)] + [(f, data[f]) for f in FILES]:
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
