"""The recordings and photos as tar files of about 2 GB, because a Hugging Face folder holds at most 10,000 files.

    python -X utf8 tools/pack_media.py unpack --data ../data [--delete]     # after a download; --delete removes each tar once unpacked

data/media_tar/media-NNN.tar holds paths like media/mucs_hi_en/train_clips/x.wav, relative to data/. INDEX.json lists every tar with its
size, sha256 and number of files. Running it again skips what is already there. `plan` and `pack` are used by tools/upload_data.py.
"""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

SIZE = 2_000_000_000


def sha(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan(data: Path) -> list[list[Path]]:
    """The files of every tar, in name order, so the same folder always gives the same tars."""
    groups, size = [[]], 0
    for p in sorted(x for x in (data / "media").rglob("*") if x.is_file()):
        n = p.stat().st_size
        if size + n > SIZE and groups[-1]:
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += n
    return groups


def pack(data: Path, files: list[Path], dst: Path) -> dict:
    def plain(t: tarfile.TarInfo) -> tarfile.TarInfo:      # no user name or date of the packing PC
        t.uid = t.gid = t.mtime = 0
        t.uname = t.gname = ""
        t.mode = 0o644
        return t
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w", format=tarfile.PAX_FORMAT) as t:
        for p in files:
            t.add(p, p.relative_to(data).as_posix(), filter=plain)
    return {"name": dst.name, "files": len(files), "bytes": dst.stat().st_size, "sha256": sha(dst)}


def unpack(data: Path, delete: bool):
    index = json.load(open(data / "media_tar" / "INDEX.json", encoding="utf-8"))
    for x in index:
        p = data / "media_tar" / x["name"]
        done = data / "media" / f".{x['name']}.done"
        if done.exists():
            continue
        if not p.exists():
            sys.exit(f"{p} is missing: run the download again")
        if p.stat().st_size != x["bytes"] or sha(p) != x["sha256"]:
            sys.exit(f"{p} is damaged: delete it and run the download again")
        with tarfile.open(p) as t:
            t.extractall(data, filter="data")
        done.parent.mkdir(exist_ok=True)
        done.touch()
        if delete:
            p.unlink()
        print(f"{x['name']}: {x['files']:,} files", flush=True)
    print(f"{sum(x['files'] for x in index):,} recordings and photos are in {data / 'media'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("unpack",)); ap.add_argument("--data", required=True); ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    unpack(Path(a.data).resolve(), a.delete)


if __name__ == "__main__":
    main()
