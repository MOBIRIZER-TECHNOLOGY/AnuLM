"""Put the release package (tools/build_release.py) on a public Hugging Face dataset repo. Only with the owner's yes.

    python -X utf8 tools/upload_data.py --release ../AnuLM-release --repo toonist/AnuLM-data [--skip-media | --only-media]

The media go first, one tar at a time (made, uploaded, then removed here, so about 2 GB of disk is enough), then data, starter and
code, and the README last. A rerun skips the tars that are already there with the right checksum. Uses the saved `hf auth login`.
"""
import argparse
import json
import time
from pathlib import Path

import pack_media as M
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True); ap.add_argument("--repo", required=True)
    ap.add_argument("--skip-media", action="store_true"); ap.add_argument("--only-media", action="store_true")
    a = ap.parse_args()
    rel, api = Path(a.release).resolve(), HfApi()
    api.create_repo(a.repo, repo_type="dataset", exist_ok=True)

    def retry(f, **kw):
        for n in range(8):
            try:
                return f(repo_id=a.repo, repo_type="dataset", **kw)
            except Exception as e:                   # a dropped connection or a busy server: wait and go on
                print(f"  try {n + 1}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                if n == 7:
                    raise
                time.sleep(60 * (n + 1))

    if not a.skip_media:
        groups, tmp = M.plan(rel / "data"), rel.parent / "AnuLM-upload-tmp"
        there = {x.path: x.lfs.sha256 for x in api.list_repo_tree(a.repo, repo_type="dataset", recursive=True) if getattr(x, "lfs", None)}
        note, index = rel / "media_index.json", []
        old = {x["name"]: x for x in json.load(open(note, encoding="utf-8"))} if note.exists() else {}
        print(f"{len(groups)} tars, {sum(map(len, groups)):,} files", flush=True)
        for i, files in enumerate(groups):
            name, t = f"media-{i:03d}.tar", time.time()
            at = f"data/media_tar/{name}"
            x = old.get(name)
            if not (x and x["files"] == len(files) and there.get(at) == x["sha256"]):
                x = M.pack(rel / "data", files, tmp / name)
                if there.get(at) != x["sha256"]:
                    retry(api.upload_file, path_or_fileobj=tmp / name, path_in_repo=at, commit_message=f"Recordings and photos {i + 1} of {len(groups)}")
                (tmp / name).unlink()
                print(f"{name}: {x['files']:,} files, {x['bytes'] / 1e9:.2f} GB, {time.time() - t:.0f} s", flush=True)
            index.append(x)
            json.dump(index + [o for k, o in old.items() if k > name], open(note, "w", encoding="utf-8"), indent=1)
        retry(api.upload_file, path_or_fileobj=note, path_in_repo="data/media_tar/INDEX.json", commit_message="List of the media tars")
    if not a.only_media:
        for part in ("data", "starter", "code"):
            t = time.time()
            retry(api.upload_folder, folder_path=rel / part, path_in_repo=part, ignore_patterns=["media/**"] if part == "data" else None, commit_message=f"Add {part}")
            print(f"{part}: {time.time() - t:.0f} s", flush=True)
        for f in ("LICENSES.md", "CHECKSUMS.json", "README.md"):
            retry(api.upload_file, path_or_fileobj=rel / f, path_in_repo=f, commit_message=f"Add {f}")
    print("DONE", f"https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
