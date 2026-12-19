"""The public copy of the clean data folder, with the code and tokenizer that go with it. Made on this disk only; uploads nothing.

    python -X utf8 tools/build_release.py [--data ../AnuLM-data] [--out ../AnuLM-release] [--no-media]

- data/   the clean data folder without gated rows (their terms must be accepted on Hugging Face) and without Open Images photos
          that have no author credit; the credit lists go to data/credits/. Unchanged files are hard links. --no-media leaves the
          recordings and photos out.
- code/   the files of the current git commit, without archive/ and the screenshots.
- README.md, LICENSES.md and CHECKSUMS.json
"""
import argparse
import collections
import csv
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_data_root as B          # noqa: E402
import data_registry as R            # noqa: E402

CREDITS = ("omni/ATTRIBUTION_open_images.csv", "next/ATTRIBUTION_open_images_extra.csv", "omni/ATTRIBUTION_textvqa.csv")
NO_KATHBATH = """## Getting Kathbath yourself

The Hindi recordings of [ai4bharat/Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) (CC BY 4.0) are not here: every user accepts its terms on Hugging Face.

1. Sign in on Hugging Face, open the dataset page and accept the terms.
2. Run `hf auth login`, then `python -m anulm.multimodal.omni_data --help` in `code/`: its Kathbath step downloads the files and cuts the clips.
"""
NOT_CODE = ("archive/", "docs/screens/", "docs/ui_shots/", "docs/ui_batch1/")


def release_filter():
    """allowed(row): not gated, and any Open Images photo has an author credit."""
    credited = set()
    for c in CREDITS:
        with open(B.MAIN / "data" / c, encoding="utf-8", newline="") as f:
            credited.update(row[0] for row in csv.reader(f))

    def allowed(r: dict) -> bool:
        if "(gated)" in r["source"]:
            return False
        return "Open Images" not in r["source"] or Path(r["media"]).stem in credited
    return allowed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT.parent / "AnuLM-data")); ap.add_argument("--out", default=str(ROOT.parent / "AnuLM-release"))
    ap.add_argument("--no-media", action="store_true")
    a = ap.parse_args()
    a.media = not a.no_media
    src, out = Path(a.data).resolve(), Path(a.out).resolve()
    if (out / "data").exists() and not (out / "CHECKSUMS.json").exists():
        sys.exit(f"{out} was not made by this tool")
    for k in ("data", "code"):
        shutil.rmtree(out / k, ignore_errors=True)         # links and copies only: the data folder keeps its files
    dst = out / "data"
    s = json.load(open(src / "DATASETS.json", encoding="utf-8"))
    allowed = release_filter()
    for c in CREDITS:
        B.link(B.MAIN / "data" / c, dst / "credits" / Path(c).name)

    licences, media, removed = collections.defaultdict(collections.Counter), set(), {}
    for d in s["datasets"]:
        if d.get("missing"):
            continue
        p = src / d["path"]
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and not f.name.endswith(".zst.json"):
                    B.link(f, dst / f.relative_to(src))
            d["bytes"] = sum(f.stat().st_size for f in (dst / d["path"]).rglob("*") if f.is_file())
            licences[str(d["licence"])][d["name"]] += d.get("rows") or 0
        elif p.suffix == ".jsonl":
            rows = [(l, json.loads(l)) for l in open(p, encoding="utf-8", newline="\n")]
            keep = [(l, r) for l, r in rows if allowed(r)]
            for _, r in keep:
                licences[r["license"]][r["source"]] += 1
                if r.get("media"):
                    media.add(r["media"])
            if len(keep) == len(rows):
                B.link(p, dst / d["path"])
            else:
                (dst / d["path"]).parent.mkdir(parents=True, exist_ok=True)
                with open(dst / d["path"], "w", encoding="utf-8", newline="\n") as f:
                    f.writelines(l for l, _ in keep)
                removed[d["name"]] = dict(collections.Counter("gated" if "(gated)" in r["source"] else "photo without credit" for _, r in rows if not allowed(r)))
                d.update(rows=len(keep), gated_rows=0, tokens=None, bytes=(dst / d["path"]).stat().st_size,
                         row_licences=dict(collections.Counter(r["license"] for _, r in keep)), languages=dict(collections.Counter(r["language"] for _, r in keep)))
                d["sha256"], d["partial_hash"] = R.sha(dst / d["path"])
        else:
            B.link(p, dst / d["path"])
    if removed:
        count = B.counter()
        for d in s["datasets"]:
            if d["name"] in removed:
                d["tokens"] = count([m["content"] for l in open(dst / d["path"], encoding="utf-8", newline="\n") for m in json.loads(l)["messages"] if m["content"]])
    if a.media:
        for m in sorted(media):
            B.link(src / m, dst / m)
    s.update(rows_removed=removed, media_included=a.media, media_files=len(media), media_bytes=sum((src / m).stat().st_size for m in media))
    s["bytes"] = sum(d.get("bytes", 0) for d in s["datasets"]) + (s["media_bytes"] if a.media else 0)
    json.dump(s, open(dst / "DATASETS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    B.readme(dst)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    tar = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(out / "code", members=[m for m in t.getmembers() if not m.name.startswith(NOT_CODE)], filter="data")

    L = ["# Licences of the data", "", "Each row names its own source and licence; this is the summary. Share-alike (CC BY-SA) sets stay share-alike in any copy.", "",
         "| licence | source | rows |", "|---|---|---|"]
    L += [f"| {k.replace('|', '/')} | {n} | {c:,} |" for k in sorted(licences) for n, c in licences[k].most_common()]
    (out / "LICENSES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    words = (dst / "README.md").read_text(encoding="utf-8")
    head = ["# AnuLM: everything needed to train it again", "",
            "**AnuLM is a small AI model for Hindi and English, trained from scratch on one home graphics card, and the free study tutor built on it that runs on an Android phone without internet.** "
            "This package has its data, code and tokenizer.", "",
            "[हिन्दी में पढ़ें](code/README.hi.md) · [About the model](code/README.md) · [Training guide: time, disk and score of every stage](code/docs/TRAINING.md) · [Licences](LICENSES.md)", "",
            "## Three commands", "", "```", "cd code", "pip install -r requirements.txt huggingface_hub tokenizers faster-whisper timm pillow",
            "python -X utf8 tools/reproduce.py --data ../data --out runs/small --size small", "```", "",
            "The last one runs every stage on a small part of the data and takes minutes on an NVIDIA card. Its scores mean nothing: it proves that your setup works. "
            "Use `--size full` for the real training: about 8 days on an RTX 5070 Ti.", "",
            "## What is here", "", f"- `data/`: the clean data. `code/`: AnuLM at git commit `{commit[:7]}`. `CHECKSUMS.json`: sha256 of the data files."]
    if not a.media:
        head += [f"The {s['media_files']:,} recordings and photos ({s['media_bytes'] / 1e9:.0f} GB) are not in this copy; the speech and image lists name their sources. Without them only the text stages can run.", ""]
    if removed:
        head += ["- Left out: " + "; ".join(f"{n:,} rows of {k} ({why})" for k, v in removed.items() for why, n in v.items()) + ".", ""]
    head += ["- Open Images photos are CC BY 2.0: the author and address of each one is in `data/credits/`.", "", NO_KATHBATH]
    (out / "README.md").write_text("\n".join(head) + "\n" + words.split("\n", 2)[2], encoding="utf-8")
    sums = {f.relative_to(out).as_posix(): dict(zip(("sha256", "partial"), R.sha(f)), bytes=f.stat().st_size)
            for f in sorted(out.rglob("*")) if f.is_file() and "media" not in f.relative_to(out).parts[:2] and "code" != f.relative_to(out).parts[0] and f.name != "CHECKSUMS.json"}
    json.dump({"commit": commit, "files": sums}, open(out / "CHECKSUMS.json", "w", encoding="utf-8"), indent=1)
    print(f"{out}: {len(sums)} data files, {sum(x['bytes'] for x in sums.values()) / 1e9:.1f} GB; rows removed {removed}; media {'in' if a.media else 'left out'}: {len(media)} files, {s['media_bytes'] / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
