"""The public copy of the clean data folder, with the code and tokenizer that go with it. Made on this disk only; uploads nothing.

    python -X utf8 tools/build_release.py [--data ../AnuLM-data] [--out ../AnuLM-release] [--no-media]

- data/   the clean data folder without gated rows (their terms must be accepted on Hugging Face) and without Open Images photos
          that have no author credit; the credit lists go to data/credits/. Unchanged files are hard links. --no-media leaves the
          recordings and photos out.
- code/   the files of the current git commit, without archive/ and the screenshots.
- starter/ the small slice made by tools/build_starter.py, to try everything first.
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
NOT_CODE = (".claude/", "CLAUDE.md", "archive/", "docs/screens/", "docs/ui_shots/", "docs/ui_batch1/")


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
    ap.add_argument("--no-media", action="store_true"); ap.add_argument("--starter", default=str(ROOT.parent / "AnuLM-starter"), help="made by tools/build_starter.py")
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

    shutil.rmtree(out / "starter", ignore_errors=True)
    for f in (p for p in Path(a.starter).resolve().rglob("*") if p.is_file()):
        B.link(f, out / "starter" / f.relative_to(Path(a.starter).resolve()))

    L = ["# Licences of the data", "", "Each row names its own source and licence; this is the summary. Share-alike (CC BY-SA) sets stay share-alike in any copy.", "",
         "| licence | source | rows |", "|---|---|---|"]
    L += [f"| {k.replace('|', '/')} | {n} | {c:,} |" for k in sorted(licences) for n, c in licences[k].most_common()]
    (out / "LICENSES.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    words = (dst / "README.md").read_text(encoding="utf-8")
    gb, left = s["bytes"] / 1e9, "; ".join(f"{n:,} rows of {k} ({why})" for k, v in removed.items() for why, n in v.items())
    head = ["---", "pretty_name: AnuLM clean data", "license: other", "license_name: per-row-licences", "license_link: https://huggingface.co/datasets/toonist/AnuLM-data/blob/main/LICENSES.md", "language: [hi, en]",
            "task_categories: [text-generation, question-answering, automatic-speech-recognition, visual-question-answering]",
            "tags: [hindi, hinglish, education, code]", "size_categories: [10M<n<100M]", "viewer: false", "---", "",
            "# AnuLM: everything needed to train it again", "",
            "**AnuLM is a small AI model for Hindi and English, trained from scratch on one home graphics card, and the free study tutor built on it that runs on an Android phone without internet.** "
            f"This package has its data ({gb:.1f} GB), code, tokenizer and tests.", "",
            "[About the model](code/README.md) · [हिन्दी में पढ़ें](code/README.hi.md) · [Training guide: time, disk and score of every stage](code/docs/TRAINING.md) · [Licences](LICENSES.md)", "",
            "| Folder | What | Size |", "|---|---|---|",
            f"| `starter/` | a small slice of every set, to try everything first | {sum(f.stat().st_size for f in (out / 'starter').rglob('*') if f.is_file()) / 1e9:.1f} GB |",
            f"| `data/` | all the clean data; recordings and photos are in `data/media_tar/` | {gb:.1f} GB |",
            f"| `code/` | AnuLM at git commit `{commit[:7]}` | {sum(f.stat().st_size for f in (out / 'code').rglob('*') if f.is_file()) / 1e6:.0f} MB |", "",
            "## 1. Try it small", "", "```", 'hf download toonist/AnuLM-data --repo-type dataset --include "code/*" "starter/*" --local-dir AnuLM', "cd AnuLM/code",
            "pip install -r requirements.txt huggingface_hub tokenizers faster-whisper timm pillow",
            "python -X utf8 tools/reproduce.py --data ../starter --out runs/starter --size small", "```", "",
            "This trains a small model through every stage and scores it. It took 26 to 34 minutes on a CPU (`--device cpu`) and is faster on an NVIDIA card. The scores mean nothing; it proves that your setup works.", "",
            "## 2. Check the data and score a model", "", "```",
            "python -X utf8 tools/test_data.py check --data ../starter", "python -X utf8 tools/test_data.py score --data ../starter --ckpt runs/starter/adapter.pt --sets dev",
            "python -X utf8 tools/test_data.py score --data ../starter --ckpt runs/starter/adapter.pt --sets gate", "```", "",
            "- `check`: file sizes, a source and licence on every row, every recording and photo present, and no training row in a test set.",
            "- `dev`: word problems, calculator reasoning and three tool-choice sets. Use them to compare models.",
            "- `gate`: word problems and reasoning. Run them once, on the model you have already chosen; never choose or train on them.",
            "- The pass mark is 90%. Our phone model v17 passes calculator reasoning (99.1%) and the v16 tool-choice set (93.6%), and fails word problems (44.4% on dev).",
            "- `starter/` holds these sets complete, so the scores are the same as with `data/`. Add `--limit 20` for a quick look.", "",
            "## 3. The full training", "", "```", "cd ..", "hf download toonist/AnuLM-data --repo-type dataset --local-dir .", "cd code",
            "python -X utf8 tools/pack_media.py unpack --data ../data --delete", "python -X utf8 tools/test_data.py check --data ../data",
            "python -X utf8 tools/reproduce.py --data ../data --out runs/full --size full", "```", "",
            "About 8 days on an RTX 5070 Ti. `--delete` removes each tar once it is unpacked.", "",
            "## What is not here", "", f"- {left}: every user accepts the Kathbath terms on Hugging Face (below)." if left else "- Nothing was left out.",
            "- The text of NCERT and state board books: all rights reserved, never used as training data.", "- Any set whose licence forbids sharing or commercial use.", "",
            "Open Images photos are CC BY 2.0: the author and address of each one is in `data/credits/`. CC BY-SA rows stay CC BY-SA in any copy.", "", NO_KATHBATH]
    if not a.media:
        head.insert(-2, f"The {s['media_files']:,} recordings and photos are not in this copy; without them only the text stages can run.")
    (out / "README.md").write_text("\n".join(head) + "\n" + words.split("\n", 2)[2], encoding="utf-8")
    sums = {f.relative_to(out).as_posix(): dict(zip(("sha256", "partial"), R.sha(f)), bytes=f.stat().st_size)
            for f in sorted(out.rglob("*")) if f.is_file() and "media" not in f.relative_to(out).parts[:2] and f.name != "media_index.json" and "code" != f.relative_to(out).parts[0] and f.name != "CHECKSUMS.json"}
    json.dump({"commit": commit, "files": sums}, open(out / "CHECKSUMS.json", "w", encoding="utf-8"), indent=1)
    print(f"{out}: {len(sums)} data files, {sum(x['bytes'] for x in sums.values()) / 1e9:.1f} GB; rows removed {removed}; media {'in' if a.media else 'left out'}: {len(media)} files, {s['media_bytes'] / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
