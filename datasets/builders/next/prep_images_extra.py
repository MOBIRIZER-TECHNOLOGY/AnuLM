"""More caption / VQA data into data/next/, reusing omni_images.py's helpers and rules
without writing anything under data/omni or data/omni_img.

  python -I prep_images_extra.py C:/workspace/AnuLM ln 60000     # + N new Localized Narratives photos
  python -I prep_images_extra.py C:/workspace/AnuLM vizwiz       # after data/raw/vizwiz__vqa/*.zip finish

ln:     one narrative per CC BY 2.0 Open Images photo (Open Images' own licence list), not one of
        the ~40k already in data/omni/_ln.jsonl, not a TextVQA val photo (VQA eval set). Photos to
        data/next/omni_img/open_images/, authors to data/next/ATTRIBUTION_open_images_extra.csv,
        manifest data/next/caption_ln_extra.jsonl (image paths relative to data/next).
vizwiz: train -> data/next/vqa_vizwiz_train.jsonl, val -> data/next/vqa_vizwiz_val.jsonl (held out).
"""
import csv, json, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
from anulm.multimodal import omni_images as oi  # repo code; only helpers and constants are used

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DATA = ROOT / "data"
NEXT = DATA / "next"
IMG = NEXT / "omni_img"
RAW_LN = DATA / "raw" / "google__localized-narratives"
OLD_RAW = DATA / "omni_img" / "raw"          # read-only reuse of files omni_images already fetched


def rel(p: Path) -> str:
    return p.relative_to(NEXT).as_posix()


def write(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return len(rows)


def ln(n_new: int):
    used = {Path(json.loads(l)["image"]).stem for l in open(DATA / "omni" / "_ln.jsonl", encoding="utf-8")}
    tv_val = {r["image_id"] for r in json.load(open(OLD_RAW / "textvqa_val.json", encoding="utf-8"))["data"]}
    lic = {}
    with open(OLD_RAW / "train-images-boxable-with-rotation.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            lic[r["ImageID"]] = (r["License"], r["Author"], r["OriginalLandingURL"])
    caps, skipped = {}, {"already_used": 0, "textvqa_val": 0, "not_cc_by_2": 0, "short": 0}
    for shard in range(10):
        if len(caps) >= n_new:
            break
        path = OLD_RAW / "ln_train_0.jsonl" if shard == 0 else oi.get(oi.LN_URL.format(shard), RAW_LN / f"ln_train_{shard}.jsonl")
        print(f"reading shard {shard}: {path}", flush=True)
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                iid = r["image_id"]
                if iid in caps:
                    continue
                if iid in used:
                    skipped["already_used"] += 1; continue
                if iid in tv_val:
                    skipped["textvqa_val"] += 1; continue
                if lic.get(iid, ("",))[0] != oi.CC_BY_2:
                    skipped["not_cc_by_2"] += 1; continue
                c = oi.tidy_narrative(r["caption"])
                if len(c.split()) < 5:
                    skipped["short"] += 1; continue
                caps[iid] = c
                if len(caps) >= n_new:
                    break
    print(f"captions selected {len(caps)}; skipped {skipped}", flush=True)
    dest = IMG / "open_images"
    dest.mkdir(parents=True, exist_ok=True)

    def one(iid):
        try:
            oi.get(oi.OI_IMAGE.format(iid), dest / f"{iid}.jpg", quiet=True)
            return iid
        except Exception:
            return None
    ids, ok, t0 = sorted(caps), [], time.time()
    with ThreadPoolExecutor(32) as ex:
        for i, r in enumerate(ex.map(one, ids)):
            if r:
                ok.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  open images: {i+1}/{len(ids)}  {(i+1)/(time.time()-t0):.0f} img/s", flush=True)
    with open(NEXT / "ATTRIBUTION_open_images_extra.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "license", "author", "url"])
        for iid in ok:
            w.writerow([iid, *lic[iid]])
    rows = [{"image": rel(dest / f"{iid}.jpg"), "text": caps[iid], "source": "localized_narratives"} for iid in ok]
    print(f"caption_ln_extra: {write(NEXT / 'caption_ln_extra.jsonl', rows)} rows "
          f"({len(ids) - len(ok)} photos failed to download)", flush=True)
    json.dump({"selected": len(caps), "downloaded": len(ok), "skipped": skipped},
              open(NEXT / "caption_ln_extra.stats.json", "w"), indent=1)


def vizwiz():
    raw = DATA / "raw" / "vizwiz__vqa"
    ann = raw / "Annotations.zip"
    stats = {}
    for split in ("train", "val"):
        dest = IMG / "vizwiz" / split
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(raw / f"{split}.zip") as zf:
            for n in zf.namelist():
                if n.endswith(".jpg"):
                    out = dest / Path(n).name          # basename only: nothing lands outside dest
                    if not out.exists():
                        out.write_bytes(zf.read(n))
        with zipfile.ZipFile(ann) as zf:
            js = json.loads(zf.read(f"{split}.json"))
        rows = []
        for r in js:
            p = dest / r["image"]
            answers = [a["answer"] for a in r.get("answers", [])]
            if p.exists() and answers:
                rows.append({"image": rel(p), "question": r["question"], "text": oi.majority(answers),
                             "answers": answers, "answerable": r.get("answerable"), "source": "vizwiz"})
        name = "vqa_vizwiz_train.jsonl" if split == "train" else "vqa_vizwiz_val.jsonl"
        stats[split] = write(NEXT / name, rows)
        print(f"{name}: {stats[split]} rows", flush=True)
    json.dump(stats, open(NEXT / "vqa_vizwiz.stats.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[2] == "ln":
        ln(int(sys.argv[3]))
    else:
        vizwiz()
