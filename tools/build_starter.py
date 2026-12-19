"""The small starter data folder: a slice of every dataset, so the whole training chain can be tried before the 139.8 GB download.

    python -X utf8 tools/build_starter.py [--data ../AnuLM-data] [--out ../AnuLM-starter] [--rows 2000] [--media 400]
    python -X utf8 tools/reproduce.py --data ../AnuLM-starter --out runs/starter --size small

Same layout and row format as the full folder (tools/build_data_root.py), made on this disk only; uploads nothing.
- 2_pretrain: 20M training and 1M validation tokens in the full corpus's language shares, as readable text and as token ids.
  Every document keeps its source and licence (Python: the repository and file).
- text sets: up to --rows random rows each; speech and image sets: up to --media rows with their recordings and photos.
- 6_tests: the held-out, dev and gate sets that tools/reproduce.py and tools/test_data.py read, complete. Never train on them.
- Left out, as in the public package: gated recordings (Kathbath) and photos without an author credit.
"""
import argparse
import collections
import compression.zstd as zstd
import csv
import datetime as dt
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_data_root as B          # noqa: E402
import data_registry as R            # noqa: E402
from build_release import CREDITS, NO_KATHBATH, release_filter   # noqa: E402

TESTS = ("chat_heldout", "reading_heldout", "toolcall_validation", "calc_v12_validation", "toolchoice_v17_validation", "tutor_v14_validation", "reasoning_test", "wordgate_v1_gate_test",
         "wordgate_v1_dev", "calc_v12_scoring", "toolchoice_v16_validation", "toolchoice_v18_validation")
TRAIN, VAL = 20_000_000, 1_000_000


def corpus(src: Path, dst: Path) -> dict:
    """Whole documents from evenly spaced text shards, per language, until its share of the tokens is reached."""
    from tokenizers import Tokenizer
    fast = Tokenizer.from_file(str(B.MAIN / "release/AnuLM-Base-400M/tokenizer.json"))
    meta = json.load(open(src / "tokens/meta.json", encoding="utf-8"))
    (dst / "text").mkdir(parents=True); (dst / "tokens").mkdir()
    out = {k: meta[k] for k in ("format", "vocab_size", "eos_id", "tokenizer", "bytes_per_token")} | {"train": "train.u16", "val": "val.u16", "sources": {}}
    licences, total_docs = collections.Counter(), 0
    for split, want in (("train", TRAIN), ("val", VAL)):
        whole, n_split = sum(s[f"{split}_tokens"] for s in meta["sources"].values()), 0
        ids_out, docs = [], []
        for lang, s in meta["sources"].items():
            shards = sorted((src / "text").glob(f"{split}-{lang}-*.jsonl.zst"))
            shards = shards[::max(1, len(shards) // 4)][:4]
            got, budget = 0, want * s[f"{split}_tokens"] / whole
            for f in shards:
                here = 0
                with zstd.open(f, "rt", encoding="utf-8") as z:
                    while here < budget / len(shards):
                        lines = [line for _, line in zip(range(200), z)]
                        if not lines:
                            break
                        rows = [json.loads(x) for x in lines]
                        for line, r, e in zip(lines, rows, fast.encode_batch([r["text"] for r in rows], add_special_tokens=False)):
                            docs.append(line); ids_out.append(np.array([*e.ids, meta["eos_id"]], dtype=np.uint16))
                            licences[r["license"]] += 1
                            here += len(e.ids) + 1
                            if here >= budget / len(shards):
                                break
                got += here
            out["sources"].setdefault(lang, {})[f"{split}_tokens"] = got
            n_split += got
        order = list(range(len(docs)))
        random.Random(0).shuffle(order)                 # the languages mixed, as a small run reads only part of the file
        np.concatenate([ids_out[i] for i in order]).tofile(dst / f"tokens/{split}.u16")
        with zstd.open(dst / f"text/{split}.jsonl.zst", "wt", encoding="utf-8", newline="\n", level=10) as z:
            z.writelines(docs[i] for i in order)
        out[f"{split}_tokens"] = n_split
        total_docs += len(docs)
    json.dump(out, open(dst / "tokens/meta.json", "w", encoding="utf-8"), indent=1)
    return {"rows": total_docs, "tokens": out["train_tokens"], "val_tokens": out["val_tokens"], "sources": out["sources"], "row_licences": dict(licences)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT.parent / "AnuLM-data")); ap.add_argument("--out", default=str(ROOT.parent / "AnuLM-starter"))
    ap.add_argument("--rows", type=int, default=2000); ap.add_argument("--media", type=int, default=400)
    a = ap.parse_args()
    src, out = Path(a.data).resolve(), Path(a.out).resolve()
    if out.exists():
        if not (out / "STARTER").exists():
            sys.exit(f"{out} was not made by this tool")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "STARTER").write_text("made by tools/build_starter.py; safe to delete and build again\n", encoding="utf-8")
    allowed, count, media, items = release_filter(), B.counter(), set(), []
    for d in json.load(open(src / "DATASETS.json", encoding="utf-8"))["datasets"]:
        if d.get("missing") or (d["stage"] == "test" and d["name"] not in TESTS) or (d["stage"] == "pretrain" and d["name"] != "corpus_v3"):
            continue
        p, dst = src / d["path"], out / d["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        x = {k: d.get(k) for k in ("name", "stage", "licence", "source", "builder", "path")} | {"rows_in_full_set": d.get("rows")}
        if d["stage"] == "tokenizer":
            shutil.copyfile(p, dst)
        elif d["stage"] == "pretrain":
            x.update(corpus(p, dst))
        else:
            rows = [r for r in (json.loads(line) for line in open(p, encoding="utf-8", newline="\n")) if allowed(r)]
            n = len(rows) if d["stage"] == "test" else a.media if d["stage"] == "multimodal" else a.rows
            if n < len(rows):
                rows = [rows[i] for i in sorted(random.Random(0).sample(range(len(rows)), n))]
            with open(dst, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(map(B.dump, rows))
            media |= {r["media"] for r in rows if r.get("media")}
            x.update(rows=len(rows), tokens=count([m["content"] for r in rows for m in r["messages"] if m["content"]]),
                     row_licences=dict(collections.Counter(r["license"] for r in rows)), languages=dict(collections.Counter(str(r["language"]) for r in rows)))
        x["bytes"] = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) if dst.is_dir() else dst.stat().st_size
        x["sha256"], x["partial_hash"] = R.sha(dst)
        items.append(x)
        print(f"{x['name']:28} {x.get('rows') or 0:>7,} rows {x['bytes'] / 1e6:8.1f} MB", flush=True)
    for m in sorted(media):
        (out / m).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / m, out / m)
    stems = {Path(m).stem for m in media}
    (out / "credits").mkdir()
    for c in CREDITS:                                   # the author and address of every photo that is here
        with open(B.MAIN / "data" / c, encoding="utf-8", newline="") as f, open(out / "credits" / Path(c).name, "w", encoding="utf-8", newline="") as g:
            rd, w = csv.reader(f), csv.writer(g)
            w.writerow(next(rd))
            w.writerows(r for r in rd if r[0] in stems)
    tot = collections.Counter()
    for x in items:
        tot[x["stage"]] += x.get("tokens") or 0
    mb = sum((out / m).stat().st_size for m in media)
    s = {"made": dt.datetime.now().isoformat(timespec="seconds"), "tool": "tools/build_starter.py", "tokens_by_stage": dict(tot), "media_files": len(media), "media_bytes": mb,
         "bytes": sum(x["bytes"] for x in items) + mb, "left_out": {}, "datasets": items}
    json.dump(s, open(out / "DATASETS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    L = ["# AnuLM starter data", "",
         f"A small slice of every AnuLM dataset, **{size / 1e6:,.0f} MB**, to try the whole training chain before downloading the full 139.8 GB.", "",
         "```", "python -X utf8 tools/reproduce.py --data <this folder> --out runs/starter --size small", "```", "",
         "It trains a 42M model in minutes on a GPU (`--device cpu` without one). The scores mean nothing: it shows that the code, the data and your PC work.",
         "The layout and the row format are those of the full folder, so the same command runs on both.", "",
         "| dataset | rows here | rows in the full set | tokens | licence of the rows |", "|---|---|---|---|---|"]
    L += [f"| {x['name']} | {x.get('rows') or 0:,} | {x['rows_in_full_set'] or 0:,} | {B.big(x.get('tokens') or 0)} | {'; '.join(x.get('row_licences') or [str(x['licence'])]).replace('|', '/')} |" for x in items]
    L += ["", f"{len(media):,} recordings and photos ({mb / 1e6:,.0f} MB) are in `media/`. Open Images photos are CC BY 2.0: their authors are in `credits/`.",
          "Every row names its source and licence; a CC BY-SA row stays CC BY-SA in any copy. The sets in `6_tests/` are for scoring only: never train on them.", "", NO_KATHBATH]
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"{out}: {size / 1e6:.0f} MB, {len(items)} datasets, {len(media)} recordings and photos, {s['tokens_by_stage']}")


if __name__ == "__main__":
    main()
