"""One folder with every clean dataset the current AnuLM line is trained and tested on.

    python -X utf8 tools/build_data_root.py [--root C:/workspace/AnuLM-data] [--no-media]

Reads datasets/registry.json and writes, under the root:
  1_tokenizer/  2_pretrain/  3_finetune/  4_posttrain/  5_speech_image/  6_tests/  media/  DATASETS.json  README.md
- Training text is a cleaned COPY: duplicates, broken rows and rows that are also in a test set are dropped
  (tools/data_registry.py scan). The originals are never changed.
- Token files and media are HARD LINKS to the originals: no extra disk space on the same drive, and a real copy when the folder
  is copied elsewhere. Media paths in the lists are relative to the root.
- SKIP below names what is left out and why (older versions inside newer ones, raw sources already built into a corpus).
- Never in the root: NCERT books (data/edtech/private_ncert) and the private tutor tests (data/edtech/eval_private).
Safe to run again: text is rebuilt, existing links are kept. Token counts use the model's own 32k tokenizer.
"""
import argparse
import collections
import datetime as dt
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import data_registry as R            # noqa: E402

STAGE = {"tokenizer": "1_tokenizer", "pretrain": "2_pretrain", "sft": "3_finetune", "post": "4_posttrain", "multimodal": "5_speech_image", "test": "6_tests"}
SKIP = {
    "corpus_v2": "corpus_v3 has the same English and Hindi, with permissively licensed code instead",
    "tok_hi16k_v2": "early Hindi models only", "tok_code32k": "early code models only",
    "chat_v1": "inside chat_v6", "dolly": "inside chat_v6", "multistep": "replaced by multistep_v10", "reasoning": "replaced by calc_v12",
    "toolchoice_v16": "inside toolchoice_v18", "toolchoice_v17": "inside toolchoice_v18",
    "gsm8k_indic_hi_therajasekhar": "raw source of math_hindi_clean", "gsm8k_hindi_bingbangboom": "raw source of math_hindi_clean",
    "orca_math_hindi_genvr": "raw source of math_hindi_clean", "orca_math_200k_microsoft": "raw source of math_orca_en_clean",
}
MEDIA = Path("C:/workspace/AnuLM/data")
TEXT = ("instruction", "passage", "context", "message", "prompt", "question", "q", "input", "prefix", "text", "answer", "output", "target", "completion", "response", "reply")


def link(src: Path, dst: Path):
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:                     # another drive, or the file system has no hard links
            shutil.copy2(src, dst)


def counter():
    """tokens(list of texts) with the fast tokenizer, after checking it gives the project tokenizer's ids."""
    from tokenizers import Tokenizer

    from anulm.hf_tok import load_tokenizer
    fast, own = Tokenizer.from_file("C:/workspace/AnuLM/release/AnuLM-Base-400M/tokenizer.json"), load_tokenizer(ROOT / "data/multi32k.json")
    for t in ["Ravi has 45 mangoes; 18 are sold.", "फ़रीदा ने ७१ अमरूद तोड़े। बाकी कितने?", "Kal subah 6 baje alarm laga do", "def f(x):\n    return x + 1\n"]:
        assert fast.encode(t, add_special_tokens=False).ids == list(own.encode(t)), t
    return lambda ts: sum(len(e.ids) for e in fast.encode_batch(ts, add_special_tokens=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="C:/workspace/AnuLM-data")
    ap.add_argument("--no-media", action="store_true")
    a = ap.parse_args()
    out, tokens, tests = Path(a.root), counter(), R.test_keys()
    items, media = [], {}

    def relative(r: dict, folder: Path) -> dict:
        for k in ("audio", "image"):
            if r.get(k):
                src = Path(r[k])
                if not src.is_absolute():       # some test lists are relative to their own folder
                    src = (folder / src).resolve()
                r = {**r, k: "media/" + src.relative_to(MEDIA).as_posix()}
                media[r[k]] = src
        return r

    for d in R.registry():
        src, name = ROOT / d["path"], d["name"]
        if name in SKIP:
            continue
        item = {"name": name, "stage": d["stage"], "licence": d.get("licence"), "source": d.get("source"), "builder": d.get("builder"), "registry_path": d["path"]}
        items.append(item)
        if not src.exists():
            item["missing"] = True
            continue
        base = out / STAGE[d["stage"]]
        if src.is_dir():
            dst = base / name
            names = ("train.u16", "val.u16", "meta.json", "index.jsonl", "LICENSES.md") if d["stage"] == "pretrain" else None
            for f in (src.rglob("*") if names is None else (src / n for n in names)):
                if f.is_file():
                    link(f, dst / f.relative_to(src))
            if (src / "meta.json").exists():
                m = json.load(open(src / "meta.json", encoding="utf-8"))
                item.update(tokens=m["train_tokens"], val_tokens=m.get("val_tokens"), tokenizer=m.get("tokenizer"))
                size = (src / "train.u16").stat().st_size
                assert size == 2 * m["train_tokens"], (name, size, m["train_tokens"])
        elif src.suffix == ".jsonl":
            train = d["stage"] != "test"
            if train:
                kept, dup, leaks, broken = R.scan(d, tests)
                item["dropped"] = {"duplicates": dup, "also in a test": sum(v for k, v in leaks.items() if not k.startswith("filtered")),
                                   "filtered": sum(v for k, v in leaks.items() if k.startswith("filtered")), "broken": broken}
            else:
                kept = list(R.rows(src))
            kept = [relative(r, src.parent) for r in kept]
            dst = base / f"{name}.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
            os.replace(tmp, dst)
            n = 0
            for i in range(0, len(kept), 20000):
                n += tokens([r[k] for r in kept[i:i + 20000] for k in TEXT if isinstance(r.get(k), str) and r[k]])
            item.update(rows=len(kept), tokens=n)
        else:
            dst = base / f"{name}{src.suffix}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        item["path"] = dst.relative_to(out).as_posix()
        item["bytes"] = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) if dst.is_dir() else dst.stat().st_size
        item["sha256"], item["partial_hash"] = R.sha(dst)
        print(f"{d['stage']:10} {name:34} rows {item.get('rows', ''):>8} tokens {item.get('tokens', 0):>14,} dropped {item.get('dropped', '')}", flush=True)

    if not a.no_media:
        dirs = {(out / k).parent for k in media}
        for p in dirs:
            p.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda kv: link(kv[1], out / kv[0]), media.items(), chunksize=500))
        gone = sum(not (out / k).exists() for k in media)
        assert not gone, f"{gone} media files missing"
    media_bytes = sum(p.stat().st_size for p in media.values())
    tot = collections.Counter()
    for i in items:
        tot[i["stage"]] += i.get("tokens") or 0
    summary = {"made": dt.datetime.now().isoformat(timespec="seconds"), "tool": "tools/build_data_root.py", "tokens_by_stage": dict(tot),
               "media_files": len(media), "media_bytes": media_bytes, "bytes": sum(i.get("bytes", 0) for i in items) + media_bytes, "left_out": SKIP, "datasets": items}
    json.dump(summary, open(out / "DATASETS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    lines = ["# AnuLM clean data", "", f"Made {summary['made'][:16]} by `tools/build_data_root.py`. Details and checksums: `DATASETS.json`.",
             "`*` = checksum covers names and sizes (folders) or the first and last 64 MB (big files).", "Tests (6_tests) are never trained on. Media paths are relative to this folder.", "",
             "| stage | dataset | rows | tokens | size MB | licence |", "|---|---|---|---|---|---|"]
    for i in items:
        lines.append(f"| {i['stage']} | {i['name']}{'*' if i.get('partial_hash') else ''} | {i.get('rows', '')} | {i.get('tokens') or 0:,} | {i.get('bytes', 0) / 1e6:,.1f} | {str(i.get('licence') or '')[:90].replace('|', '/')} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # tokens, rows and checksum go back into the registry, one entry per line as before
    by = {i["name"]: i for i in items}
    L = R.REG.read_text(encoding="utf-8").split("\n")
    for n, l in enumerate(L):
        if l.strip().startswith('{"name"'):
            e = json.loads(l.strip().rstrip(","))
            i = by.get(e["name"])
            if i and not i.get("missing"):
                e["clean"] = {k: i[k] for k in ("path", "rows", "tokens", "val_tokens", "sha256", "partial_hash") if i.get(k) not in (None, False)}
            elif e["name"] in SKIP:
                e["left_out"] = SKIP[e["name"]]
            L[n] = "    " + json.dumps(e, ensure_ascii=False) + ("," if l.rstrip().endswith(",") else "")
    json.loads("\n".join(L))
    R.REG.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("tokens by stage", {k: f"{v:,}" for k, v in tot.items()}, "| media", len(media), f"{media_bytes / 1e9:.1f} GB | all {summary['bytes'] / 1e9:.1f} GB | missing", [i["name"] for i in items if i.get("missing")])


if __name__ == "__main__":
    main()
