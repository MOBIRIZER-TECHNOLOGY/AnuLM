"""Download the recommended reasoning set of docs/REASONING_DATASETS.md (section 1 and its eval-only table).

Approved by Pawan on 2026-12-15 (typed: download the recommended set, ~7.6 GB, OpenMathInstruct-2 left
out for now). Raw files only: nothing here filters, cleans or trains. Every repository is pinned to the
revision it had when this ran; each file's size and sha256 go to data/reasoning/raw/DOWNLOADS.json.

What is taken (the doc's section 5 budget):
- R1 Nemotron Indic hi-Latn-IN: evenly spaced shards up to ~2.0 GB (shards mix sources: filter on
  `_source_config` later; Wiki-Rewrite and Scientific-Coding are to be dropped then)
- R2 Nemotron Indic hi-Deva-IN: evenly spaced shards up to ~2.5 GB, the same later filter
- R3 + R4 Aya collection, `hindi` train split (filter on dataset_name later: Flan CoT, PIQA)
- R5 Nemotron-Personas-India: the first shard of each language (seed only, not training text)
- R6 MetaMathQA (one JSON; GSM types kept later), R7 TinyGSM first two shards, R9 AQuA-RAT raw,
  R10 smoltalk smol-constraints
- Eval-only: sarvamai/gsm8k-indic hi + hi_roman, indic-math-500, IndicIFEval hi/hi_roman,
  IndicIFBench hi/hi_roman, IFEval-Hi, MT-Bench-Hi, IndicCOPA hi, indic-arc-challenge
- Not taken: R8 OpenMathInstruct-2 (held by Pawan), anything gated (no gate is accepted here).

    python -X utf8 -I experiments/reasoning/fetch_reasoning.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "reasoning" / "raw"
GB = 1e9


def spread(files, budget):
    """Evenly spaced shards (by index) until the size budget is reached."""
    files = sorted(files)
    out, total, n = [], 0, len(files)
    if not n:
        return out
    k = 1
    while True:                                   # find a stride whose picks fill about the budget
        picks = files[::k]
        if sum(s for _, s in picks) <= budget * 1.6 or k > n:
            break
        k += 1
    for f, s in picks:
        if total + s > budget:
            continue
        out.append((f, s))
        total += s
    return out


PLAN = [
    # (id, repo, role, selector(files) -> [(path, size)])
    ("R1", "nvidia/Nemotron-Pretraining-Indic-Specialized-v1", "train",
     lambda fs: spread([f for f in fs if f[0].startswith("data/hi-Latn-IN/") and f[0].endswith(".parquet")], 2.0 * GB)),
    ("R2", "nvidia/Nemotron-Pretraining-Indic-Specialized-v1", "train",
     lambda fs: spread([f for f in fs if f[0].startswith("data/hi-Deva-IN/") and f[0].endswith(".parquet")], 2.5 * GB)),
    ("R3R4", "CohereLabs/aya_collection_language_split", "train",
     lambda fs: [f for f in fs if f[0].startswith("hindi/train-")]),
    ("R5", "nvidia/Nemotron-Personas-India", "seed",
     lambda fs: [f for f in fs if f[0].startswith("data/") and "-00000-of-" in f[0]]),
    ("R6", "meta-math/MetaMathQA", "train", lambda fs: [f for f in fs if f[0].endswith(".json")]),
    ("R7", "TinyGSM/TinyGSM", "train",
     lambda fs: [f for f in fs if f[0] in ("data/train-00000-of-00017.parquet", "data/train-00001-of-00017.parquet")]),
    ("R9", "deepmind/aqua_rat", "train+eval", lambda fs: [f for f in fs if f[0].startswith("raw/")]),
    ("R10", "HuggingFaceTB/smoltalk", "train", lambda fs: [f for f in fs if f[0].startswith("data/smol-constraints/")
                                                           and f[0].endswith(".parquet")]),
    ("E1", "sarvamai/gsm8k-indic", "eval", lambda fs: [f for f in fs if f[0].split("/")[0] in ("hi", "hi_roman")]),
    ("E2", "ai4bharat/indic-math-500", "eval", lambda fs: [f for f in fs if f[0].endswith(".parquet")]),
    ("E3", "ai4bharat/IndicIFEval", "eval", lambda fs: [f for f in fs if "/hi-" in f[0] or "/hi_roman-" in f[0]]),
    ("E4", "ai4bharat/IndicIFBench", "eval", lambda fs: [f for f in fs if f[0].startswith(("data/hi/", "data/hi_roman/"))]),
    ("E5", "nvidia/IFEval-Hi", "eval", lambda fs: [f for f in fs if f[0].endswith((".jsonl", ".md"))]),
    ("E6", "nvidia/MT-Bench-Hi", "eval", lambda fs: [f for f in fs if f[0].endswith((".jsonl", ".md", ".json"))]),
    ("E7", "ai4bharat/IndicCOPA", "eval", lambda fs: [f for f in fs if f[0].endswith(".hi.jsonl")]),
    ("E8", "ai4bharat/indic-arc-challenge", "eval", lambda fs: [f for f in fs if f[0].endswith(".parquet")]),
]
README = ("README.md",)          # each repository's card is kept too (licence text as it was)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    RAW.mkdir(parents=True, exist_ok=True)
    out_json = RAW / "DOWNLOADS.json"
    done = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {"files": []}
    have = {(d["repo"], d["path"]) for d in done["files"] if d.get("sha256")}
    infos, todo = {}, []
    for rid, repo, role, sel in PLAN:
        if repo not in infos:
            infos[repo] = api.dataset_info(repo, files_metadata=True)
        info = infos[repo]
        if info.gated:
            print(f"{rid} {repo}: gated, skipped (no gate is accepted here)")
            continue
        fs = [(s.rfilename, s.size or 0) for s in info.siblings]
        pick = sel(fs) + [f for f in fs if f[0] in README]
        for path, size in pick:
            if (repo, path) not in {(r, p) for _, r, _, p, _, _ in todo}:
                todo.append((rid, repo, role, path, size, info.sha))
    total = sum(t[4] for t in todo)
    by = {}
    for t in todo:
        by[t[0]] = by.get(t[0], 0) + t[4]
    print(f"{len(todo)} files, {total / GB:.2f} GB: " + ", ".join(f"{k} {v / GB:.2f}" for k, v in by.items()))
    if a.dry_run:
        return
    for i, (rid, repo, role, path, size, rev) in enumerate(todo, 1):
        if (repo, path) in have:
            continue
        local = RAW / repo.replace("/", "__")
        t0 = time.time()
        for attempt in range(4):
            try:
                p = Path(hf_hub_download(repo, path, repo_type="dataset", revision=rev, local_dir=local))
                break
            except Exception as e:                      # network hiccup: retry, then record the failure
                print(f"  retry {attempt + 1} {repo}/{path}: {type(e).__name__} {str(e)[:120]}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            done["files"].append({"id": rid, "repo": repo, "path": path, "error": "download failed"})
            continue
        rec = {"id": rid, "repo": repo, "role": role, "revision": rev, "path": path,
               "local_path": str(p.relative_to(ROOT)).replace("\\", "/"), "size": p.stat().st_size,
               "sha256": sha256(p), "download_date": str(date.today()),
               "url": f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"}
        if size and rec["size"] != size:
            rec["warning"] = f"size {rec['size']} != hub {size}"
        done["files"].append(rec)
        out_json.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[{i}/{len(todo)}] {rid} {repo}/{path} {rec['size'] / 1e6:.1f} MB {time.time() - t0:.0f}s", flush=True)
    ok = [d for d in done["files"] if d.get("sha256")]
    print(f"done: {len(ok)} files, {sum(d['size'] for d in ok) / GB:.2f} GB; "
          f"failed: {sum(1 for d in done['files'] if d.get('error'))}")


if __name__ == "__main__":
    sys.exit(main())
