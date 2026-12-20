"""Download open school datasets exactly as published, into C:/workspace/AnuLM-raw/school (outside git), with a manifest.

Raw only: nothing here is cleaned, reviewed or used for training yet. `use` says what each set may later be used for.

    python -X utf8 edtech/fetch_raw_school.py
"""
import fnmatch
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

OUT = Path("C:/workspace/AnuLM-raw/school")
MANIFEST = Path(__file__).with_name("raw_school_manifest.json")
LIMIT = 1.5e9
# repo, files, language, subject, use, note
SETS = [
    ("taleemsquare/k12-math-practice-questions", ["*"], "en", "maths KG-12", "candidate", "made by a program, with worked answers"),
    ("taleemsquare/k12-reading-comprehension-passages", ["*"], "en", "reading", "candidate", ""),
    ("taleemsquare/k12-math-curriculum-map", ["*"], "en", "maths topics", "candidate", ""),
    ("ChilleD/SVAMP", ["*"], "en", "maths word problems", "candidate", "test split: scoring only"),
    ("MU-NLPC/Calc-mawps", ["*"], "en", "maths word problems", "candidate", "test split: scoring only"),
    ("deepmind/aqua_rat", ["*"], "en", "maths, about Class 9 and up", "candidate", "test split: scoring only"),
    ("allenai/ai2_arc", ["*"], "en", "school science", "candidate", "share-alike; test split: scoring only"),
    ("allenai/qasc", ["*"], "en", "school science", "candidate", "test split: scoring only"),
    ("allenai/quartz", ["*"], "en", "science reasoning", "candidate", "test split: scoring only"),
    ("allenai/ropes", ["*"], "en", "science reading", "candidate", "passages come from textbooks: check their origin before use"),
    ("tau/commonsense_qa", ["*"], "en", "general knowledge", "candidate", "test split: scoring only"),
    ("google/boolq", ["*"], "en", "reading, yes/no", "candidate", "share-alike"),
    ("rajpurkar/squad_v2", ["*"], "en", "reading", "candidate", "share-alike"),
    ("l3cube-pune/indic-squad", ["Hindi/*", "hindi/*", "README.md"], "hi", "reading", "candidate", "machine translation of SQuAD, so credit SQuAD and share alike"),
    ("sarvamai/boolq-indic", ["*"], "hi and 9 others", "reading, yes/no", "candidate", "machine translation of BoolQ; share-alike"),
    ("ai4bharat/IndicQA", ["*indicqa.hi.json", "README.md"], "hi", "reading", "eval_only", "a benchmark"),
    ("google/xquad", ["xquad.hi/*", "xquad.en/*", "README.md"], "hi, en", "reading", "eval_only", "a benchmark"),
    ("facebook/belebele", ["data/hin_Deva.jsonl", "data/eng_Latn.jsonl", "README.md"], "hi, en", "reading", "eval_only", "a benchmark"),
]


def rows(p: Path):
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(p).metadata.num_rows
    if p.suffix == ".jsonl":
        return sum(bool(x.strip()) for x in open(p, encoding="utf-8"))
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        d = d.get("data", d) if isinstance(d, dict) else d
        if isinstance(d, list) and d and isinstance(d[0], dict) and "paragraphs" in d[0]:
            return sum(len(q["qas"]) for a in d for q in a["paragraphs"])
        return len(d) if isinstance(d, list) else None
    return None


def main():
    api, out, total = HfApi(), [], 0
    for repo, pats, lang, subject, use, note in SETS:
        try:
            i = api.dataset_info(repo, files_metadata=True)
            want = {s.rfilename: s for s in i.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in pats)}
            size = sum(s.size or 0 for s in want.values())
            lic = (i.card_data or {}).get("license")
            if i.gated or not lic or total + size > LIMIT:
                print("SKIPPED", repo, "gated", i.gated, "licence", lic, "MB", size / 1e6, flush=True)
                continue
            d = OUT / repo.replace("/", "__")
            snapshot_download(repo, repo_type="dataset", revision=i.sha, allow_patterns=pats, local_dir=d)
            files = []
            for f, s in sorted(want.items()):
                p = d / f
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                assert p.stat().st_size == s.size and (not s.lfs or s.lfs.sha256 == h), f
                files.append({"file": f, "bytes": s.size, "sha256": h, "rows": rows(p)})
        except Exception as e:  # noqa: BLE001 - one bad set must not stop the rest
            print("FAILED", repo, type(e).__name__, str(e)[:200], flush=True)
            continue
        total += size
        out.append({"id": repo, "url": f"https://huggingface.co/datasets/{repo}", "revision": i.sha, "licence_tag": lic, "language": lang, "subject": subject, "use": use,
                    "note": note, "bytes": size, "rows_all_files": sum(x["rows"] or 0 for x in files), "files": files})
        print(f"{repo} | {lic} | {size / 1e6:.1f} MB | {out[-1]['rows_all_files']} rows", flush=True)
    s = json.dumps({"fetched": "2026-12-20", "status": "raw, not cleaned, not reviewed, not used in training", "total_bytes": total, "sets": out}, ensure_ascii=False, indent=1)
    MANIFEST.write_text(s + "\n", encoding="utf-8", newline="\n")
    (OUT / "MANIFEST.json").write_text(s + "\n", encoding="utf-8", newline="\n")
    print("TOTAL MB", total / 1e6, "sets", len(out))


if __name__ == "__main__":
    main()
