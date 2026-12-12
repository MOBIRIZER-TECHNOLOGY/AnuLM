"""The dataset registry: what AnuLM is trained and tested on, checked and cleaned.

datasets/registry.json lists every dataset with its stage (pretrain, tokenizer, sft, post,
multimodal, test), builder script, source and licence. This tool:

  manifest            rows, bytes, sha256 and date of every registered file
                      -> datasets/MANIFEST.json and datasets/MANIFEST.md (both in git)
  check               leaks: training rows whose question (or image, or audio clip) is also in a
                      test set, and duplicates inside each training file. Exit 1 if any leak.
  clean --version v1  deduplicated, decontaminated copies of every jsonl training set
                      -> data/clean/<version>/<stage>/<name>.jsonl, a manifest of the copies
                      (datasets/clean_<version>.json) and a line in datasets/CHANGELOG.md

Originals are only read, never changed, so a training run reading them is not disturbed.
Text is compared after normalising: lower case, Devanagari digits to ASCII, nukta dropped,
punctuation and spaces collapsed, and the fixed task prefixes ("फ़ोन टूल कॉल:", "Which banking
intent is this?") removed. Files over 2 GB, and folders, get a partial hash (size, first and
last 64 MB), marked as such.

    python tools/data_registry.py manifest
    python tools/data_registry.py check
    python tools/data_registry.py clean --version v1
"""
import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "datasets" / "registry.json"
BIG = 2 << 30
CHUNK = 64 << 20
PREFIX = re.compile(r"^\s*(फ़ोन टूल कॉल:|फोन टूल कॉल:|which banking intent is this\?|यह किस काम का आदेश है\?)\s*", re.I)
DEV = str.maketrans("०१२३४५६७८९", "0123456789")


def norm(s: str) -> str:
    s = PREFIX.sub("", str(s)).split("\nनतीजा")[0]          # multi-step: the message, not the result lines
    s = s.lower().translate(DEV).replace("़", "")
    s = re.sub(r"[^\wऀ-ॿ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def text_of(r: dict) -> str:
    for k in ("message", "question", "q", "prompt", "instruction", "input", "prefix", "text"):
        if isinstance(r.get(k), str) and r[k].strip():
            return r[k]
    return ""


def keys_of(r: dict) -> list[str]:
    """What makes a row the same item as a test row: its text, and its image or audio file."""
    out = []
    t = text_of(r)
    if t and not r.get("image") and not r.get("audio"):
        out.append("t:" + norm(t))
    if r.get("image"):
        out.append("i:" + Path(str(r["image"]).replace("\\", "/")).name + "|" + norm(r.get("question", "")))
    if r.get("audio"):
        out.append("a:" + Path(str(r["audio"]).replace("\\", "/")).name + f"|{r.get('offset', '')}")
    return out


def row_key(r: dict) -> str:
    """Duplicate key inside one file: the whole row's content, normalised."""
    return "|".join(keys_of(r)) + "|" + norm(r.get("answer", r.get("text", "")) if not r.get("audio") else "")


def rows(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield {"_broken": line[:80]}


def sha(path: Path) -> tuple[str, bool]:
    h = hashlib.sha256()
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                h.update(f"{p.relative_to(path)}|{p.stat().st_size}\n".encode())
        return h.hexdigest(), True
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size <= BIG:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
            return h.hexdigest(), False
        h.update(str(size).encode()); h.update(f.read(CHUNK)); f.seek(size - CHUNK); h.update(f.read(CHUNK))
    return h.hexdigest(), True


def lang_of(t: str) -> str:
    if re.search(r"[ऀ-ॿ]", t):
        return "hi"
    if re.search(r"\b(hai|hain|karo|kya|mein|ko|ka|ki|se|aur|nahi|kitne|kaun|baje)\b", t.lower()):
        return "hinglish"
    return "en"


def registry() -> list[dict]:
    return json.load(open(REG, encoding="utf-8"))["datasets"]


def describe(d: dict) -> dict:
    p = ROOT / d["path"]
    out = {k: d.get(k) for k in ("name", "path", "stage", "format", "builder", "source", "licence")}
    if not p.exists():
        return {**out, "missing": True}
    st = p.stat()
    digest, partial = sha(p)
    out.update(bytes=sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) if p.is_dir() else st.st_size,
               sha256=digest, partial_hash=partial,
               modified=dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"))
    if p.suffix == ".jsonl":
        langs, n, broken = Counter(), 0, 0
        for r in rows(p):
            n += 1
            broken += "_broken" in r
            langs[r.get("lang") or lang_of(text_of(r))] += 1
        out.update(rows=n, broken_rows=broken, langs=dict(langs.most_common()))
    elif p.is_dir() and (p / "meta.json").exists():
        m = json.load(open(p / "meta.json", encoding="utf-8"))
        out.update(train_tokens=m.get("train_tokens"), val_tokens=m.get("val_tokens"), tokenizer=m.get("tokenizer"))
    return out


def manifest(_):
    items = [describe(d) for d in registry()]
    (ROOT / "datasets" / "MANIFEST.json").write_text(json.dumps({"made": dt.datetime.now().isoformat(timespec="seconds"),
                                                                 "datasets": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Dataset manifest", "", "Made by `python tools/data_registry.py manifest`. A hash marked * covers size, first and last 64 MB only.", "",
             "| stage | name | rows / tokens | size | sha256 (first 12) | date | languages |", "|---|---|---|---|---|---|---|"]
    for i in sorted(items, key=lambda x: (x["stage"], x["name"])):
        if i.get("missing"):
            lines.append(f"| {i['stage']} | {i['name']} | **missing** | | | | |"); continue
        n = i.get("rows") or (f"{i['train_tokens']/1e9:.2f}B tok" if i.get("train_tokens") else "")
        lines.append(f"| {i['stage']} | {i['name']} | {n} | {i['bytes']/1e6:,.1f} MB | {i['sha256'][:12]}{'*' if i['partial_hash'] else ''} | "
                     f"{i['modified'][:10]} | {', '.join(f'{k} {v}' for k, v in (i.get('langs') or {}).items())} |")
    (ROOT / "datasets" / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def test_keys() -> dict[str, str]:
    seen = {}
    for d in registry():
        p = ROOT / d["path"]
        if d["stage"] == "test" and p.suffix == ".jsonl" and p.exists():
            for r in rows(p):
                for k in keys_of(r):
                    if len(k) > 4:
                        seen.setdefault(k, d["name"])
    return seen


def scan(d: dict, tests: dict):
    """(kept rows, duplicates, leaks by test set, broken rows) for one training file."""
    kept, seen, dup, broken, leaks = [], set(), 0, 0, Counter()
    drop = re.compile(d["drop"], re.I) if d.get("drop") else None
    for r in rows(ROOT / d["path"]):
        if "_broken" in r:
            broken += 1; continue
        if drop and drop.search(str(r.get("answer", ""))):
            leaks["filtered: " + d["drop_why"]] += 1; continue
        hit = next((tests[k] for k in keys_of(r) if k in tests), None)
        if hit:
            leaks[hit] += 1; continue
        k = row_key(r)
        if k in seen:
            dup += 1; continue
        seen.add(k)
        kept.append(r)
    return kept, dup, leaks, broken


def trainable():
    for d in registry():
        p = ROOT / d["path"]
        if d["stage"] in ("sft", "post", "multimodal") and p.suffix == ".jsonl" and p.exists():
            yield d


def check(_):
    tests, bad = test_keys(), 0
    print(f"{len(tests)} test keys from {sum(d['stage'] == 'test' for d in registry())} test sets\n")
    print("| dataset | rows | duplicates | leaks into tests | broken |\n|---|---|---|---|---|")
    for d in trainable():
        kept, dup, leaks, broken = scan(d, tests)
        n = len(kept) + dup + sum(leaks.values()) + broken
        bad += sum(leaks.values())
        print(f"| {d['name']} | {n} | {dup} | {sum(leaks.values())} {dict(leaks) if leaks else ''} | {broken} |", flush=True)
    sys.exit(1 if bad else 0)


def clean(a):
    tests = test_keys()
    out_root = ROOT / "data" / "clean" / a.version
    items = []
    for d in trainable():
        kept, dup, leaks, broken = scan(d, tests)
        out = out_root / d["stage"] / f"{d['name']}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        items.append({"name": d["name"], "stage": d["stage"], "from": d["path"], "from_sha256": sha(ROOT / d["path"])[0],
                      "path": str(out.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(out)[0], "rows": len(kept),
                      "dropped": {"duplicate": dup, "leak": dict(leaks), "broken": broken}})
        print(f"{d['name']:24} kept {len(kept):7d}  dup {dup:6d}  leak {sum(leaks.values()):5d}  broken {broken}", flush=True)
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    (ROOT / "datasets" / f"clean_{a.version}.json").write_text(
        json.dumps({"version": a.version, "made": stamp, "tool": "tools/data_registry.py clean", "sets": items},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    log = ROOT / "datasets" / "CHANGELOG.md"
    total = sum(i["rows"] for i in items)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"- {stamp[:16]} clean {a.version}: {len(items)} sets, {total:,} rows kept; "
                f"{sum(i['dropped']['duplicate'] for i in items):,} duplicates and "
                f"{sum(sum(i['dropped']['leak'].values()) for i in items):,} test leaks or filtered rows dropped. {a.note}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest"); sub.add_parser("check")
    c = sub.add_parser("clean"); c.add_argument("--version", required=True); c.add_argument("--note", default="")
    a = ap.parse_args()
    {"manifest": manifest, "check": check, "clean": clean}[a.cmd](a)


if __name__ == "__main__":
    main()
