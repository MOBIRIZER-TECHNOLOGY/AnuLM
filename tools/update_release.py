"""Put a few new or rebuilt text sets into the clean data folder, the starter and the release package, without building them all again.

    python -X utf8 tools/build_data_root.py --root <trial> --only <names> --no-media
    python -X utf8 tools/update_release.py --sets <trial> --note "..."          changes the folders on this disk only
    python -X utf8 tools/update_release.py --sets <trial> --upload toonist/AnuLM-data    one commit; only with the owner's yes

Only sets without recordings or photos. code/ and every other file stay as they are. Files are replaced, never written in place,
because the folders share them as hard links.
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_data_root as B          # noqa: E402
import data_registry as R            # noqa: E402

UP = ROOT.parent
DATA, STARTER, REL = UP / "AnuLM-data", UP / "AnuLM-starter", UP / "AnuLM-release"


def put(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def write(dst: Path, text: str):
    tmp = dst.with_name(dst.name + ".new")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, dst)


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8", newline="\n")] if p.exists() else []


def merge(folder: Path, items: list[dict]) -> dict:
    """DATASETS.json with these entries, in the registry's order."""
    s = json.load(open(folder / "DATASETS.json", encoding="utf-8"))
    by = {d["name"]: d for d in s["datasets"]} | {d["name"]: d for d in items}
    order = {d["name"]: n for n, d in enumerate(R.registry())}
    s["datasets"] = sorted(by.values(), key=lambda d: order.get(d["name"], 10 ** 6))
    tot = collections.Counter()
    for d in s["datasets"]:
        tot[d["stage"]] += d.get("tokens") or 0
    s["tokens_by_stage"] = dict(tot)
    s["bytes"] = sum(d.get("bytes", 0) for d in s["datasets"]) + (s["media_bytes"] if s.get("media_included", True) else 0)
    write(folder / "DATASETS.json", json.dumps(s, ensure_ascii=False, indent=1))
    return s


def starter_item(d: dict, trial: Path, count) -> dict:
    rows = read(trial / d["path"])
    if len(rows) > 2000:                                # as tools/build_starter.py
        rows = [rows[i] for i in sorted(random.Random(0).sample(range(len(rows)), 2000))]
    tmp = trial / "starter" / d["path"]
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(map(B.dump, rows))
    put(tmp, STARTER / d["path"]); put(tmp, REL / "starter" / d["path"])
    x = {k: d.get(k) for k in ("name", "stage", "licence", "source", "builder", "path")} | {"rows_in_full_set": d["rows"], "rows": len(rows)}
    x.update(tokens=count([m["content"] for r in rows for m in r["messages"] if m["content"]]), row_licences=dict(collections.Counter(r["license"] for r in rows)),
             languages=dict(collections.Counter(str(r["language"]) for r in rows)), bytes=tmp.stat().st_size)
    x["sha256"], x["partial_hash"] = R.sha(tmp)
    return x


def local(trial: Path, items: list[dict], note: str):
    licences = collections.Counter()
    for d in items:
        for sign, rows in ((-1, read(REL / "data" / d["path"])), (1, read(trial / d["path"]))):
            assert not any(r.get("media") or "(gated)" in r["source"] for r in rows), d["name"]
            for r in rows:
                licences[r["license"].replace("|", "/"), r["source"]] += sign
    old_words, old_gb = (REL / "data/README.md").read_text(encoding="utf-8"), json.load(open(REL / "data/DATASETS.json", encoding="utf-8"))["bytes"] / 1e9
    for folder in (DATA, REL / "data"):
        for d in items:
            put(trial / d["path"], folder / d["path"])
        s = merge(folder, items)
        (folder / "README.md").unlink()                 # a link in one folder must not change the other
        B.readme(folder)

    small = [starter_item(d, trial, B.counter()) for d in items if d["stage"] != "test"]
    for folder in (STARTER, REL / "starter"):
        merge(folder, small)
        L = (folder / "README.md").read_text(encoding="utf-8").split("\n")
        line = {x["name"]: f"| {x['name']} | {x['rows']:,} | {x['rows_in_full_set']:,} | {B.big(x['tokens'])} | {'; '.join(x['row_licences']).replace('|', '/')} |" for x in small}
        last = max(i for i, l in enumerate(L) if re.match(r"\| \w+ \| [\d,]+ \| [\d,]+ \|", l))
        for n, l in line.items():
            at = next((i for i, o in enumerate(L) if o.startswith(f"| {n} |")), None)
            if at is None:
                L.insert(last + 1, l); last += 1
            else:
                L[at] = l
        write(folder / "README.md", "\n".join(L))

    T = (REL / "LICENSES.md").read_text(encoding="utf-8").split("\n")
    for (lic, src), n in licences.items():
        at = [i for i, l in enumerate(T) if l.startswith(f"| {lic} | {src} | ")]
        assert len(at) == 1, (lic, src)
        T[at[0]] = f"| {lic} | {src} | {int(T[at[0]].split('|')[3].replace(',', '')) + n:,} |"
    write(REL / "LICENSES.md", "\n".join(T))

    page, tail = (REL / "README.md").read_text(encoding="utf-8"), old_words.split("\n", 2)[2]
    assert page.count(tail) == 1
    head = page[:page.index(tail)].replace(f"{old_gb:.1f} GB", f"{s['bytes'] / 1e9:.1f} GB")
    if note:
        k = "\n## 1. Try it small\n"
        assert head.count(k) == 1
        head = head.replace(k, f"\n{note}\n{k}")
    write(REL / "README.md", head + (REL / "data/README.md").read_text(encoding="utf-8").split("\n", 2)[2])

    c = json.load(open(REL / "CHECKSUMS.json", encoding="utf-8"))
    for f in changed(items):
        if f != "CHECKSUMS.json":
            p = REL / f
            c["files"][f] = dict(zip(("sha256", "partial"), R.sha(p)), bytes=p.stat().st_size)
    c["files"] = dict(sorted(c["files"].items()))
    write(REL / "CHECKSUMS.json", json.dumps(c, indent=1))

    by, L = {d["name"]: d for d in items}, R.REG.read_text(encoding="utf-8").split("\n")       # as build_data_root.py does
    for n, l in enumerate(L):
        if l.strip().startswith('{"name"') and (e := json.loads(l.strip().rstrip(",")))["name"] in by:
            e["clean"] = {k: by[e["name"]][k] for k in ("path", "rows", "tokens", "sha256", "partial_hash") if by[e["name"]].get(k) not in (None, False)}
            L[n] = "    " + json.dumps(e, ensure_ascii=False) + ("," if l.rstrip().endswith(",") else "")
    json.loads("\n".join(L))
    write(R.REG, "\n".join(L))
    print(f"{len(changed(items))} release files changed; data {s['bytes'] / 1e9:.3f} GB")


def changed(items: list[dict]) -> list[str]:
    return ["data/" + d["path"] for d in items] + ["starter/" + d["path"] for d in items if d["stage"] != "test"] + [
        f"{k}/{f}" for k in ("data", "starter") for f in ("DATASETS.json", "README.md")] + ["LICENSES.md", "README.md", "CHECKSUMS.json"]


def upload(repo: str, items: list[dict], message: str):
    from huggingface_hub import CommitOperationAdd, HfApi
    api, c = HfApi(), json.load(open(REL / "CHECKSUMS.json", encoding="utf-8"))["files"]
    for f in changed(items):
        assert f == "CHECKSUMS.json" or R.sha(REL / f)[0] == c[f]["sha256"], f
    before = api.dataset_info(repo).sha
    r = api.create_commit(repo, [CommitOperationAdd(f, str(REL / f)) for f in changed(items)], commit_message=message, repo_type="dataset", parent_commit=before)
    print("before", before, "now", r.oid, r.commit_url)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", required=True); ap.add_argument("--note", default=""); ap.add_argument("--upload", metavar="REPO")
    ap.add_argument("--message", default="Update text sets")
    a = ap.parse_args()
    items = json.load(open(Path(a.sets) / "ONLY.json", encoding="utf-8"))
    assert items and not any(d.get("missing") or not d["path"].endswith(".jsonl") for d in items)
    upload(a.upload, items, a.message) if a.upload else local(Path(a.sets), items, a.note)


if __name__ == "__main__":
    main()
