"""Check the clean data folder, and score a model on its dev and gate sets.

    python -X utf8 tools/test_data.py check --data ../data                                   # about 2 minutes, no model
    python -X utf8 tools/test_data.py score --data ../data --ckpt runs/small/adapter.pt --sets dev
    python -X utf8 tools/test_data.py score --data ../data --ckpt runs/small/adapter.pt --sets gate

check   sizes match DATASETS.json (--hash: sha256 too), every row has its source, licence and language, every recording and photo
        is there, no gated row, and no training row's text, recording or photo question is also in a test set.
score   dev:  word problems (dev), calculator reasoning (validation), tool choice (the v16, v17 and v18 validation sets).
              Use these to compare models and to choose one.
        gate: word problems (gate test), reasoning test. Run these once, on the model already chosen; never choose a model by them.
        Pass mark of the project: 90% on every set.
--ckpt is a .pt file made by tools/reproduce.py or the training scripts, a released folder, or a Hugging Face model id.
Answers are kept in --out; a rerun goes on where it stopped. --limit N scores only N rows of each set, to see that it works.
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
MATHS, TOOLS = "reasoning", "tool choice"
SETS = {"dev": [("wordgate_v1_dev", MATHS), ("calc_v12_scoring", MATHS), ("toolchoice_v16_validation", TOOLS), ("toolchoice_v17_validation", TOOLS), ("toolchoice_v18_validation", TOOLS)],
        "gate": [("wordgate_v1_gate_test", MATHS), ("reasoning_test", MATHS)]}


def check(a) -> int:
    import data_registry as R

    from anulm.data.standard import from_standard
    data, problems, n = Path(a.data), collections.Counter(), 0
    info = json.load(open(data / "DATASETS.json", encoding="utf-8"))
    packed = not (data / "media").is_dir()
    tests, train = collections.defaultdict(set), []
    for d in info["datasets"]:
        if d.get("missing"):
            continue
        p = data / d["path"]
        if not p.exists():
            problems[f"{d['name']}: not downloaded"] += 1
            continue
        size = sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) if p.is_dir() else p.stat().st_size
        problems[f"{d['name']}: size differs"] += size != d["bytes"]
        if a.hash:
            problems[f"{d['name']}: checksum differs"] += R.sha(p)[0] != d["sha256"]
        if p.suffix != ".jsonl":
            continue
        for line in open(p, encoding="utf-8", newline="\n"):
            r = json.loads(line)
            n += 1
            problems[f"{d['name']}: source, licence or language missing"] += not (r.get("source") and r.get("license") and r.get("language"))
            problems[f"{d['name']}: gated row"] += "(gated)" in str(r.get("source"))
            if r.get("media") and not packed:
                problems[f"{d['name']}: recording or photo missing"] += not (data / r["media"]).exists()
            for k in R.keys_of(from_standard(r)):
                if d["stage"] == "test":
                    tests[k].add(d["name"])
                else:
                    train.append((k, d["name"]))
    for k, name in train:
        if k in tests:
            problems[f"{name}: row also in {', '.join(sorted(tests[k]))}"] += 1
    bad = {k: v for k, v in problems.items() if v}
    print(f"{n:,} rows in {len(info['datasets'])} datasets, {len(tests):,} test items" + ("; media still packed, run tools/pack_media.py unpack" if packed else ""))
    for k, v in bad.items():
        print(f"  PROBLEM {k}: {v:,}")
    print("FAILED" if bad else "OK: the data is complete and no training row is in a test set")
    return bool(bad)


def score(a) -> int:
    ckpt = a.ckpt
    if not Path(ckpt).exists():
        from huggingface_hub import snapshot_download
        ckpt = snapshot_download(ckpt, ignore_patterns=["*.pte", "v[0-9]*/*"])
    ckpt, out = str(Path(ckpt).resolve()), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = a.device
    if not device:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    from anulm.model import load_checkpoint
    tok = str(load_checkpoint(ckpt, "cpu")["cfg"].tokenizer_path)                      # relative to the data folder (reproduce.py) or to the code (older runs)
    home = next((h for h in (Path(a.data).resolve(), ROOT) if (h / tok).exists()), None) or sys.exit(f"the model's tokenizer {tok} is neither in {a.data} nor in {ROOT}")
    env, table, failed = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT)}, [], False
    for which in (("dev", "gate") if a.sets == "all" else (a.sets,)):
        for name, kind in SETS[which]:
            src, ans, log = Path(a.data).resolve() / "6_tests" / f"{name}.jsonl", out / f"{name}.jsonl", out / f"{name}.log"
            if a.limit:
                lines = open(src, encoding="utf-8", newline="\n").readlines()
                src = out / f"{name}.rows"
                src.write_text("".join(lines[:: max(1, len(lines) // a.limit)][:a.limit]), encoding="utf-8", newline="\n")
            cmd = ([ROOT / "experiments/reasoning/run_eval.py", "answer", "--calc", "--model", f"anulm:{ckpt}"] if kind == MATHS
                   else [ROOT / "experiments/toolkit/score_toolchoice.py", "--ckpt", ckpt])
            print(f"{name} ...", flush=True)
            with open(log, "w", encoding="utf-8") as f:
                rc = subprocess.run([sys.executable, "-X", "utf8", *map(str, cmd), "--set", str(src), "--out", str(ans), "--device", device], env=env, cwd=home, stdout=f, stderr=subprocess.STDOUT).returncode
            if rc:
                print(f"  FAILED, see {log}")
                failed = True
                continue
            by = collections.defaultdict(list)
            for r in map(json.loads, open(ans, encoding="utf-8")):
                ok = r["script_ok"] if kind == MATHS else r["ok"]
                by["all"].append(ok)
                by[re.sub(r"^(hl|hi-latn)$", "hinglish", r.get("lang") or "?")].append(ok)
            table.append((which, name, kind, by))
    print(f"\n| set | test | rows | all | English | Hindi | Hinglish |{' only ' + str(a.limit) + ' rows each' if a.limit else ''}\n|---|---|---|---|---|---|---|")
    for which, name, kind, by in table:
        print(f"| {which} | {name} ({kind}) | {len(by['all'])} | " + " | ".join(f"{100 * sum(by[k]) / len(by[k]):.1f}%" if by[k] else "-" for k in ("all", "en", "hi", "hinglish")) + " |")
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check"); s.add_argument("--data", required=True); s.add_argument("--hash", action="store_true")
    s = sub.add_parser("score"); s.add_argument("--data", required=True); s.add_argument("--ckpt", required=True)
    s.add_argument("--sets", choices=("dev", "gate", "all"), default="dev"); s.add_argument("--out", default="runs/scores"); s.add_argument("--device"); s.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.exit({"check": check, "score": score}[a.cmd](a))


if __name__ == "__main__":
    main()
