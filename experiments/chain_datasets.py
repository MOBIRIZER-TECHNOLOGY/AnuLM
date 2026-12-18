"""One list of every dataset the AnuLM phone model is trained or picked on, stage by stage, read from the
real launchers (not typed by hand), with where each file really lives, its size, rows, and the script that
builds it. The data itself is never moved or changed by this script.

    python -X utf8 experiments/chain_datasets.py            # writes docs/DATA_REGISTRY.md
    python -X utf8 experiments/chain_datasets.py --check    # exit 1 if any dataset of the chain is missing

Stages (the order a retrain from scratch runs them):
  1 base      experiments/v2_train.sh            -> ckpt_base_v2.pt    (pretraining)
  2 omni      experiments/omni_one.py --data v2  -> ckpt_omni.pt       (speech, vision, chat, intents)
  3 tools     experiments/run_omni_tools.sh      -> ckpt_omni_tools.pt (the phone base)
  4 adapter   experiments/run_agent_multistep.sh v17 -> ckpt_agent_multistep_v17.pt (tools, reasoning, tutor)
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RE = re.compile(r"data/[A-Za-z0-9_./-]+")


def mode_block(text: str, mode: str) -> str:
    """run_agent_multistep.sh: the given mode's block plus the shared command after the if/elif chain."""
    m = re.search(rf'(el)?if \[ "\$MODE" = {mode} \]; then(.*?)\n(elif|else)', text, re.S)
    tail = text[text.index("PYTHONIOENCODING=utf-8 $P -X utf8 -m anulm.multimodal.omni_train"):]
    return (m.group(2) if m else "") + tail


def omni_one_v2(text: str) -> str:
    """omni_one.py with --data v2: TASKS with DATA_V2 swapped in, plus HELD (eval-only WER sets left out)."""
    tasks = text[text.index("TASKS"):text.index("DATA_V2")]
    v2 = text[text.index("DATA_V2 ="):text.index("HELD")]
    held = text[text.index("HELD ="):].split("\n", 1)[0]
    swapped = dict(re.findall(r'"(\w+)": "(data/[^"]+)"', v2))
    for name, path in swapped.items():
        tasks = re.sub(rf'\("{name}", "(\w+)", "data/[^"]+"', f'("{name}", "\\1", "{path}"', tasks)
    return tasks + held


STAGES = [
    ("1 base", "experiments/v2_train.sh", lambda t: t),
    ("2 omni", "experiments/omni_one.py", omni_one_v2),
    ("3 tools", "experiments/run_omni_tools.sh", lambda t: t),
    ("4 adapter v17", "experiments/run_agent_multistep.sh", lambda t: mode_block(t, "v17")),
]


def size_of(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    total = 0
    for d, _, fs in os.walk(p):
        for f in fs:
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return total


def resolve(rel: str) -> tuple[Path | None, str]:
    """A launcher path -> the file or folder on disk (speech sets are given as a prefix: x -> x.jsonl)."""
    p = ROOT / rel
    for c in (p, p.with_suffix(".jsonl"), Path(str(p) + ".jsonl")):
        if c.exists():
            return c, os.path.realpath(c)
    return None, ""


def rows_of(p: Path) -> str:
    if p.is_file() and p.suffix == ".jsonl":
        with open(p, "rb") as f:
            return f"{sum(1 for _ in f):,}"
    return ""


BUILDER_DIRS = ("experiments/", "anulm/data/", "anulm/multimodal/", "mobile/agent/", "anulm/training/")
NOT_BUILDERS = ("chain_datasets", "eval", "licences.py", "guard.py", "omni_train.py", "/archive/", "score_", "run_")


def builder_of(name: str) -> str:
    """The repo script that writes a file of this name: a .py in a builder folder that names it and opens
    something for writing. A guess, marked "?" when there is none."""
    try:
        out = subprocess.run(["git", "grep", "-l", "-F", name, "--", "*.py"], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8").stdout.split()
    except OSError:
        return ""
    out = [o for o in out if o.startswith(BUILDER_DIRS) and not any(b in o for b in NOT_BUILDERS)]
    writes = [o for o in out if re.search(r"""open\([^)]*["']w|write_text|\.dump\(|np\.save|tofile""",
                                          (ROOT / o).read_text(encoding="utf-8", errors="replace"))]
    return (writes or out or [""])[0]


def group_dir(d: Path) -> Path:
    """An audio folder -> its dataset folder: .../data/<a> or .../data/raw/<a> (not one folder per speaker)."""
    parts = d.parts
    low = [x.lower() for x in parts]
    if "data" in low:
        i = len(low) - 1 - low[::-1].index("data")
        keep = i + (3 if i + 1 < len(parts) and low[i + 1] in ("raw", "omni_img") else 2)
        return Path(*parts[:keep])
    return d


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(^|\s)#.*$", "", l) for l in text.splitlines())


def extra_of(rel: str, p: Path) -> list[tuple[str, Path]]:
    """What a listed file points to: a corpus index's token files; a speech manifest's audio folders."""
    if p.name == "meta.json":
        m = json.loads(p.read_text(encoding="utf-8"))
        return [(f"{rel} -> {m[k]}", p.parent / m[k]) for k in ("train", "val") if k in m] + \
               ([(f"tokenizer {m['tokenizer']}", ROOT / m["tokenizer"])] if "tokenizer" in m else [])
    if p.is_file() and p.suffix == ".jsonl":
        with open(p, encoding="utf-8") as f:
            first = f.readline()
        key = "audio" if '"audio"' in first else "image" if '"image"' in first else None
        if key is None:
            return []
        dirs = set()
        with open(p, encoding="utf-8") as f:
            for l in f:
                a = json.loads(l).get(key)
                if a:
                    dirs.add(group_dir(Path(a).parent if Path(a).is_absolute() else (p.parent / a).parent))
        return [(f"{'audio' if key == 'audio' else 'images'} of {rel}", d) for d in sorted(dirs)]
    return []


SIZES: dict[str, int] = {}
UNIQUE: dict[str, int] = {}          # real path -> size, each counted once


def human(n: int) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    lines = ["# Data registry: every dataset of the retrain chain", "",
             "Generated by `python -X utf8 experiments/chain_datasets.py` from the real launchers; do not edit by hand.",
             "`real location` shows where a junction (link) in `data/` really points. Nothing here is moved.",
             "Sources, licences and leak checks: `datasets/registry.json` (`tools/data_registry.py check`).", ""]
    missing, outside, total = [], set(), 0
    for stage, launcher, pick in STAGES:
        text = (ROOT / launcher).read_text(encoding="utf-8")
        paths = sorted(set(DATA_RE.findall(strip_comments(pick(text)))), key=str.lower)
        lines += [f"## Stage {stage}: `{launcher}`", "", "| dataset | rows | size | real location | built by |",
                  "|---|---|---|---|---|"]
        for rel in paths:
            rel = rel.rstrip(".,")
            p, real = resolve(rel)
            if p is None:
                missing.append((stage, rel))
                lines.append(f"| `{rel}` | | | **missing** | |")
                continue
            sz = size_of(p)
            total += sz
            UNIQUE[real] = sz
            where = "this checkout" if Path(real).is_relative_to(ROOT.resolve()) else real.replace("\\", "/")
            if where != "this checkout":
                outside.add(str(Path(real).parent).replace("\\", "/"))
            lines.append(f"| `{rel}` | {rows_of(p)} | {human(sz)} | {where} | {builder_of(p.name) or '?'} |")
            for label, q in extra_of(rel, p):
                if not q.exists():
                    missing.append((stage, label))
                    lines.append(f"| {label} | | | **missing** | |")
                    continue
                qs = SIZES.setdefault(str(q), size_of(q))
                UNIQUE[os.path.realpath(q)] = qs
                qr = os.path.realpath(q).replace("\\", "/")
                if not Path(qr).is_relative_to(ROOT.resolve()):
                    outside.add(str(Path(qr).parent).replace("\\", "/"))
                lines.append(f"| ↳ {label} | | {human(qs)} | {qr} | |")
        lines.append("")
    lines += ["## Summary", "", f"- Datasets listed: {sum(1 for l in lines if l.startswith('| `data/'))} (with repeats across stages); "
              f"everything the chain reads, each file or folder once: **{human(sum(UNIQUE.values()))}**.",
              f"- Missing: {len(missing)}" + (": " + ", ".join(f"`{m[1]}` ({m[0]})" for m in missing) if missing else ""),
              f"- Living outside this checkout (through links in `data/`): {len(outside)} folders"
              + (": " + ", ".join(f"`{o}`" for o in sorted(outside)) if outside else ""), ""]
    out = ROOT / "docs/DATA_REGISTRY.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-5:]))
    print(f"wrote {out}")
    if a.check and missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
