"""Publish a version of the training queue on Hugging Face if it passes every check; otherwise it stays on this PC. Plain rules, no AI.

    python -X utf8 experiments/queue/release.py v25           # used by jobs.json after the school tests
    python -X utf8 experiments/queue/release.py v25 --dry     # says what it would do; uploads and writes nothing

Pawan approved this on 20 December 2026: each version goes to its own folder of toonist/AnuLM-Omni-400M with a card of its scores, only if
  1. every pass mark of summary.py is reached,
  2. no tool-choice set is lower than for the current public version (the newest vN folder of the repository),
  3. the phone file belongs to this checkpoint, is the one that passed the parity check, and is newer than the checkpoint; so are the scores,
  4. the training files pass the licence check (no NCERT or state board text), back to the last version already public.
Only anulm.pte, anulm.json and README.md are sent: never a checkpoint or data. An existing folder is never changed. It runs no git command.
To switch uploads off, create the file logs/queue/NO_UPLOAD. Every decision is added to logs/queue/uploads.log.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
REPO = "toonist/AnuLM-Omni-400M"
TOOLS = [f"tool choice {v}" for v in ("v16", "v17", "v18", "v20", "v21", "v22")]
PASS = {"dev": 90, "v3val": 85, "reasoning": 90, "gate test": 90} | dict.fromkeys(TOOLS, 90)
# files without a licence field that v24, already public, was trained on; any other file must carry "src" and pass the check
KNOWN = {"data/chat_train_v6.jsonl", "data/rc_train_v2.jsonl", "data/omni/caption_train_v2.jsonl", "data/omni/intent_train.jsonl",
         "data/omni/multistep_toolkit_v13.jsonl", "data/omni/multistep_train_v10.jsonl", "data/omni/toolcall_train.jsonl",
         "data/omni/vqa_train_v2.jsonl", "data/reasoning/calc_v12/train.jsonl", "data/speech_ls460", "data/omni/hindi_train"}
LABEL = {"dev": "word problems, development set", "v3val": "word problems with verbs never trained on", "v4val": "word problems, harder set 1",
         "v5val": "word problems, harder set 2", "v6val": "word problems, harder set 3", "reasoning": "reasoning with calculator steps",
         "gate test": "word problems, gate test"}


def scores(v: str, root: Path = R) -> dict:
    """{test: (right, all)}: counts, so that two versions are not compared on rounded figures."""
    f = root / f"logs/queue/{v}.scores.txt"
    text = f.read_text(encoding="utf-8") if f.exists() else ""
    if "SCORES DONE" not in text:
        return {}
    return {n.strip(): (round(float(p) * int(k) / 100), int(k)) for n, p, k in re.findall(r"^(.+?)\s+([\d.]+)%\s+\((\d+)\)", text, re.M)}


def misses(new: dict, public: dict) -> list[str]:
    pct = lambda s: 100 * s[0] / s[1]  # noqa: E731
    bad = [f"{n}: {'not run' if n not in new else f'{pct(new[n]):.1f}%, mark {m}%'}" for n, m in PASS.items() if n not in new or pct(new[n]) < m]
    for t in TOOLS:
        if t not in public:
            bad.append(f"{t}: the public version has no score to compare with")
        elif t in new and (new[t][1] != public[t][1] or new[t][0] < public[t][0]):
            bad.append(f"{t}: {new[t][0]} of {new[t][1]} right, the public version has {public[t][0]} of {public[t][1]}")
    return bad


def sha(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def file_problems(v: str, root: Path = R) -> list[str]:
    ck, pte, js = root / f"ckpt_agent_multistep_{v}.pt", root / f"mobile/out/anulm_omni_onefile_{v}.pte", root / f"mobile/out/anulm_omni_onefile_{v}.json"
    ex, sc = root / f"logs/queue/{v}.export.txt", root / f"logs/queue/{v}.scores.txt"
    gone = [f.name for f in (ck, pte, js, ex, sc) if not f.exists()]
    if gone:
        return ["missing: " + ", ".join(gone)]
    bad = [f"{f.name} is older than the checkpoint" for f in (pte, ex, sc) if f.stat().st_mtime < ck.stat().st_mtime]
    if json.loads(js.read_text(encoding="utf-8")).get("adapter_info", {}).get("source") != ck.name:
        bad.append("the phone file was made from another checkpoint")
    text = ex.read_text(encoding="utf-8")
    if "EXPORT DONE" not in text or sha(pte) not in text:
        bad.append("the phone file is not the one that passed the parity check")
    if len(school(v, root)) < 4:
        bad.append("the school tests are not finished")
    return bad


def parent(v: str, root: Path = R) -> str | None:
    """The version this one was trained on from, read from the launcher; None for a run from the base model."""
    text = (root / "experiments/run_agent_multistep.sh").read_text(encoding="utf-8")
    recipe = re.search(rf'OUT=ckpt_agent_multistep_{v}\.pt;.*EXTRA="([^"]*)"', text)
    if not recipe:
        raise ValueError(f"no recipe for {v}")
    m = re.search(r"--lora-from (\S+)", recipe[1])
    if not m:
        return None
    p = re.fullmatch(r"ckpt_agent_multistep_(v\d+)\.pt", m[1])
    if not p:
        raise ValueError(f"{v} starts from {m[1]}, which this check does not know")
    return p[1]


def data_problems(v: str, public: list[str], root: Path = R) -> list[str]:
    from anulm.data.licences import check_rows
    bad = []
    while v and v not in public:
        log = root / f"logs/queue/{v}.train.log"
        files = sorted(set(re.findall(r"^task .*\((data/[^)]+)\)", log.read_text(encoding="utf-8", errors="replace"), re.M))) if log.exists() else []
        if not files:
            bad.append(f"{v}: its training log names no data files")
        for f in files:
            if f in KNOWN:
                continue
            if not f.endswith(".jsonl") or not (root / f).exists():
                bad.append(f"{f}: cannot be checked")
                continue
            rows = [json.loads(x) for x in open(root / f, encoding="utf-8") if x.strip()]
            bad += [f"{f}: {b}" for b in check_rows(rows)[:3]]
        v = parent(v, root)
    return bad


def school(v: str, root: Path = R) -> dict:
    out = {}
    for f in (root / f"logs/tutor/{v}_schoolbench.json", root / f"logs/tutor/{v}_schoolbench_6_10.json"):
        res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if "seconds" in res:                                         # written only at the end of a test
            out |= {s: (d["acc"], d["n"]) for s, d in res["summary"]["by_set"].items()}
    return out


def card(v: str, base: str, new: dict, public: dict, digest: str, what: str) -> str:
    names = {"schoolbench_v1_maths_kg5_dev": "school maths, kindergarten to Class 5", "tutor_eval_c6_v1": "school questions, Class 6",
             "tutor_eval_v1": "school questions, Classes 9-10", "schoolbench_v1_maths_6_10_dev": "school maths, Classes 6-10"}
    a, b = school(v), school(base)
    cell = lambda s: f"{100 * s[0] / s[1]:.1f}%" if s else "-"  # noqa: E731
    rows = [f"| {LABEL.get(n, n)} ({s[1]}) | {PASS.get(n, '-')} | {cell(public.get(n))} | {cell(s)} |" for n, s in new.items()]
    rows += [f"| {names.get(n, n)} ({k}) | - | {f'{b[n][0]:.1f}%' if n in b else '-'} | {p:.1f}% |" for n, (p, k) in a.items()]
    return f"""# AnuLM-Omni 400M, phone model {v}

Copy `anulm.pte` and `anulm.json` to the phone's `Android/data/ai.anulm.mobile/files/`.

**Published automatically** on {time.strftime('%d %B %Y')} by a script, after it passed fixed checks: every pass mark below, no tool-choice set lower than
{base}, and the same answers from the phone file as on the PC. No person read the scores first, and it has not been tried on a phone.

Training: {what}.

| test (questions) | pass mark (%) | {base} | {v} |
|---|---|---|---|
{chr(10).join(rows)}

**Known weaknesses**

- The school tests are asked without a book and have no pass mark. Where the score is low, use the model only with the app's book packs.
- The multi-step command tests have not been run for this version.

The tool-choice and development sets guided the work, so they can flatter the model; the gate test did not. The scores need the calculator step that runs
beside the model in the app. The training files were checked against the project's licence list, which allows no NCERT or state board textbook text.

Upload log: {time.strftime('%Y-%m-%d %H:%M')} India time, `anulm.pte` sha256 `{digest}`.
"""


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("version")
    a.add_argument("--dry", action="store_true")
    a = a.parse_args()
    v, done = a.version, R / f"logs/queue/{a.version}.release.txt"

    def end(text: str) -> int:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {v}: {text}"
        print(("DRY RUN  " if a.dry else "") + line)
        if not a.dry:
            with open(R / "logs/queue/uploads.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
            done.write_text(line + "\nRELEASE DONE\n", encoding="utf-8")
        return 0

    if not re.fullmatch(r"v\d+", v):
        raise SystemExit(f"{v}: not a version name")
    if (R / "logs/queue/NO_UPLOAD").exists():
        return end("kept on this PC: uploads are switched off (logs/queue/NO_UPLOAD)")
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    info = api.model_info(REPO, files_metadata=True)                 # no internet: this fails, and the queue tries again
    before = {f.rfilename: f.lfs.sha256 if f.lfs else f.blob_id for f in info.siblings}
    public = sorted({m[1] for f in before if (m := re.match(r"(v\d+)/", f))}, key=lambda x: int(x[1:]))
    pte, js = (R / f"mobile/out/anulm_omni_onefile_{v}.{e}" for e in ("pte", "json"))
    if v in public:
        same = pte.exists() and before.get(f"{v}/anulm.pte") == sha(pte)
        return end("already public, same phone file" if same else "NOT uploaded: a folder with this name and another phone file is already public")
    base = public[-1]
    new, old = scores(v), scores(base)
    bad = misses(new, old) + file_problems(v) + data_problems(v, public)
    if bad:
        return end("kept on this PC: " + "; ".join(bad))
    digest = sha(pte)
    what = next(j["what"] for j in json.loads((R / "experiments/queue/jobs.json").read_text(encoding="utf-8"))["jobs"] if j["name"] == v)
    text = card(v, base, new, old, digest, what)
    if a.dry:
        print(text)
        return end(f"would be uploaded to {REPO}/{v}/")
    ops = [CommitOperationAdd(f"{v}/anulm.pte", str(pte)), CommitOperationAdd(f"{v}/anulm.json", str(js)),
           CommitOperationAdd(f"{v}/README.md", text.encode("utf-8"))]
    c = api.create_commit(REPO, ops, commit_message=f"Add phone model {v} (automatic, all checks passed)", parent_commit=info.sha)
    after = {f.rfilename: f.lfs.sha256 if f.lfs else f.blob_id for f in api.model_info(REPO, files_metadata=True).siblings}
    if after.get(f"{v}/anulm.pte") != digest:
        raise SystemExit("the uploaded phone file does not have the right checksum")
    changed = [f for f in before if f != ".gitattributes" and after.get(f) != before[f]]
    return end(f"uploaded to {REPO}/{v}/, commit {c.oid}, sha256 {digest}" + (f"; OTHER FILES CHANGED: {changed}" if changed else ""))


if __name__ == "__main__":
    sys.exit(main())
