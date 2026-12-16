"""PreToolUse guard for Bash and PowerShell commands in the AnuLM repo.

Claude Code pipes the tool call as JSON on stdin. Exit 2 blocks the command and shows the reason to
Claude; exit 0 lets it run. A crash here exits 1, which Claude Code treats as a non-blocking error.

Blocks:
1. git push to any branch other than backup/* (so never main or master), and --all / --mirror.
2. Deleting data or models: recursive rm / Remove-Item / rmdir on data, datasets, checkpoints,
   mobile/out, golden; any delete of *.pt, *.pte, *.pt.last or ckpt_*; git clean -x/-X.
3. Committing secrets: git add of .env-like files; git commit whose staged diff (or tracked diff with
   -a) adds an .env-like file or a key-like string. git push also scans the commits it would send.
4. Training on eval or test sets: a --task data path (or --held path) that is an eval/test set, in
   the command itself or in a .sh script it runs (one level of nested scripts too).

Dry run:  python -X utf8 .claude/hooks/guard.py --selftest
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ALLOWED_PUSH_PREFIX = "backup/"   # standing rule: push only to the backup branch, never main

# Eval and test sets: never a training (--task) or selection (--held) path.
EVAL_PATTERNS = [
    r"(^|[/_.\-])test([_.\-][^/\s:'\"]*)?\.jsonl",  # multistep_test, toolcall_test, test.jsonl (not latest.jsonl)
    r"fresh_s41",
    r"multiquery_eval",
    r"reasoning_set\.jsonl",
    r"eval_private",
    r"(^|/)golden/",
    r"mobile/eval/[^\s:'\"]*\.jsonl",            # smoke.jsonl, model_tools.jsonl, everyday sets
]
# Validation / held-out sets: fine for --held, never for --task (training data).
HELD_ONLY_PATTERNS = [r"heldout", r"held_out", r"validation"]

DATA_DIRS = r"(data|datasets|checkpoints|mobile/out|golden)"
MODEL_FILE = r"(\.pt(\.last)?|\.pte|\.safetensors)$|(^|/)ckpt_[^/]*$"

SECRET_FILE = re.compile(r"(^|/)(\.env(\.[^/]*)?|[^/]*\.pem|id_rsa[^/]*|credentials\.json|\.demo_auth|[^/]*\.key)$")
SECRET_FILE_OK = re.compile(r"\.env\.(example|sample|template)$")
SECRET_TEXT = re.compile(
    r"sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{32,}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|gho_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abpr]-[A-Za-z0-9-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-./+]{20,}['\"])"
)


def root() -> Path:
    return Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path(__file__).resolve().parents[2])


def segments(cmd: str) -> list[str]:
    """Split a shell line into simple commands on ; && || | and newlines (quotes respected roughly)."""
    out, cur, q = [], [], None
    i = 0
    while i < len(cmd):
        c = cmd[i]
        if q:
            cur.append(c)
            if c == q:
                q = None
        elif c in "'\"":
            q = c
            cur.append(c)
        elif c in ";\n|&":
            out.append("".join(cur))
            cur = []
            while i + 1 < len(cmd) and cmd[i + 1] in "|&":
                i += 1
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return [s.strip() for s in out if s.strip()]


def tokens(seg: str) -> list[str]:
    try:
        return shlex.split(seg, posix="\\" not in seg)   # Windows paths: keep backslashes
    except ValueError:
        return seg.split()


def git_args(tok: list[str]) -> tuple[list[str], str | None] | None:
    """('push', ...) args after git's own options, and the -C directory if given."""
    for i, t in enumerate(tok):
        if Path(t).name.lower() in ("git", "git.exe"):
            rest, cdir, j = tok[i + 1:], None, 0
            while j < len(rest) and rest[j].startswith("-"):
                if rest[j] in ("-C", "-c", "--git-dir", "--work-tree"):
                    if rest[j] == "-C" and j + 1 < len(rest):
                        cdir = rest[j + 1]
                    j += 2
                else:
                    j += 1
            return rest[j:], cdir
    return None


def git(args: list[str], cdir: str | None) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cdir or os.getcwd(), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=20).stdout
    except Exception:
        return ""


def scan_diff(diff: str) -> list[str]:
    bad, fname = [], ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            fname = line[6:] if line.startswith("+++ b/") else line[4:]
            if SECRET_FILE.search(fname) and not SECRET_FILE_OK.search(fname):
                bad.append(f"secret-like file: {fname}")
        elif line.startswith("+") and SECRET_TEXT.search(line):
            bad.append(f"key-like text in {fname}: {SECRET_TEXT.search(line).group(0)[:6]}...")
    return bad


def check_git(tok: list[str]) -> str | None:
    ga = git_args(tok)
    if not ga or not ga[0]:
        return None
    args, cdir = ga
    sub = args[0]
    if sub == "push":
        rest = args[1:]
        if any(a in ("--all", "--mirror") for a in rest):
            return "git push --all/--mirror is blocked: push one branch, only to backup/*."
        pos = [a for a in rest if not a.startswith("-")]
        refspecs = pos[1:]
        current = git(["rev-parse", "--abbrev-ref", "HEAD"], cdir).strip()
        dests = []
        if not refspecs:
            dests = [current or "?"]
        for r in refspecs:
            r = r.lstrip("+")
            dst = r.split(":", 1)[1] if ":" in r else r
            if dst == "HEAD":
                dst = current or "HEAD"
            dests.append(re.sub(r"^refs/heads/", "", dst))
        for d in dests:
            if not d.startswith(ALLOWED_PUSH_PREFIX):
                return (f"git push to '{d}' is blocked. Standing rule: push only to the backup branch "
                        f"(backup/*), never main or master. Use: git push origin HEAD:refs/heads/backup/<name>")
        remote = pos[0] if pos else "origin"
        for d in dests:
            base = f"{remote}/{d}"
            if git(["rev-parse", "--verify", "-q", base], cdir).strip():
                bad = scan_diff(git(["diff", f"{base}...HEAD"], cdir))
                if bad:
                    return "git push blocked, the outgoing commits add secrets: " + "; ".join(bad[:5])
        return None
    if sub == "add":
        for a in args[1:]:
            if not a.startswith("-") and SECRET_FILE.search(a.replace("\\", "/")) and not SECRET_FILE_OK.search(a):
                return f"git add {a} is blocked: it looks like a secrets file (.env, key, credentials)."
        return None
    if sub == "commit":
        diff = git(["diff", "--cached"], cdir)
        if any(a in ("-a", "--all") or (a.startswith("-") and not a.startswith("--") and "a" in a[1:] and "m" in a[1:])
               for a in args[1:]):
            diff += git(["diff", "HEAD"], cdir)
        bad = scan_diff(diff)
        if bad:
            return "git commit blocked, it would add secrets: " + "; ".join(bad[:5]) + ". Unstage them."
        return None
    if sub == "clean" and any(re.match(r"^-[a-zA-Z]*[xX]", a) for a in args[1:]):
        return "git clean -x/-X is blocked: it deletes ignored files, i.e. data/ and checkpoints."
    return None


def norm(p: str) -> str:
    return p.replace("\\", "/").strip("'\"").rstrip("/")


def check_delete(tok: list[str]) -> str | None:
    if not tok:
        return None
    name = Path(tok[0]).name.lower()
    low = [t.lower() for t in tok]
    recursive = False
    if name in ("rm", "rm.exe", "rmdir", "rd", "del", "erase", "remove-item", "ri", "unlink", "shred"):
        recursive = any(re.match(r"^-[a-z]*r", t) or t in ("--recursive", "/s", "-recurse") for t in low) or name in ("rmdir", "rd")
        targets = [norm(t) for t in tok[1:] if not t.startswith("-") and not t.startswith("/s") and t.lower() != "/q"]
    elif name == "find" and "-delete" in low:
        recursive, targets = True, [norm(t) for t in tok[1:] if not t.startswith("-")][:1]
    else:
        return None
    for t in targets:
        tl = t.lower()
        if re.search(MODEL_FILE, tl) or re.search(r"ckpt_|\*\.pte?\b", tl):
            return f"Deleting model files ({t}) is blocked: checkpoints are never deleted by an agent."
        if recursive and re.search(rf"(^|/|^\./){DATA_DIRS}(/|$)", tl):
            return f"Recursive delete of {t} is blocked: data and model folders are never deleted by an agent."
    return None


def specs(text: str) -> list[tuple[str, str]]:
    """(flag, path) for every --task name=kind:path:... and --held name=path in text."""
    out = []
    for m in re.finditer(r"--(task|held)[ =]+['\"]?([A-Za-z0-9_]+)=([^\s'\"]+)", text):
        flag, val = m.group(1), m.group(3)
        if flag == "task":
            parts = val.split(":")
            path = parts[1] if len(parts) > 1 and re.match(r"^[a-z_]+$", parts[0]) else parts[0]
        else:
            path = val
        out.append((flag, path))
    return out


def expand(path: str, assigns: dict[str, list[str]]) -> list[str]:
    var = re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", path)
    if not var:
        return [path]
    outs = [path]
    for v in var:
        vals = assigns.get(v) or [f"${v}"]
        outs = [re.sub(rf"\$\{{?{v}\}}?", val, o) for o in outs for val in vals]
    return outs


def eval_hits(text: str) -> list[str]:
    assigns: dict[str, list[str]] = {}
    for m in re.finditer(r"(?:^|[\s;])([A-Za-z_][A-Za-z0-9_]*)=(\"[^\"]*\"|'[^']*'|[^\s;]+)", text):
        assigns.setdefault(m.group(1), []).append(m.group(2).strip("'\""))
    hits = []
    for flag, path in specs(text):
        for p in expand(path, assigns):
            pats = EVAL_PATTERNS + (HELD_ONLY_PATTERNS if flag == "task" else [])
            if any(re.search(x, norm(p), re.I) for x in pats):
                hits.append(f"--{flag} {p}")
    return hits


def scripts_in(text: str, base: Path) -> list[Path]:
    out = []
    for t in re.findall(r"[^\s'\";|&]+\.sh\b", text):
        p = Path(t.replace("\\", "/"))
        for cand in ([p] if p.is_absolute() else [base / p, root() / p]):
            if cand.is_file():
                out.append(cand)
                break
    return out


def check_training(cmd: str) -> str | None:
    hits = eval_hits(cmd)
    seen: set[Path] = set()
    todo = [(s, 0) for s in scripts_in(cmd, Path.cwd())]
    while todo:
        s, depth = todo.pop()
        if s in seen or depth > 2:
            continue
        seen.add(s)
        try:
            txt = s.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        hits += [f"{h} (in {s.name})" for h in eval_hits(txt)]
        todo += [(x, depth + 1) for x in scripts_in(txt, root())]
    if hits:
        return ("Training on eval/test sets is blocked (never train or select on an eval set): "
                + "; ".join(sorted(set(hits))[:6]))
    return None


def decide(tool: str, cmd: str) -> str | None:
    for seg in segments(cmd):
        tok = tokens(seg)
        for check in (check_git, check_delete):
            why = check(tok)
            if why:
                return why
    return check_training(cmd)


def selftest() -> int:
    cases = [
        ("git push origin main", True), ("git push origin HEAD:main", True), ("git push origin master", True),
        ("cd x && git push -q origin HEAD:refs/heads/main", True), ("git push --all origin", True),
        ("git push origin HEAD:refs/heads/backup/edtech-2026-12-15", False),
        ("git push -q origin HEAD:refs/heads/backup/edtech-2026-12-15", False),
        ("rm -rf data", True), ("rm -rf ./data/omni", True), ("rm -fr datasets/", True), ("rm ckpt_omni_tools.pt", True),
        ("rm -f mobile/out/anulm_omni_onefile_v11.pte", True), ("Remove-Item -Recurse -Force data\\reasoning", True),
        ("git clean -fdx", True), ("find data -name '*.tmp' -delete", True),
        ("rm -rf /c/Users/x/scratchpad/tmp", False), ("rm logs/foo.txt", False), ("git clean -fd", False),
        ("git add .env", True), ("git add config/.env.local", True), ("git add .env.example", False),
        ("python -m anulm.multimodal.omni_train --task multistep=text:data/omni/multistep_test.jsonl:0.5:8", True),
        ("python -m anulm.multimodal.omni_train --task m=text:data/omni/multistep_reworded_fresh_s41.jsonl:0.5:8", True),
        ("python x.py --task r=text:experiments/reasoning/reasoning_set.jsonl:0.1:8", True),
        ("python x.py --task t=text:data/edtech/eval_private/tutor_eval_v1.jsonl:0.1:8", True),
        ("python x.py --task c=text:data/chat_heldout.jsonl:0.1:8", True),
        ("python x.py --held chat=data/omni/multiquery_eval_fresh_1215.jsonl", True),
        ("python x.py --task m=text:data/omni/multistep_train_v10.jsonl:0.5:8 --held chat=data/chat_heldout.jsonl", False),
        ("bash experiments/run_agent_multistep.sh v11", False),
        ("python mobile/agent/distill/eval_multistep.py --test data/omni/multistep_reworded_fresh_s41.jsonl", False),
        ("python -X utf8 experiments/reasoning/run_eval.py answer --model anulm:ckpt_agent_multistep_v11.pt", False),
        ("git status && git log -3", False),
        ("python x.py --task m=text:data/latest_rows.jsonl:0.5:8", False),
        ("python x.py --task m=text:data/omni/multistep_reworded_test.before_review.jsonl:0.5:8", True),
    ]
    tmp = root() / "logs" / "guard_selftest_tmp.sh"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text('MULTI=data/omni/multistep_train_v10.jsonl\nT=data/omni/multistep_test.jsonl\n'
                   'python -m anulm.multimodal.omni_train --task multistep=text:$MULTI:0.5:8 --task x=text:$T:0.1:8\n',
                   encoding="utf-8")
    cases.append((f"bash {tmp.relative_to(root()).as_posix()}", True))
    fails = 0
    for cmd, want in cases:
        why = decide("Bash", cmd)
        ok = bool(why) == want
        fails += not ok
        print(f"{'ok ' if ok else 'BAD'} {'BLOCK' if why else 'allow'}  {cmd}" + (f"\n      -> {why}" if why and not ok else ""))
    tmp.unlink()
    print(f"{len(cases) - fails}/{len(cases)} as expected")
    return 1 if fails else 0


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    tool = data.get("tool_name", "")
    cmd = (data.get("tool_input") or {}).get("command") or ""
    if tool not in ("Bash", "PowerShell") or not cmd:
        return 0
    cwd = data.get("cwd")
    if cwd and Path(cwd).is_dir():
        os.chdir(cwd)
    why = decide(tool, cmd)
    if why:
        print(f"Blocked by .claude/hooks/guard.py: {why}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
