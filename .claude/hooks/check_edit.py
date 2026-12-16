"""PostToolUse check after Edit / Write / MultiEdit: a cheap syntax check of the changed file.

.py: compiles; .json: parses; .jsonl (up to 20 MB): every line parses; .sh: bash -n. Kotlin is left to gradle
(too slow for every edit). Exit 2 shows the problem to Claude; the edit itself has already happened.
"""
from __future__ import annotations

import json
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path


def check(path: Path) -> str | None:
    suf = path.suffix.lower()
    if suf == ".py":
        try:
            py_compile.compile(str(path), doraise=True, cfile=None)
        except py_compile.PyCompileError as e:
            return str(e.msg).strip()
    elif suf == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            return f"invalid JSON: {e}"
    elif suf == ".jsonl" and path.stat().st_size < 20_000_000:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    json.loads(line)
                except Exception as e:
                    return f"line {i} is not JSON: {e}"
    elif suf == ".sh":
        bash = shutil.which("bash")
        if bash:
            r = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True, timeout=20)
            if r.returncode:
                return r.stderr.strip() or "bash -n failed"
    return None


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except Exception:
        return 0
    p = (data.get("tool_input") or {}).get("file_path")
    if not p:
        return 0
    path = Path(p)
    if not path.is_file():
        return 0
    why = check(path)
    if why:
        print(f"check_edit: {path.name}: {why}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
