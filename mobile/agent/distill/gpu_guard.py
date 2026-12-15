"""Refuse a GPU eval while a training run holds the GPU (v9 crashed out of memory on 2026-12-15 when two
GPU evals ran beside it). experiments/run_agent_multistep.sh writes logs/agent_multistep/TRAINING.lock
with its Windows process id and removes it on exit; a lock whose process is gone is ignored.
eval_multistep.py and eval_multiquery.py call check(device) first; --device cpu always runs."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parents[3] / "logs" / "agent_multistep" / "TRAINING.lock"


def alive(pid: int) -> bool:
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, timeout=20).stdout
    except Exception:            # not Windows or no tasklist: assume the lock holds
        return True
    return str(pid) in out


def busy(lock: Path = LOCK) -> int | None:
    """The training process id when a live run holds the GPU, else None."""
    try:
        pid = int(lock.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return pid if alive(pid) else None


def check(device: str, lock: Path = LOCK) -> None:
    if not str(device).startswith("cuda"):
        return
    pid = busy(lock)
    if pid is not None:
        sys.exit(f"GPU busy: a training run (pid {pid}, {lock}) holds it. Wait for it, or use --device cpu.")
