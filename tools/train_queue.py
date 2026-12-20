"""Train without anyone watching: run the jobs in experiments/queue/jobs.json one after another, and carry on where they stopped.

    python -X utf8 tools/train_queue.py run       # start or resume (RESUME_TRAINING.bat does this)
    python -X utf8 tools/train_queue.py status    # what is done, what runs, the last log line
    python -X utf8 tools/train_queue.py stop      # stop the running job; `run` resumes it

A job is a list of steps. A step is finished when its command ended with 0 and its `done` check holds: {"file": path} exists, or also {"has": text}
is in it. That check is all that decides what is left, so a restart needs no other state. Training steps resume from `<checkpoint>.last`, written at every
evaluation (omni_train.py --resume). A failed step is tried again after a minute, three times per start; then its job is left and the next job begins,
unless that one names it in "needs".

The runner starts nothing while another training or scoring run is going or the disk is nearly full, and stops its own step when the GPU stays too hot.
Its steps live in a Windows job object: when the runner ends or its window is closed, they end too, so no training is left without an owner.
The runner itself uploads nothing; the release steps in jobs.json may (experiments/queue/release.py). Logs: logs/queue/.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "experiments" / "queue" / "jobs.json"
LOGS = ROOT / "logs" / "queue"
MIN_DISK_GB, MAX_TEMP, HOT_READINGS, TRIES = 12, 88, 4, 3
BASH = next((b for b in (r"C:\Program Files\Git\usr\bin\bash.exe", shutil.which("bash")) if b and Path(b).exists()), "bash")
OTHERS = ("omni_train", "run_agent_multistep.sh", "score_toolchoice.py", "run_eval.py", "eval_multistep.py", "overnight/v24.sh")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def is_done(step: dict, root: Path = ROOT) -> bool:
    d = step["done"]
    f = root / d["file"]
    return f.exists() and ("has" not in d or d["has"] in f.read_text(encoding="utf-8", errors="replace"))


def next_step(jobs: list[dict], failed: set[str], root: Path = ROOT):
    """The first unfinished step whose job has not failed and whose needed jobs are finished, or None."""
    finished = {j["name"] for j in jobs if all(is_done(s, root) for s in j["steps"])}
    for j in jobs:
        if j["name"] in finished or j["name"] in failed or not set(j.get("needs", ())) <= finished:
            continue
        return j, next(s for s in j["steps"] if not is_done(s, root))
    return None


def load_jobs() -> list[dict]:
    jobs = json.loads(JOBS.read_text(encoding="utf-8"))["jobs"]
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names) or any(n not in names for j in jobs for n in j.get("needs", ())):
        raise SystemExit(f"{JOBS}: job names must be different, and every name in \"needs\" must be a job")
    return jobs


def gpu_temp() -> int:
    try:
        q = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"]
        return int(subprocess.run(q, capture_output=True, text=True, timeout=30).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return -1


def other_run() -> str | None:
    """A training or scoring run that this runner did not start (asked only while it has no step of its own)."""
    if os.name != "nt":
        return None
    q = "Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='bash.exe'\" | ForEach-Object { $_.CommandLine }"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True, errors="replace", timeout=120).stdout
    # a shell that only mentions a script in a long command is not that script running
    return next((l.strip()[:150] for l in out.splitlines() if " -c " not in l and any(o in l.replace("\\", "/") for o in OTHERS)), None)


def own_everything_i_start() -> None:
    """Put this process in a job object that ends all its children with it."""
    if os.name != "nt":
        return
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("t1", ctypes.c_int64), ("t2", ctypes.c_int64), ("flags", w.DWORD), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                    ("n", w.DWORD), ("aff", ctypes.c_size_t), ("prio", w.DWORD), ("sched", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job, info = k.CreateJobObjectW(None, None), Extended()
    info.basic.flags = 0x2000                                        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or not k.AssignProcessToJobObject(job, k.GetCurrentProcess()):
        raise SystemExit(f"no job object (Windows error {ctypes.get_last_error()}): not starting, a stopped runner could leave training behind")
    k.SetThreadExecutionState(0x80000001)                            # the PC does not go to sleep while this runs


def single_instance():
    """An open, locked file: a second runner cannot get it, and Windows frees it when this one ends in any way."""
    f = open(LOGS / "runner.lock", "a+")
    if os.name == "nt":
        import msvcrt
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("The training queue is already running in another window.") from None
    return f


def say(text: str) -> None:
    line = f"{now()}  {text}"
    print(line, flush=True)
    with open(LOGS / "runner.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(**kw) -> None:
    tmp = LOGS / "status.json.tmp"
    tmp.write_text(json.dumps({"time": now(), **kw}, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        os.replace(tmp, LOGS / "status.json")
    except PermissionError:                                          # someone is reading it: the next minute writes it again
        pass


def tail(path: Path, n: int = 1) -> str:
    try:
        lines = [l for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        return "\n".join(l[:160] for l in lines[-n:])
    except OSError:
        return ""


def run_step(job: dict, step: dict) -> str:
    """Returns ok, failed, hot or stop."""
    log = LOGS / f"{job['name']}.{step['name']}.log"
    say(f"start {job['name']} / {step['name']}  (log: {log.relative_to(ROOT)})")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", **step.get("env", {})}
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {now()} {step['run']}\n")
        f.flush()
        p = subprocess.Popen([BASH, "-c", 'export PATH="/usr/bin:/bin:$PATH"; ' + step["run"]], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        hot, beat = 0, 0.0
        while p.poll() is None:
            time.sleep(5)
            if (LOGS / "STOP").exists():
                return "stop"
            if time.time() - beat >= 60:
                beat, t = time.time(), gpu_temp()
                hot = hot + 1 if t >= MAX_TEMP else 0
                write_status(state="running", job=job["name"], step=step["name"], gpu_temp=t, disk_free_gb=shutil.disk_usage(ROOT).free // 2**30,
                             log=str(log.relative_to(ROOT)), last_line=tail(log))
                if hot >= HOT_READINGS:
                    return "hot"
    if p.returncode == 0 and is_done(step):
        return "ok"
    say(f"{job['name']} / {step['name']} ended with {p.returncode}" + ("" if p.returncode else ", but its result is missing"))
    return "failed"


def run() -> int:
    """0 finished, 1 something failed, 3 stopped on request, 4 too hot (RESUME_TRAINING.bat starts again after a pause)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    lock = single_instance()                                         # noqa: F841  held until the process ends
    own_everything_i_start()
    (LOGS / "STOP").unlink(missing_ok=True)
    say("queue started")
    failed: set[str] = set()
    tries: dict[str, int] = {}
    waiting = ""
    while True:
        if (LOGS / "STOP").exists():
            write_status(state="stopped")
            return 3
        todo = next_step(load_jobs(), failed)                        # read again each time: jobs can be added while it runs
        if todo is None:
            say("nothing left to do" + (f"; failed: {', '.join(sorted(failed))}" if failed else ""))
            write_status(state="finished", failed=sorted(failed))
            return 1 if failed else 0
        free = shutil.disk_usage(ROOT).free / 2**30
        other = other_run()
        why = f"only {free:.0f} GB of disk free, {MIN_DISK_GB} needed" if free < MIN_DISK_GB else f"another run is going: {other}" if other else ""
        if why:
            if why.split(":")[0] != waiting:
                waiting = why.split(":")[0]
                say(f"waiting: {why}")
            write_status(state="waiting", why=why)
            time.sleep(30)
            continue
        waiting = ""
        job, step = todo
        key = f"{job['name']}/{step['name']}"
        r = run_step(job, step)
        if r in ("stop", "hot"):
            say("stopped on request; RESUME_TRAINING.bat goes on from the last saved point" if r == "stop" else f"GPU at {MAX_TEMP} C or more: pausing")
            write_status(state="stopped" if r == "stop" else "cooling")
            return 3 if r == "stop" else 4                           # the job object ends the step with this process
        if r == "ok":
            say(f"finished {key}")
            continue
        tries[key] = tries.get(key, 0) + 1
        if tries[key] >= TRIES:
            say(f"{key} failed {TRIES} times: leaving job {job['name']}. Last lines:\n" + tail(LOGS / f"{job['name']}.{step['name']}.log", 8))
            failed.add(job["name"])
        else:
            time.sleep(60)


def status() -> None:
    for j in load_jobs():
        print(f"{j['name']:8s} " + "  ".join(("[done] " if is_done(s) else "[    ] ") + s["name"] for s in j["steps"]) + f"   {j.get('what', '')}")
    f = LOGS / "status.json"
    if f.exists():
        s = json.loads(f.read_text(encoding="utf-8"))
        print("\nlast report " + "  ".join(f"{k}: {v}" for k, v in s.items()))
        print("(it is written every minute: an older time means the queue is not running)")
    else:
        print("\nThe queue has not run yet.")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("run", "status", "stop"))
    what = a.parse_args().what
    if what == "run":
        sys.exit(run())
    if what == "status":
        return status()
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "STOP").write_text(now(), encoding="utf-8")
    print("The queue stops within a few seconds. Start RESUME_TRAINING.bat to go on.")


if __name__ == "__main__":
    main()
