"""Ask a held-out class eval on the phone, the way the kid app asks, and score it.

The app's debug script mode (DevTools.runScript, "study": true) answers every question through the
real path: book-pack search over every pack first, then the model. This sends the eval's questions
(question text only, no answers) to the phone, pulls the answers back and scores them with
score_tutor's must-match rules.

Scores: acc (all `must` groups matched), marks, lang_ok, plus how often the answer came from a pack
passage ("grounded"), and the median / 90th-percentile answer time. By subject, language and level.

    python -X utf8 experiments/tutor/phone_class_eval.py --set data/edtech/eval_private/tutor_eval_c6_v1.jsonl \
        --name c6 --out logs/tutor/phone_c6_v16.json [--limit 5]

The eval file stays on this PC: only {"id", "q", "study"} lines go to the phone, and the phone copy
is deleted afterwards. Never train on these questions or answers.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "tutor"))
sys.path.insert(0, str(ROOT / "mobile" / "eval"))
import score_tutor as st  # noqa: E402
import phone_run as pr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--name", required=True, help="short name, e.g. c6")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.set, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    if not pr.adb("get-state").strip() == "device":
        raise SystemExit("no phone attached (adb get-state)")
    send = [{"id": r["id"], "q": r["question"], "study": True} for r in rows]
    # phone_run.run_on_phone sends {"id","q"} only; this sends the study flag too, same flow
    tmp = pr.HERE / "out" / f"eval_{a.name}.in.jsonl"
    tmp.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in send), encoding="utf-8")
    fname = f"q_eval_{a.name}.jsonl"
    try:
        pr.adb("push", str(tmp), f"{pr.DIR}/{fname}")
        got = run_script(fname, a.timeout)
    finally:
        tmp.unlink(missing_ok=True)
        pr.adb("shell", "rm", "-f", f"{pr.DIR}/{fname}", f"{pr.DIR}/{fname}.out.jsonl")

    by_id = {g["id"]: g for g in got}
    items = []
    for r in rows:
        g = by_id.get(r["id"], {})
        ans = g.get("answer") or ""
        it = st.score_item(r, ans)
        it.update({k: r.get(k) for k in ("id", "subject", "lang", "level", "board", "marks", "topic")})
        it.update({"answer": ans, "mode": g.get("mode"), "grounded": bool(g.get("grounded")),
                   "passages": g.get("passages", []), "ms": g.get("ms"), "error": g.get("error")})
        items.append(it)

    summ = st.summary(items)
    ms = sorted(i["ms"] for i in items if i["ms"] is not None)
    extra = {"grounded": round(100.0 * sum(i["grounded"] for i in items) / len(items), 1),
             "errors": sum(1 for i in items if i["error"]),
             "ms_median": statistics.median(ms) if ms else None,
             "ms_p90": ms[int(0.9 * (len(ms) - 1))] if ms else None}
    modes = defaultdict(int)
    for i in items:
        modes[i["mode"]] += 1
    out = {"set": a.set, "summary": summ, "extra": extra, "modes": dict(modes), "items": items}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    s = summ["all"]
    print(f"\n{a.name}: n {s['n']}  acc {s['acc']}%  marks {s['marks']}%  lang_ok {s['lang_ok']}%  "
          f"grounded {extra['grounded']}%  errors {extra['errors']}  median {extra['ms_median']} ms  "
          f"p90 {extra['ms_p90']} ms  modes {dict(modes)}")
    for g in ("by_subject", "by_lang", "by_level"):
        for k, v in summ.get(g, {}).items():
            print(f"  {g[3:]:8} {k:10} n {v['n']:3}  acc {v['acc']:5}%  lang_ok {v['lang_ok']}")
    return 0


def run_script(fname: str, timeout: int) -> list[dict]:
    import time
    pr.adb("logcat", "-c")
    pr.adb("shell", "am", "force-stop", "ai.anulm.mobile")
    pr.adb("shell", "am", "start", "-n", "ai.anulm.mobile/.MainActivity", "-e", "script", fname)
    t0, last = time.time(), ""
    while time.time() - t0 < timeout:
        log = pr.adb("logcat", "-d", "-s", "AnuLMBench:I")
        lines = [l for l in log.splitlines() if "SCRIPT" in l]
        if lines and lines[-1] != last:
            last = lines[-1]
            print("  ", last.split("AnuLMBench:")[-1].strip(), flush=True)
        if "SCRIPT DONE" in log:
            break
        if "FATAL" in pr.adb("logcat", "-d", "-s", "AndroidRuntime:E"):
            raise SystemExit("app crashed")
        time.sleep(3)
    else:
        raise SystemExit("timed out")
    local = pr.HERE / "out" / f"{fname}.out.jsonl"
    pr.adb("pull", f"{pr.DIR}/{fname}.out.jsonl", str(local))
    try:
        return [json.loads(l) for l in open(local, encoding="utf-8") if l.strip()]
    finally:
        local.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
