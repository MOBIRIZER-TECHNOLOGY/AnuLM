"""Every check of AnuLM-Omni and the Android app, in one command, with one pass/fail report.

    python -X utf8 mobile/eval/check_all.py                    # everything the PC and the phone can run
    python -X utf8 mobile/eval/check_all.py --only plans,unit  # some suites (names below)
    python -X utf8 mobile/eval/check_all.py --install          # build and install the debug app first
    python -X utf8 mobile/eval/check_all.py --api http://127.0.0.1:8000   # also probe a running API

Suites:
  plans      PC   the planner (agent.py, with the Omni model's intent labels) on all 5 golden sets
  unit       PC   the app's JVM unit tests (gradle testDebugUnitTest)
  agent      phone the app's planner with the phone's own model replays the golden plans
  answers    phone the smoke questions (smoke.jsonl): expected answer kind, words and time
  model_tools phone the 65 commands no rule caught on 2026-12-10 (model_tools.jsonl): the right tool
  speech     phone the 50 demo clips (English and Hindi word error rate), plus silence and hiss
  photos     phone the 22 demo photos and a 50 MP photo: no errors, time
  api        PC   (with --api) health, models, chat, and tool calling if the server offers it

The phone suites need the phone on USB, unlocked, with the debug build and the model installed.
A suite that cannot run (no phone, no API) is reported as SKIP, not as a pass.
Writes mobile/eval/out/check_<time>.md and .json; exits 1 if any suite fails.

The thresholds are today's measured values plus a margin (2026-12-10), so a check fails when
something gets worse, not only when it breaks. Change them here, with a reason, when the model
changes on purpose.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOBILE = HERE.parent
ROOT = MOBILE.parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE))
from paths import find_adb, find_et_python, gradle_env  # noqa: E402  (ANULM_ADB, ANULM_ET_PY, ANULM_JDK17)

ADB = find_adb()
PHONE_DIR = "/sdcard/Android/data/ai.anulm.mobile/files"
APP = "ai.anulm.mobile"
# The ExecuTorch 1.5.1 venv has the PyTorch the planner's PC model path needs (see mobile/README):
# set ANULM_ET_PY to its python.exe, or run this script with it.
ET_PY = find_et_python()

LIMITS = {
    "wer_en": 16.0,          # measured 13.5% on the 25 English demo clips
    "wer_hi": 48.0,          # measured 44.5% on the 25 Hindi demo clips
    "photo_s": 10.0,         # slowest demo photo, seconds (median 2.5 s)
}

sys.path.insert(0, str(ROOT))


class Result:
    def __init__(self, name, status, summary, details=None):
        self.name, self.status, self.summary, self.details = name, status, summary, details or []

    def row(self):
        return f"| {self.name} | {self.status} | {self.summary} |"


def run(cmd, timeout=3600, env=None, cwd=None):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=e, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


# ------------------------------------------------------------------ phone helpers
def adb(*a, timeout=120):
    return run([ADB, *a], timeout=timeout)[1]


def phone_ready() -> str | None:
    if not (Path(ADB).exists() or shutil.which(ADB)):
        return f"adb not found ({ADB}; set ANULM_ADB or ANDROID_HOME)"
    devs = [l for l in adb("devices").splitlines()[1:] if l.strip().endswith("device")]
    if not devs:
        return "no phone on USB"
    if APP not in adb("shell", "pm", "list", "packages", "--user", "0", APP):
        return "app not installed"
    return None


def phone_run(extra: list[str], done: str, timeout: int) -> str:
    """Start the app in a developer mode and wait for its DONE line in logcat."""
    adb("logcat", "-c")
    adb("shell", "am", "force-stop", APP)
    adb("shell", "am", "start", "-n", f"{APP}/.MainActivity", *extra)
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(3)
        log = adb("logcat", "-d", "-s", "AnuLMBench:I", "AndroidRuntime:E")
        if done in log:
            return log
        if "FATAL EXCEPTION" in log:
            raise RuntimeError("app crashed:\n" + log[-1500:])
        if not adb("shell", "pidof", APP).strip() and time.time() - t0 > 20:
            raise RuntimeError("the app stopped (killed by the system?) before finishing")
    raise TimeoutError(f"no '{done}' after {timeout} s")


def push(local: Path, name: str | None = None):
    adb("push", str(local), f"{PHONE_DIR}/{name or local.name}", timeout=600)


def pull_jsonl(name: str) -> list[dict]:
    text = adb("shell", "cat", f"{PHONE_DIR}/{name}")
    return [json.loads(l) for l in text.splitlines() if l.strip().startswith("{")]


# ------------------------------------------------------------------ suites
def suite_plans(a):
    if not ET_PY.exists() or run([str(ET_PY), "-c", "import torch"], timeout=120)[0] != 0:
        return Result("plans", "SKIP", f"no Python with the model's PyTorch at {ET_PY} (set ANULM_ET_PY)")
    sets = ["commands.jsonl", "heldout.jsonl", "questions.jsonl", "safety.jsonl", "spoken.jsonl", "hinglish.jsonl", "gaps.jsonl"]
    code, out = run([str(ET_PY), "-X", "utf8", str(MOBILE / "agent/agent.py"), *sets], timeout=3600,
                    env={"PYTHONIOENCODING": "utf-8"})
    m = re.search(r"plans with the right tools: (\d+)/(\d+)", out)
    if not m:
        return Result("plans", "FAIL", "agent.py did not finish", [out[-2000:]])
    ok, n = int(m.group(1)), int(m.group(2))
    misses = [l for l in out.splitlines() if l.startswith("XX ")]
    # Same plans as the app's golden file (what the JVM test and the phone replay)?
    golden = {json.loads(l)["id"]: json.loads(l)["plan"] for l in open(MOBILE / "android/app/src/main/assets/agent_golden.jsonl", encoding="utf-8")}
    now = {json.loads(l)["id"]: json.loads(l)["plan"] for l in open(MOBILE / "agent/out/pc_plans.jsonl", encoding="utf-8")}
    drift = [i for i in golden if json.dumps(golden[i], sort_keys=True) != json.dumps(now.get(i), sort_keys=True)]
    status = "PASS" if ok == n and not drift else "FAIL"
    return Result("plans", status, f"{ok}/{n} right tools; {len(drift)} plans differ from the app's golden file",
                  misses + [f"differs from golden: {i}" for i in drift])


def suite_unit(a):
    gradlew = MOBILE / "android/gradlew.bat"
    code, out = run([str(gradlew), "-q", "testDebugUnitTest"], timeout=1800, env=gradle_env(), cwd=MOBILE / "android")
    tests = fails = 0
    details = []
    for x in (MOBILE / "android/app/build/test-results/testDebugUnitTest").glob("*.xml"):
        r = ET.parse(x).getroot()
        tests += int(r.get("tests", 0)); fails += int(r.get("failures", 0)) + int(r.get("errors", 0))
        for tc in r.iter("testcase"):
            f = tc.find("failure")
            if f is not None:
                details.append(f"{tc.get('name')}: {f.get('message', '')[:300]}")
    if tests == 0:
        return Result("unit", "FAIL", "no test results (build failed?)", [out[-2000:]])
    return Result("unit", "PASS" if fails == 0 and code == 0 else "FAIL", f"{tests - fails}/{tests} tests pass", details)


def suite_agent(a):
    log = phone_run(["--ez", "agent", "true"], "AGENT DONE", 900)
    m = re.search(r"AGENT DONE same (\d+)/(\d+)", log)
    ok, n = int(m.group(1)), int(m.group(2))
    rows = pull_jsonl("agent.out.jsonl")
    bad = [f"{r.get('id')}: {r.get('q')}" for r in rows if r.get("same") is False][:20]
    # With a model that writes its own tool calls, the phone also plans every golden message the
    # way the app really does; those misses are listed (the gate stays on the label path for now).
    live = re.search(r"AGENT LIVE same (\d+)/(\d+)", log)
    summary = f"{ok}/{n} plans match the PC"
    if live:
        summary += f"; live tool-call path {live.group(1)}/{live.group(2)}"
        bad += [f"live: {r.get('id')}: {r.get('q')} -> {[s.get('tool') or s.get('kind') for s in r.get('live_plan', [])]}"
                for r in rows if r.get("live_same") is False][:20]
    return Result("agent", "PASS" if ok == n else "FAIL", summary, bad)


def suite_answers(a):
    rows = [json.loads(l) for l in open(HERE / "smoke.jsonl", encoding="utf-8")]
    f = OUT / "smoke_in.jsonl"
    f.write_text("".join(json.dumps({"id": r["id"], "q": r["q"]}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    push(f, "smoke.jsonl")
    phone_run(["--es", "script", "smoke.jsonl"], "SCRIPT DONE", 1800)
    got = {r["id"]: r for r in pull_jsonl("smoke.jsonl.out.jsonl")}
    ok, known, details = 0, 0, []
    for r in rows:
        g = got.get(r["id"], {})
        # An empty reading answer means the app shows the source passage instead: judge its id too.
        ans = ((g.get("answer") or "") + " " + " ".join(g.get("passages") or [])).lower()
        why = []
        if "error" in g or not g:
            why.append(f"error {g.get('error', 'no output')}")
        if r.get("mode") and g.get("mode") not in r["mode"].split("|"):
            why.append(f"answered as {g.get('mode')}, want {r['mode']}")
        if r.get("has") and not any(w.lower() in ans for w in r["has"]):
            why.append(f"none of {r['has']} in the answer")
        if r.get("not") and any(w.lower() in ans for w in r["not"]):
            why.append(f"answer contains {r['not']}")
        if r.get("nonempty") and len(ans.strip()) < 20:
            why.append("no real answer")
        if g.get("ms", 0) > r.get("max_ms", 30000):
            why.append(f"took {g.get('ms')} ms")
        if r.get("known"):                  # a known gap: reported, not counted
            known += 1
            details.append(f"{'fixed? ' if not why else 'known '}{r['id']} {r['q'][:45]:45} [{g.get('mode')}] "
                           + ("; ".join(why) + " -- " + r["known"] if why else "now right: drop 'known'"))
            continue
        ok += not why
        details.append(f"{'ok ' if not why else 'XX '}{r['id']} {r['q'][:45]:45} [{g.get('mode')} {g.get('ms')} ms] "
                       + ("; ".join(why) if why else (g.get("answer") or "")[:80].replace("\n", " ")))
    n = len(rows) - known
    return Result("answers", "PASS" if ok == n else "FAIL",
                  f"{ok}/{n} smoke questions right" + (f"; {known} known gap(s) listed" if known else ""), details)


def suite_speech(a):
    from anulm.eval.eval_speech import wer
    clips = {json.loads(l)["id"]: json.loads(l) for l in open(MOBILE / "speech/out/clips.jsonl", encoding="utf-8")}
    media = ROOT / "examples/samples/media"
    stress = HERE / "stress/media"
    rows = [{"id": i, "wav": f"{i}.wav"} for i in clips]
    # The Hindi clips again through the app's Hindi ear (indic-lekhan), which a Hindi voice turn uses.
    rows += [{"id": f"{i}#ear", "wav": f"{i}.wav", "ear": "hindi"} for i, c in clips.items() if c["lang"] == "hi"]
    for i in clips:
        push(media / f"{i}.wav")
    for i in ("silence-3s", "noise-3s"):
        if (stress / f"{i}.wav").exists():
            push(stress / f"{i}.wav"); rows.append({"id": i, "wav": f"{i}.wav"})
    f = OUT / "check_asr.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    push(f)
    phone_run(["--es", "asr", "check_asr.jsonl"], "ASR DONE", 1800)
    got = {r["id"]: r for r in pull_jsonl("check_asr.jsonl.out.jsonl")}
    res, details, status = {}, [], "PASS"
    for lang in ("en", "hi"):
        e = n = 0
        for i, c in clips.items():
            if c["lang"] == lang:
                x, y = wer(c["reference"], got.get(i, {}).get("hyp", ""))
                e += x; n += y
        res[lang] = 100 * e / max(n, 1)
        if res[lang] > LIMITS[f"wer_{lang}"]:
            status = "FAIL"; details.append(f"{lang} WER {res[lang]:.1f}% > {LIMITS[f'wer_{lang}']}%")
    e = n = 0
    ears = {r.get("ear") for k, r in got.items() if k.endswith("#ear")}
    for i, c in clips.items():
        if c["lang"] == "hi" and f"{i}#ear" in got:
            x, y = wer(c["reference"], got[f"{i}#ear"].get("hyp", ""))
            e += x; n += y
    ear_hi = f"; Hindi with the app's Hindi ear {100 * e / max(n, 1):.1f}%" if n and ears == {"indic-lekhan"} else \
        ("; Hindi ear not on the phone" if n else "")
    for i in ("silence-3s", "noise-3s"):
        if i in got and got[i].get("hyp"):
            status = "FAIL"; details.append(f"{i}: wrote {got[i]['hyp']!r} (should be nothing)")
    errs = [i for i, r in got.items() if "error" in r]
    if errs:
        status = "FAIL"; details.append(f"errors: {errs}")
    return Result("speech", status, f"WER English {res['en']:.1f}%, Hindi {res['hi']:.1f}% (model's ear){ear_hi}; silence/hiss give no text: "
                  f"{'yes' if not any('should be nothing' in d for d in details) else 'NO'}", details)


def suite_photos(a):
    demo = [json.loads(l) for l in open(MOBILE / "vision/out/look_demo.jsonl", encoding="utf-8")]
    media = ROOT / "examples/samples/media"
    for r in demo:
        push(media / r["image"])
    rows = list(demo)
    big = HERE / "stress/media/look-caption-04-50mp.jpg"
    if big.exists():
        push(big); rows.append({"id": "photo-50mp", "image": big.name, "q": ""})
    f = OUT / "check_look.jsonl"
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    push(f)
    phone_run(["--es", "look", "check_look.jsonl"], "LOOK DONE", 1800)
    got = pull_jsonl("check_look.jsonl.out.jsonl")
    errs = [f"{r['id']}: {r['error'][:200]}" for r in got if "error" in r]
    secs = [(r.get("prep_ms", 0) + r.get("enc_ms", 0) + r.get("dec_ms", 0)) / 1000 for r in got if "error" not in r]
    slow = max(secs) if secs else 0
    ok = len(got) == len(rows) and not errs and slow <= LIMITS["photo_s"]
    details = errs + [f"{r['id']}: {(r.get('hyp') or '')[:90]}" for r in got if "error" not in r]
    return Result("photos", "PASS" if ok else "FAIL",
                  f"{len(got) - len(errs)}/{len(rows)} photos answered (incl. a 50 MP one); slowest {slow:.1f} s", details)


def suite_api(a):
    base = a.api.rstrip("/")
    key = os.environ.get("ANULM_API_KEY")
    hdr = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body else None, headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    details, fails = [], 0
    s, h = call("/health")
    details.append(f"health {s} {h}"); fails += s != 200
    s, m = call("/v1/models")
    ids = [x["id"] for x in m.get("data", [])]
    details.append(f"models {s}: {ids}"); fails += s != 200
    chat = next((i for i in ids if "omni" in i), None) or next((i for i in ids if "chat" in i), None)
    s, c = call("/v1/chat/completions", {"model": chat, "messages": [{"role": "user", "content": "What is UPI?"}], "max_tokens": 40})
    text = (c.get("choices") or [{}])[0].get("message", {}).get("content", "")
    details.append(f"chat {s}: {text[:100]!r}"); fails += s != 200 or not text.strip()
    tools = [{"type": "function", "function": {"name": "set_timer", "description": "Start a countdown timer",
              "parameters": {"type": "object", "properties": {"duration": {"type": "string"}}, "required": ["duration"]}}}]
    s, c = call("/v1/chat/completions", {"model": chat, "messages": [{"role": "user", "content": "Set a timer for 10 minutes"}],
                                         "tools": tools})
    calls = (c.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
    tool_ok = s == 200 and calls and calls[0]["function"]["name"] == "set_timer"
    details.append(f"tool call {s}: {calls or c}")
    fails += not tool_ok
    return Result("api", "PASS" if not fails else "FAIL", f"{4 - fails}/4 API checks (health, models, chat, tool call)", details)


def suite_model_tools(a):
    """The 65 commands no rule caught on 2026-12-10 (model_tools.jsonl), through the app's own path:
    a plan card counts its tools, a CALC answer counts as calculator, any other answer as answer."""
    rows = [json.loads(l) for l in open(HERE / "model_tools.jsonl", encoding="utf-8")]
    f = OUT / "mt_in.jsonl"
    f.write_text("".join(json.dumps({"id": r["id"], "q": r["q"]}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    push(f, "model_tools.jsonl")
    phone_run(["--es", "script", "model_tools.jsonl"], "SCRIPT DONE", 1800)
    got = {r["id"]: r for r in pull_jsonl("model_tools.jsonl.out.jsonl")}
    ok, details, ms = 0, [], []
    for r in rows:
        g = got.get(r["id"], {})
        kind = "+".join(g.get("tools") or []) if g.get("mode") == "act" else \
            "calculator" if g.get("mode") == "calc" else ("error" if "error" in g or not g else "answer")
        ms.append(g.get("ms", 0))
        hit = kind == r["gold"]
        ok += hit
        if not hit:
            details.append(f"XX {r['id']} {r['q'][:50]:50} -> {kind}, want {r['gold']}")
    ms.sort()
    return Result("model_tools", "PASS" if ok >= len(rows) - 2 else "FAIL",
                  f"{ok}/{len(rows)} right tool; median {ms[len(ms) // 2]} ms, max {ms[-1]} ms", details)


SUITES = {"plans": suite_plans, "unit": suite_unit, "agent": suite_agent, "answers": suite_answers,
          "model_tools": suite_model_tools, "speech": suite_speech, "photos": suite_photos, "api": suite_api}
PHONE = {"agent", "answers", "model_tools", "speech", "photos"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated suites: " + ",".join(SUITES))
    ap.add_argument("--api", help="base URL of a running AnuLM API, e.g. http://127.0.0.1:8000")
    ap.add_argument("--install", action="store_true", help="build and install the debug app first")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else [n for n in SUITES if n != "api" or a.api]
    OUT.mkdir(exist_ok=True)
    if a.install:
        code, out = run([str(MOBILE / "android/gradlew.bat"), "-q", "assembleDebug"], env=gradle_env(), cwd=MOBILE / "android")
        print(adb("install", "-r", str(MOBILE / "android/app/build/outputs/apk/debug/app-debug.apk"), timeout=600).strip()[-200:])
    why_not = phone_ready() if PHONE & set(names) else None
    results = []
    for n in names:
        t0 = time.time()
        print(f"--- {n} ...", flush=True)
        if n in PHONE and why_not:
            r = Result(n, "SKIP", why_not)
        elif n == "api" and not a.api:
            r = Result(n, "SKIP", "no --api URL")
        else:
            try:
                r = SUITES[n](a)
            except Exception as e:  # a suite that breaks is a failure, with the reason
                r = Result(n, "FAIL", f"{type(e).__name__}: {str(e)[:300]}")
        r.summary += f" ({time.time() - t0:.0f} s)"
        print(r.row(), flush=True)
        results.append(r)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    md = ["# AnuLM check " + time.strftime("%Y-%m-%d %H:%M"), "", "| Suite | Result | Summary |", "|---|---|---|"]
    md += [r.row() for r in results]
    for r in results:
        if r.details:
            md += ["", f"## {r.name}", "", *[f"    {d}" for d in r.details]]
    (OUT / f"check_{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / f"check_{stamp}.json").write_text(json.dumps([r.__dict__ for r in results], ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + "\n".join(md[:4 + len(results)]))
    print(f"\nreport: {OUT / f'check_{stamp}.md'}")
    sys.exit(1 if any(r.status == "FAIL" for r in results) else 0)


if __name__ == "__main__":
    main()
