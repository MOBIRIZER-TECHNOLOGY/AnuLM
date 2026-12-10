"""Score the phone's stress runs (make_stress.py inputs).

Speech: word error rate per condition and language; what the model writes for silence and noise;
long clips; and whether spoken commands with background talk still get the same tool and arguments
as the clean recording (planned with agent.py's rules, the same code as the app).
Images: whether each harder version still gives the same answer as the original picture, and time.

    python -X utf8 mobile/eval/stress/score_stress.py
"""
import collections
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mobile/agent"))
from anulm.eval.eval_speech import wer  # noqa: E402
import agent as A  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


lines = []


def say(s=""):
    print(s)
    lines.append(s)


clips = {r["id"]: r for r in load(HERE / "clips.jsonl")}
out = {r["id"]: r for r in load(HERE / "phone_asr.out.jsonl")}
say("## Speech (phone)\n")
say(f"{len(out)}/{len(clips)} clips ran; errors: {sum('error' in r for r in out.values())}\n")
say("| Condition | English WER | Hindi WER | Median time per clip |")
say("|---|---|---|---|")
by = collections.defaultdict(lambda: [0, 0])
times = collections.defaultdict(list)
for i, c in clips.items():
    if not c["reference"] or i not in out or c["kind"].startswith("command"):
        continue
    e, n = wer(c["reference"], out[i].get("hyp", ""))
    by[(c["kind"], c["lang"])][0] += e
    by[(c["kind"], c["lang"])][1] += n
    r = out[i]
    times[c["kind"]].append((r.get("mel_ms", 0) + r.get("enc_ms", 0) + r.get("dec_ms", 0)) / 1000)
for kind in ["clean", "babble 10 dB", "babble 0 dB", "quiet -25 dB", "8 kHz line", "long 28 s", "over 30 s"]:
    f = lambda l: f"{100 * by[(kind, l)][0] / by[(kind, l)][1]:.1f}%" if by[(kind, l)][1] else "-"
    say(f"| {kind} | {f('en')} | {f('hi')} | {st.median(times[kind]):.1f} s |")
say()
for i in ("silence-3s", "noise-3s"):
    say(f"- {clips[i]['kind']}: wrote {out.get(i, {}).get('hyp', '')!r}")
for i in ("long-en-45s", "long-hi-45s"):
    h = out.get(i, {}).get("hyp", "")
    say(f"- {i} ({clips[i]['seconds']} s, longer than 30 s): {len(h.split())} words written; "
        f"reference has {len(clips[i]['reference'].split())}")

say("\n### Spoken commands with background talk (10 dB)\n")
clean = {r["id"]: r["hyp"] for r in load(ROOT / "mobile/agent/voice/phone_say.jsonl")}


def plan(q):
    t = A.rule_tool(q)
    return t, (A.args_for(t, q) if t else None)


same_tool = same_args = 0
rows = []
for cid, q in clean.items():
    noisy = out.get(f"c-{cid}-snr10", {}).get("hyp", "")
    a, b = plan(q), plan(noisy)
    same_tool += a[0] == b[0]
    same_args += a == b
    rows.append(f"- {cid}: clean `{q}` → noisy `{noisy}` {'same' if a == b else ('same tool' if a[0] == b[0] else 'DIFFERENT')}")
say(f"Same tool {same_tool}/{len(clean)}; same tool and arguments {same_args}/{len(clean)}.\n")
say("\n".join(rows))

say("\n## Images (phone)\n")
look = {r["id"]: r for r in load(HERE / "look.jsonl")}
lo = {r["id"]: r for r in load(HERE / "phone_look.out.jsonl")} if (HERE / "phone_look.out.jsonl").exists() else {}
say(f"{len(lo)}/{len(look)} images ran; errors: {sum('error' in r for r in lo.values())}\n")
if lo:
    key = "hyp"
    stem = lambda i: i.rsplit("-", 1)[0]
    same = collections.Counter(); tot = collections.Counter(); tm = collections.defaultdict(list)
    for i, r in lo.items():
        v = look[i]["variant"]
        tm[v].append((r.get("prep_ms", 0) + r.get("enc_ms", 0) + r.get("dec_ms", 0)) / 1000)
        o = lo.get(stem(i) + "-orig")
        if v != "orig" and o is not None and v not in ("12 MP", "screenshot PNG"):
            tot[v] += 1; same[v] += r.get(key) == o.get(key)
    say("| Version | Same answer as the original | Median time |")
    say("|---|---|---|")
    for v in tm:
        say(f"| {v} | {f'{same[v]}/{tot[v]}' if tot[v] else '-'} | {st.median(tm[v]):.1f} s |")
    say("\nExamples (caption of the original, then the dark and rotated versions):")
    for s in ("look-caption-01", "look-caption-05"):
        for v in ("orig", "dark", "rot90"):
            r = lo.get(f"{s}-{v}")
            if r:
                say(f"- {s}-{v}: {r.get(key)!r}")
(HERE / "RESULTS.md").write_text("# Multimodal stress test on the phone (OPPO CPH2681, 3.7 GB RAM)\n\n"
                                 "Made by `make_stress.py`, scored by `score_stress.py`.\n\n" + "\n".join(lines) + "\n",
                                 encoding="utf-8")
