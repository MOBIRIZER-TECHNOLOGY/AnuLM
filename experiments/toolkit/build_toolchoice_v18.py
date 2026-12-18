"""v18 tool-choice rows: more ways to ask for a countdown, plus alarm / reminder contrasts.

v17 on its validation set (18 Dec): 66.5% (147/221). Every miss is a timer: a countdown taken as set_reminder
(27), set_alarm (26) or answer (17), e.g. "set a countdown ten minutes" -> set_reminder, "<n> मिनट बाद घंटी बजा
देना" -> set_alarm, "ulti ginti <n> ki laga do" -> answer. The model ties the tool to the trained sentence frames,
not to the rule: a span of time from now (n minutes / seconds / hours) is a timer; a clock time is an alarm; a
thing to do is a reminder. v18 adds new frames for the countdown words (countdown, उल्टी गिनती, ulti ginti,
घंटी / ghanti / beep / ring, "when <n> are up / over") and contrast rows where the same words come with a clock
time (alarm) or a task (reminder).

No leak into any validation set: a new template is dropped whole if, fillers removed, it is within difflib ratio
0.6 of a held-out v16 OR v17 template, or any of its messages is within 0.8 of, or shares a 5-word run with, a v16
or v17 validation message. Then the eval/test leak check of v16 (build_toolkit_v13.leak_check + contains_eval).
v18 validation = one new template in four (per kind and language). Train = v17 train + the new train rows.

  python -X utf8 experiments/toolkit/build_toolchoice_v18.py
"""
from __future__ import annotations

import difflib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_toolchoice_v16 as B  # noqa: E402
import build_toolchoice_v17 as V17  # noqa: E402

SEED = 181
OUT = B.OUT
D = {"duration": "dur"}
AL = {"time": "time"}
RE = {"text": "rtext", "time": "time"}

T18 = [
    # --- timer: set_timer, countdown words in new frames
    ("timer", "en", "set_timer", "I need a countdown of {dur}", D),
    ("timer", "en", "set_timer", "Can you run a countdown, {dur} long", D),
    ("timer", "en", "set_timer", "Beep when {dur} have passed", D),
    ("timer", "en", "set_timer", "Tell me once {dur} is over", D),
    ("timer", "en", "set_timer", "Ring the bell after {dur}", D),
    ("timer", "en", "set_timer", "Count {dur} down to zero", D),
    ("timer", "en", "set_timer", "Make a sound in {dur}", D),
    ("timer", "en", "set_timer", "Start the clock, {dur} from now", D),
    ("timer", "hi", "set_timer", "{dur} की उल्टी गिनती करके बताना", D),
    ("timer", "hi", "set_timer", "{dur} बीतने पर आवाज़ करना", D),
    ("timer", "hi", "set_timer", "{dur} के बाद बीप बजाना", D),
    ("timer", "hi", "set_timer", "अभी से {dur} गिनो और फिर घंटी बजाओ", D),
    ("timer", "hi", "set_timer", "{dur} पूरे हों तो आवाज़ देना", D),
    ("timer", "hi", "set_timer", "उल्टी गिनती लगाओ, {dur}", D),
    ("timer", "hi", "set_timer", "{dur} का काउंटडाउन शुरू कर दो", D),
    ("timer", "hi", "set_timer", "{dur} में घंटी बजनी चाहिए", D),
    ("timer", "hi", "set_timer", "मेरे लिए {dur} गिनकर बीप करो", D),
    ("timer", "hi", "set_timer", "{dur} खत्म होते ही बता देना", D),
    ("timer", "hi", "set_timer", "{dur} होते ही बेल बजा दो", D),
    ("timer", "hi", "set_timer", "एक काउंटडाउन चाहिए, {dur} वाला", D),
    ("timer", "hi", "set_timer", "{dur} निकलने पर मुझे आवाज़ देकर बताना", D),
    ("timer", "hinglish", "set_timer", "{dur} ki ulti ginti kar ke batana", D),
    ("timer", "hinglish", "set_timer", "{dur} beetne pe awaaz karna", D),
    ("timer", "hinglish", "set_timer", "{dur} ke baad beep bajana", D),
    ("timer", "hinglish", "set_timer", "abhi se {dur} gino phir ghanti bajao", D),
    ("timer", "hinglish", "set_timer", "{dur} pure hon to awaaz dena", D),
    ("timer", "hinglish", "set_timer", "countdown lagao {dur}", D),
    ("timer", "hinglish", "set_timer", "{dur} me ghanti bajni chahiye", D),
    ("timer", "hinglish", "set_timer", "ek countdown chahiye {dur} wala", D),
    ("timer", "hinglish", "set_timer", "{dur} hote hi bell bajana", D),
    ("timer", "hinglish", "set_timer", "ulti ginti chalu karo, {dur}", D),
    ("timer", "hinglish", "set_timer", "{dur} khatam hone pe bata dena", D),
    ("timer", "hinglish", "set_timer", "{dur} gin ke beep karo", D),
    # --- alarm contrast: the same words with a clock time
    ("alarm_c", "en", "set_alarm", "Ring the bell at {time}", AL),
    ("alarm_c", "en", "set_alarm", "Beep at {time} to wake me", AL),
    ("alarm_c", "hi", "set_alarm", "{time} बजे की घंटी लगा दो", AL),
    ("alarm_c", "hi", "set_alarm", "ठीक {time} पर जगाने वाली घंटी लगाओ", AL),
    ("alarm_c", "hinglish", "set_alarm", "{time} baje ki ghanti laga do", AL),
    ("alarm_c", "hinglish", "set_alarm", "theek {time} pe jagane wala alarm", AL),
    ("alarm_c", "hinglish", "set_alarm", "{time} pe beep karke utha dena", AL),
    # --- reminder contrast: a thing to do
    ("rem_c", "en", "set_reminder", "At {time} ring and remind me to {rtext}", RE),
    ("rem_c", "en", "set_reminder", "Ping me at {time}: {rtext}", RE),
    ("rem_c", "hi", "set_reminder", "{time} पर घंटी बजाकर {rtext} याद दिलाना", RE),
    ("rem_c", "hi", "set_reminder", "{time} पर बताना कि {rtext} है", RE),
    ("rem_c", "hinglish", "set_reminder", "{time} pe bata dena ki {rtext} hai", RE),
    ("rem_c", "hinglish", "set_reminder", "{time} pe ghanti baja ke {rtext} yaad dilana", RE),
    ("rem_c", "hinglish", "set_reminder", "{rtext} yaad rakhna, {time} pe bolna", RE),
]
PER = {**B.PER, "timer": 24, "alarm_c": 14, "rem_c": 14}


def build18(drop: set[int]):
    saved = B.T, B.SEED, B.PER
    B.T, B.SEED, B.PER = T18, SEED, PER
    try:
        tr, va = B.build(drop)
    finally:
        B.T, B.SEED, B.PER = saved
    for r in tr + va:
        r["gen"] = "build_toolchoice_v18"
    return tr, va


def main():
    v17_tr = [json.loads(l) for l in open(OUT / "toolchoice_v17_train.jsonl", encoding="utf-8")]
    vals = [json.loads(l) for n in ("v16", "v17") for l in open(OUT / f"toolchoice_{n}_validation.jsonl", encoding="utf-8")]
    held = sorted({V17.skel(B.T[r["tmpl"]][3]) for r in vals if r["gen"] == "build_toolchoice_v16"}
                  | {V17.skel(V17.T17[r["tmpl"]][3]) for r in vals if r["gen"] == "build_toolchoice_v17"})
    va_msgs = [B.norm(r["message"]) for r in vals]
    va_runs = set().union(*(V17.runs(r["message"]) for r in vals))
    print(f"held-out templates: {len(held)}; validation messages: {len(vals)}")

    drop: set[int] = set()
    for i, t in enumerate(T18):
        s = V17.skel(t[3])
        best = max(held, key=lambda h: difflib.SequenceMatcher(None, s, h).ratio())
        if difflib.SequenceMatcher(None, s, best).ratio() >= 0.6:
            print(f"  dropped template {i} (near held-out {best!r}): {t[3]!r}")
            drop.add(i)
    while True:
        tr, va = build18(drop)
        bad = set()
        for r in tr + va:
            n = B.norm(r["message"])
            if V17.runs(r["message"]) & va_runs or any(difflib.SequenceMatcher(None, n, m).ratio() >= 0.8 for m in va_msgs):
                bad.add(r["tmpl"])
        msgs = sorted({r["message"] for r in tr + va})
        lc = B.leak_check(msgs)
        lc["hits"] += B.contains_eval(msgs)
        of = {r["message"]: r["tmpl"] for r in tr + va}
        bad |= {of[h[1]] for h in lc["hits"]}
        if not bad:
            break
        for i in sorted(bad):
            print(f"  dropped template {i} {T18[i][0]}/{T18[i][1]}: {T18[i][3]!r}")
        drop |= bad
    print(f"leak check: {len(msgs)} new messages vs {lc['n_eval']} eval/test strings; max edit similarity "
          f"{lc['max_sim'][0]:.3f} ({lc['max_sim'][1]!r} ~ {lc['max_sim'][2]!r})")
    train = v17_tr + tr
    random.Random(SEED + 1).shuffle(train)
    for name, rows in (("train", train), ("validation", va)):
        with open(OUT / f"toolchoice_v18_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import collections
    c = collections.Counter((r["kind"], r["lang"]) for r in tr)
    cv = collections.Counter((r["kind"], r["lang"]) for r in va)
    print(f"train {len(train)} (v17 {len(v17_tr)} + new {len(tr)}); validation {len(va)}")
    print("new train:", dict(c)); print("validation:", dict(cv))
    print(f"templates kept {len(T18) - len(drop)} of {len(T18)}")


if __name__ == "__main__":
    main()
