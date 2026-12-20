"""v22 tool-choice rows: countdowns asked for with the same verbs as alarms and reminders ("start a 20 minute countdown", "start an alarm for 6").

Model v22 sent half of the v17 set's English and Hindi countdowns to set_reminder or set_alarm, and v23 (more weight on the same rows) still a third.
The plain countdown is rare in training: 48 English and 48 Hindi rows against 96 Hinglish. Here verbs, names for a countdown and places for the span
are joined, and each verb is also used with a clock time (set_alarm) and with a clock time and a task (set_reminder).

Same leak rules as v21, against the v16, v17, v18, v20 and v21 validation sets. The held-out countdown sentences themselves ("Set a countdown: ...",
"उल्टी गिनती ... की", "एक काउंटडाउन चाहिए ...") stay held out. Validation = one template in four. Train = v21 train + the new train rows.

  python -X utf8 experiments/toolkit/build_toolchoice_v22.py
"""
from __future__ import annotations

import collections
import difflib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_toolchoice_v16 as B  # noqa: E402
import build_toolchoice_v17 as V17  # noqa: E402
import build_toolchoice_v18 as V18  # noqa: E402
import build_toolchoice_v20 as V20  # noqa: E402
import build_toolchoice_v21 as V21  # noqa: E402

SEED, OUT = 221, B.OUT
# language: verbs, timer phrases, alarm phrases, reminder phrases ({v} is the verb)
PARTS = {
    "en": (["start", "put on", "run", "switch on", "fix", "begin", "make", "turn on"],
           ["{v} a {dur} countdown", "{v} the countdown clock for {dur}", "{v} a countdown that ends in {dur}", "I need {dur} timed, {v} a countdown", "{v} a kitchen timer, {dur}", "for my maths practice {v} a {dur} countdown", "{v} a timer of {dur} for the rice"],
           ["{v} an alarm for {time}", "{v} a wake-up alarm, {time}", "I get up at {time}, {v} an alarm"],
           ["{v} a reminder for {time} to {rtext}", "{v} a reminder: {rtext}, at {time}"]),
    "hi": (["चलाओ", "चला दो", "लगाओ", "शुरू कर दो", "चालू कर दो", "रख दो", "लगा देना", "शुरू करना"],
           ["{dur} वाली उल्टी गिनती {v}", "पढ़ाई के लिए {dur} की उल्टी गिनती {v}", "चावल पक रहे हैं, {dur} का काउंटडाउन {v}", "{dur} का समय गिनना है, काउंटडाउन {v}", "काउंटडाउन {v}, समय {dur}", "खेल के लिए {dur} की उल्टी गिनती {v}", "{dur} का किचन टाइमर {v}"],
           ["{time} का अलार्म {v}", "सुबह उठना है, {time} का अलार्म {v}", "अलार्म {v}, समय {time}"],
           ["{time} का रिमाइंडर {v}, {rtext} है", "{rtext} है, {time} का रिमाइंडर {v}"]),
    "hinglish": (["chalao", "chala do", "lagao", "shuru kar do", "chalu kar do", "rakh do", "laga dena", "shuru karna"],
                 ["{dur} wali ulti ginti {v}", "padhai ke liye {dur} ki ulti ginti {v}", "chawal pak rahe hain, {dur} ka countdown {v}", "{dur} ka samay ginna hai, countdown {v}", "{dur} ka kitchen timer {v}"],
                 ["{time} ka alarm {v}", "subah uthna hai, {time} ka alarm {v}", "alarm {v}, time {time}"],
                 ["{time} ka reminder {v}, {rtext} hai", "{rtext} hai, {time} ka reminder {v}"]),
}
KEEP = {"en": (40, 12, 12), "hi": (40, 12, 12), "hinglish": (16, 8, 8)}      # templates of each kind
PER = {**B.PER, "timer": 8, "alarm_c": 8, "rem_c": 8}


def templates():
    r, out = random.Random(SEED), []
    for lang, (verbs, *groups) in PARTS.items():
        for (kind, tool, args), phrases, n in zip((("timer", "set_timer", V18.D), ("alarm_c", "set_alarm", V18.AL), ("rem_c", "set_reminder", V18.RE)), groups, KEEP[lang]):
            joined = [p.replace("{v}", v) for p in phrases for v in verbs]
            r.shuffle(joined)
            out += [(kind, lang, tool, t[0].upper() + t[1:] if lang == "en" else t, args) for t in joined[:n]]
    return out


T22 = templates()


def build22(drop):
    saved = B.T, B.SEED, B.PER
    B.T, B.SEED, B.PER = T22, SEED, PER
    try:
        tr, va = B.build(drop)
    finally:
        B.T, B.SEED, B.PER = saved
    for x in tr + va:
        x["gen"] = "build_toolchoice_v22"
    return tr, va


def main():
    read = lambda f: [json.loads(x) for x in open(OUT / f"toolchoice_{f}.jsonl", encoding="utf-8")]
    vals = [x for n in ("v16", "v17", "v18", "v20", "v21") for x in read(f"{n}_validation")]
    tables = {"build_toolchoice_v16": B.T, "build_toolchoice_v17": V17.T17, "build_toolchoice_v18": V18.T18, "build_toolchoice_v20": V20.T20, "build_toolchoice_v21": V21.T21}
    held = sorted({V17.skel(tables[x["gen"]][x["tmpl"]][3]) for x in vals})
    near = lambda a, b, lim: (m := difflib.SequenceMatcher(None, a, b)).real_quick_ratio() >= lim and m.quick_ratio() >= lim and m.ratio() >= lim
    msgs_v, runs_v = [B.norm(x["message"]) for x in vals], set().union(*(V17.runs(x["message"]) for x in vals))
    drop = {i for i, t in enumerate(T22) if any(near(V17.skel(t[3]), h, .7) for h in held)}
    print("templates", len(T22), "| near a held-out template:", len(drop), [T22[i][3] for i in sorted(drop)][:12])
    tr, va = build22(drop)
    msgs = sorted({x["message"] for x in tr + va})
    lc = B.leak_check(msgs)
    why = {m: "eval" for m in [h[1] for h in lc["hits"] + B.contains_eval(msgs)]}
    why |= {m: "validation" for m in msgs if V17.runs(m) & runs_v or any(near(B.norm(m), v, .85) for v in msgs_v)}
    per, bad = collections.Counter(x["tmpl"] for x in tr + va), collections.Counter(x["tmpl"] for x in tr + va if x["message"] in why)
    whole = {i for i, n in bad.items() if n >= per[i] / 5}              # the sentence itself is a test sentence: drop it all
    print("messages too close", collections.Counter(why.values()), "| templates dropped whole:", len(whole), [T22[i][3] for i in sorted(whole)])
    tr, va = ([x for x in rows if x["tmpl"] not in whole and x["message"] not in why] for rows in (tr, va))
    drop |= whole
    msgs = sorted({x["message"] for x in tr + va})
    lc = B.leak_check(msgs)                                             # again, on what is kept
    assert not lc["hits"] and not B.contains_eval(msgs)
    print(f"leak check: {len(msgs)} messages vs {lc['n_eval']} eval/test strings, highest edit similarity {lc['max_sim'][0]:.3f}")
    train = read("v21_train") + tr
    random.Random(SEED + 1).shuffle(train)
    for name, rows in (("train", train), ("validation", va)):
        with open(OUT / f"toolchoice_v22_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    count = lambda rows: dict(collections.Counter((x["kind"], x["lang"]) for x in rows))
    print("templates kept", len(T22) - len(drop), "| train", len(train), "new", len(tr), count(tr), "| validation", len(va), count(va))
    print("tools in train", collections.Counter(x["tool"] for x in train).most_common())


if __name__ == "__main__":
    main()
