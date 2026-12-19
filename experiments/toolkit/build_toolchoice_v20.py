"""v20 tool-choice rows: "ring in 20 minutes" / "ring at 5" / "ring at 5 for the medicine", built from parts.

v19 misses 18% of v17's and 23% of v18's validation rows, all timers, mostly taken as set_alarm. v16-v18 wrote whole sentences and the
model learnt the sentences. Here the same actions (ring, buzz, signal ...) are joined to a span of time (set_timer), to a clock time
(set_alarm) and to a clock time with a task (set_reminder), so only the time words and the task tell the tools apart.

Same leak rules as v18, now against the v16, v17 and v18 validation sets; a template near a held-out one is dropped whole.
Validation = one template in four (new joins of known parts). Train = v18 train + the new train rows.

  python -X utf8 experiments/toolkit/build_toolchoice_v20.py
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

SEED, OUT = 201, B.OUT
# actions, span of time, clock time, countdown sentences; the Hindi and Hinglish verb comes last
PARTS = {
    "en": (["ring", "buzz me", "alert me", "play a sound", "give me a signal", "make the phone ring", "sound the bell", "call out to me", "blow a whistle", "nudge me"],
           ["in {dur}", "after {dur}", "{dur} from now", "when {dur} have gone by", "as soon as {dur} finish", "at the end of {dur}"],
           ["at {time}", "exactly at {time}", "when it is {time}", "as soon as it is {time}"],
           ["start a countdown for {dur}", "put {dur} on the clock", "count down {dur} for me", "begin a {dur} countdown", "time {dur} for me", "run the clock for {dur}", "keep track of {dur} and ring", "give me a countdown lasting {dur}"]),
    "hi": (["घंटी बजाना", "फ़ोन बजा देना", "अलर्ट देना", "सीटी बजाना", "मुझे सिग्नल देना", "ज़ोर से बजना", "घंटी सुना देना", "मुझे आवाज़ लगाना", "रिंग करना", "टन टन करना"],
           ["{dur} बाद", "{dur} के बाद", "अब से {dur} बाद", "{dur} गुज़रते ही", "जब {dur} हो जाएँ तब", "{dur} के अंत में"],
           ["{time} पर", "ठीक {time} पर", "जब {time} हो जाए तब", "{time} होते ही"],
           ["{dur} के लिए काउंटडाउन चलाओ", "{dur} नापना शुरू करो", "घड़ी में {dur} लगा दो", "{dur} की गिनती शुरू करो", "{dur} तक गिनो", "उल्टा गिनो {dur}", "मेरे लिए {dur} नाप दो", "काउंटडाउन {dur} का रखो"]),
    "hinglish": (["ghanti bajana", "phone baja dena", "alert dena", "seeti bajana", "mujhe signal dena", "zor se bajna", "ghanti suna dena", "mujhe awaaz lagana", "ring karna", "buzz karna"],
                 ["{dur} baad", "{dur} ke baad", "ab se {dur} baad", "{dur} guzarte hi", "jab {dur} ho jaye tab", "{dur} ke end me"],
                 ["{time} pe", "theek {time} par", "jab {time} ho jaye tab", "{time} hote hi"],
                 ["{dur} ke liye countdown chalao", "{dur} naapna shuru karo", "ghadi me {dur} laga do", "{dur} ki ginti shuru karo", "{dur} tak gino", "ulta gino {dur}", "mere liye {dur} naap do", "countdown {dur} ka rakho"]),
}
TASK = {"en": ["{a} {t} so I remember to {rtext}", "{t}, {a} to {rtext}"], "hi": ["{rtext} है, {t} {a}", "{t} {a}, {rtext} है"], "hinglish": ["{rtext} hai, {t} {a}", "{t} {a}, {rtext} hai"]}
PER = {**B.PER, "timer": 4, "alarm_c": 4, "rem_c": 4}


def templates():
    r, out = random.Random(SEED), []
    for lang, (acts, spans, clocks, counts) in PARTS.items():
        join = (lambda a, t: r.choice([f"{a} {t}", f"{t}, {a}"])) if lang == "en" else (lambda a, t: f"{t} {a}")
        timer = [join(a, s) for a in acts for s in spans]
        alarm = [join(a, c) for a in acts for c in clocks]
        tasks = [f.replace("{a}", a).replace("{t}", c) for a in acts for c in clocks for f in TASK[lang]]
        r.shuffle(timer), r.shuffle(alarm), r.shuffle(tasks)
        out += [("timer", lang, "set_timer", t, V18.D) for c in zip(timer, counts * 9) for t in c if t not in [x[3] for x in out]]
        out += [("alarm_c", lang, "set_alarm", t, V18.AL) for t in alarm[:26]] + [("rem_c", lang, "set_reminder", t, V18.RE) for t in tasks[:22]]
    return list({t[3]: t for t in out}.values())


T20 = templates()


def build20(drop):
    saved = B.T, B.SEED, B.PER
    B.T, B.SEED, B.PER = T20, SEED, PER
    try:
        tr, va = B.build(drop)
    finally:
        B.T, B.SEED, B.PER = saved
    for x in tr + va:
        x["gen"] = "build_toolchoice_v20"
    return tr, va


def main():
    read = lambda f: [json.loads(x) for x in open(OUT / f"toolchoice_{f}.jsonl", encoding="utf-8")]
    vals = [x for n in ("v16", "v17", "v18") for x in read(f"{n}_validation")]
    tables = {"build_toolchoice_v16": B.T, "build_toolchoice_v17": V17.T17, "build_toolchoice_v18": V18.T18}
    held = sorted({V17.skel(tables[x["gen"]][x["tmpl"]][3]) for x in vals})
    near = lambda a, b, lim: (m := difflib.SequenceMatcher(None, a, b)).real_quick_ratio() >= lim and m.quick_ratio() >= lim and m.ratio() >= lim
    msgs_v, runs_v = [B.norm(x["message"]) for x in vals], set().union(*(V17.runs(x["message"]) for x in vals))
    drop = {i for i, t in enumerate(T20) if any(near(V17.skel(t[3]), h, .6) for h in held)}
    print("templates", len(T20), "| near a held-out template:", len(drop))
    while True:
        tr, va = build20(drop)
        bad = {x["tmpl"] for x in tr + va if V17.runs(x["message"]) & runs_v or any(near(B.norm(x["message"]), m, .8) for m in msgs_v)}
        if not bad:                                   # the slow check against every eval set, once the quick ones pass
            msgs = sorted({x["message"] for x in tr + va})
            lc, of = B.leak_check(msgs), {x["message"]: x["tmpl"] for x in tr + va}
            bad = {of[h[1]] for h in lc["hits"] + B.contains_eval(msgs)}
        if not bad:
            break
        drop |= bad
        print("dropped for their messages:", len(bad))
    print(f"leak check: {len(msgs)} messages vs {lc['n_eval']} eval/test strings, highest edit similarity {lc['max_sim'][0]:.3f}")
    train = read("v18_train") + tr
    random.Random(SEED + 1).shuffle(train)
    for name, rows in (("train", train), ("validation", va)):
        with open(OUT / f"toolchoice_v20_{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    count = lambda rows: dict(collections.Counter((x["kind"], x["lang"]) for x in rows))
    print("templates kept", len(T20) - len(drop), "| train", len(train), "new", len(tr), count(tr), "| validation", len(va), count(va))


if __name__ == "__main__":
    main()
