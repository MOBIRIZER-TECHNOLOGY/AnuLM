"""v17 tool-choice rows: new wordings (mostly Hinglish) for set_timer, answer and datetime, with contrasts.

v16 on its validation set (18 Dec): 87.0%, but Hinglish 71.6%. 31 of its 46 misses are two held-out
Hinglish wordings: "<x> ke liye <n> minute ka countdown" (taken as set_reminder) and
"mujhe <c> ke baare me batao" (taken as unsupported). The model learnt the trained wordings, not the
choice. v17 adds many more wordings per kind, so the choice has to come from the meaning.

Two validation sets, both for choosing a checkpoint only:
  - toolchoice_v16_validation.jsonl, unchanged: the benchmark v16 was picked on.
  - toolchoice_v17_validation.jsonl: one new template in four (per kind and language), held out.

No leak into either: a new template is dropped whole if its template text is close to any held-out
v16 template (difflib ratio >= 0.6 after removing fillers) or any of its messages is close to a v16
validation message (ratio >= 0.8, or a shared 5-word run). The eval/test leak check of v16
(build_toolkit_v13.leak_check + contains_eval) runs on every message as before.

Train = v16 train rows + the new train rows. Same row format, helpers and seeding style as v16.

  python -X utf8 experiments/toolkit/build_toolchoice_v17.py
"""
from __future__ import annotations

import collections
import difflib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_toolchoice_v16 as B  # noqa: E402

SEED = 171
OUT = B.OUT

D = {"duration": "dur"}
T17 = [
    # --- timer: set_timer (new wordings)
    ("timer", "en", "set_timer", "Count down {dur} for my revision", D),
    ("timer", "en", "set_timer", "Put a {dur} timer on", D),
    ("timer", "en", "set_timer", "Start {dur} on the clock for this worksheet", D),
    ("timer", "en", "set_timer", "Set a countdown: {dur}", D),
    ("timer", "en", "set_timer", "Ring after {dur}, I'm doing homework", D),
    ("timer", "en", "set_timer", "Time my reading for {dur}", D),
    ("timer", "en", "set_timer", "Timer, {dur}, go", D),
    ("timer", "en", "set_timer", "Let me know when {dur} are up", D),
    ("timer", "hi", "set_timer", "{dur} का टाइमर लगा दो", D),
    ("timer", "hi", "set_timer", "अगले {dur} के लिए टाइमर चालू करो", D),
    ("timer", "hi", "set_timer", "रिवीजन के लिए {dur} की गिनती शुरू करो", D),
    ("timer", "hi", "set_timer", "{dur} बाद घंटी बजा देना", D),
    ("timer", "hi", "set_timer", "होमवर्क के लिए {dur} गिन दो", D),
    ("timer", "hi", "set_timer", "{dur} पूरे होने पर बताना, टाइमर लगाओ", D),
    ("timer", "hi", "set_timer", "मेरा {dur} का ब्रेक है, टाइमर चला दो", D),
    ("timer", "hi", "set_timer", "उल्टी गिनती {dur} की", D),
    ("timer", "hinglish", "set_timer", "{dur} ka timer laga do", D),
    ("timer", "hinglish", "set_timer", "timer {dur} pe set karo", D),
    ("timer", "hinglish", "set_timer", "{dur} tak padhna hai, timer chalu karo", D),
    ("timer", "hinglish", "set_timer", "agle {dur} ke liye timer on kar do", D),
    ("timer", "hinglish", "set_timer", "revision ke liye {dur} ki ginti shuru karo", D),
    ("timer", "hinglish", "set_timer", "countdown chalao {dur} ka", D),
    ("timer", "hinglish", "set_timer", "{dur} ki countdown laga do", D),
    ("timer", "hinglish", "set_timer", "ab se {dur} ka timer", D),
    ("timer", "hinglish", "set_timer", "mera {dur} ka break hai, timer chala do", D),
    ("timer", "hinglish", "set_timer", "homework ke {dur} gin do", D),
    ("timer", "hinglish", "set_timer", "{dur} baad ghanti baja dena", D),
    ("timer", "hinglish", "set_timer", "{dur} ka time do aur timer start karo", D),
    ("timer", "hinglish", "set_timer", "{dur} poore hone pe batana, timer lagao", D),
    ("timer", "hinglish", "set_timer", "sum karne ke liye {dur} count karo", D),
    ("timer", "hinglish", "set_timer", "exam practice hai, {dur} ka timer chahiye", D),
    ("timer", "hinglish", "set_timer", "ulti ginti {dur} ki laga do", D),
    # --- timer_calc: calculator (contrast, new wordings)
    ("timer_calc", "en", "calculator", "Convert {h} hours into minutes", {}),
    ("timer_calc", "en", "calculator", "Add {m} minutes and {m2} minutes", {}),
    ("timer_calc", "hi", "calculator", "{h} घंटे को मिनट में बदलो", {}),
    ("timer_calc", "hi", "calculator", "{m} मिनट और {m2} मिनट जोड़ो", {}),
    ("timer_calc", "hinglish", "calculator", "{h} ghante ko minute me badlo", {}),
    ("timer_calc", "hinglish", "calculator", "{m} minute aur {m2} minute jodo", {}),
    ("timer_calc", "hinglish", "calculator", "{d} din me {m} minute roz, total kitna", {}),
    ("timer_calc", "hinglish", "calculator", "{h} ghante kitne second hue", {}),
    # --- ans: answer (new wordings)
    ("ans", "en", "answer", "Teach me {c}", {}),
    ("ans", "en", "answer", "What does {c} mean", {}),
    ("ans", "en", "answer", "Summarise {c} for my exam", {}),
    ("ans", "en", "answer", "Help me understand {c}", {}),
    ("ans", "en", "answer", "Give me the main points of {c}", {}),
    ("ans", "en", "answer", "How does {c} work", {}),
    ("ans", "hi", "answer", "{c} का मतलब क्या है", {}),
    ("ans", "hi", "answer", "{c} के मुख्य बिंदु बताओ", {}),
    ("ans", "hi", "answer", "परीक्षा के लिए {c} समझाओ", {}),
    ("ans", "hi", "answer", "{c} कैसे काम करता है", {}),
    ("ans", "hi", "answer", "{c} वाला पाठ समझा दो", {}),
    ("ans", "hi", "answer", "{c} की परिभाषा लिखो", {}),
    ("ans", "hinglish", "answer", "{c} kya cheez hai", {}),
    ("ans", "hinglish", "answer", "{c} ka matlab kya hai", {}),
    ("ans", "hinglish", "answer", "{c} ki definition batao", {}),
    ("ans", "hinglish", "answer", "{c} ko detail me explain karo", {}),
    ("ans", "hinglish", "answer", "{c} pe thoda gyaan do", {}),
    ("ans", "hinglish", "answer", "{c} kaise kaam karta hai", {}),
    ("ans", "hinglish", "answer", "exam ke liye {c} ka answer likho", {}),
    ("ans", "hinglish", "answer", "class me {c} padhaya tha, samjha do", {}),
    ("ans", "hinglish", "answer", "{c} wala topic samjhao", {}),
    ("ans", "hinglish", "answer", "{c} ke important points batao", {}),
    ("ans", "hinglish", "answer", "{c} ke bare me jaankari do", {}),
    ("ans", "hinglish", "answer", "{c} explain kar do simple me", {}),
    ("ans", "hinglish", "answer", "{c} padhna hai, shuru se batao", {}),
    ("ans", "hinglish", "answer", "{c} ke baare me kuch bolo", {}),
    # --- ans_unsup: unsupported (contrast, new wordings)
    ("ans_unsup", "en", "unsupported", "Put {song} on YouTube", {}),
    ("ans_unsup", "en", "unsupported", "Get {food} delivered", {}),
    ("ans_unsup", "hi", "unsupported", "यूट्यूब पर {song} लगाओ", {}),
    ("ans_unsup", "hi", "unsupported", "{food} मँगवा दो", {}),
    ("ans_unsup", "hinglish", "unsupported", "youtube pe {song} lagao", {}),
    ("ans_unsup", "hinglish", "unsupported", "{food} mangwa do", {}),
    ("ans_unsup", "hinglish", "unsupported", "netflix pe movie chalao", {}),
    ("ans_unsup", "hinglish", "unsupported", "{place} tak ka auto book karo", {}),
    # --- dt: datetime (new wordings)
    ("dt", "en", "datetime", "Do we have {day} today", {}),
    ("dt", "en", "datetime", "What's the date", {}),
    ("dt", "en", "datetime", "Which day is today", {}),
    ("dt", "hi", "datetime", "आज कौन सा वार है", {}),
    ("dt", "hi", "datetime", "इस वक़्त कितना समय हुआ", {}),
    ("dt", "hi", "datetime", "आज कितनी तारीख है", {}),
    ("dt", "hinglish", "datetime", "aaj konsa vaar hai", {}),
    ("dt", "hinglish", "datetime", "date kya hai aaj", {}),
    ("dt", "hinglish", "datetime", "is waqt kitna time hua", {}),
    ("dt", "hinglish", "datetime", "aaj kitni tareekh hai", {}),
    ("dt", "hinglish", "datetime", "aaj {day_hl} hi hai na", {}),
    ("dt", "hinglish", "datetime", "kitne baje hain abhi", {}),
    # --- dt_unsup: unsupported (contrast)
    ("dt_unsup", "hinglish", "unsupported", "{city} me abhi kya time chal raha hai", {}),
    ("dt_unsup", "hinglish", "unsupported", "kal dhoop niklegi ya nahi", {}),
    ("dt_unsup", "hi", "unsupported", "{city} में अभी कितने बजे हैं", {}),
    ("dt_unsup", "en", "unsupported", "Is it sunny in {city} now", {}),
]

FILLERS = re.compile(r"\{[a-z_0-9]+\}")


def skel(t: str) -> str:
    return re.sub(r"\s+", " ", FILLERS.sub(" ", t.lower())).strip()


def runs(s: str, n: int = 5) -> set:
    w = B.norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def build17(drop: set[int]) -> tuple[list[dict], list[dict]]:
    saved = B.T, B.SEED
    B.T, B.SEED = T17, SEED
    try:
        tr, va = B.build(drop)
    finally:
        B.T, B.SEED = saved
    for r in tr + va:
        r["gen"] = "build_toolchoice_v17"
    return tr, va


def main():
    v16_tr = [json.loads(l) for l in open(OUT / "toolchoice_v16_train.jsonl", encoding="utf-8")]
    v16_va = [json.loads(l) for l in open(OUT / "toolchoice_v16_validation.jsonl", encoding="utf-8")]
    held16 = sorted({skel(B.T[r["tmpl"]][3]) for r in v16_va})
    va_msgs = [B.norm(r["message"]) for r in v16_va]
    va_runs = set().union(*(runs(r["message"]) for r in v16_va))

    drop: set[int] = set()
    for i, t in enumerate(T17):                       # template text close to a held-out v16 template
        s = skel(t[3])
        best = max(held16, key=lambda h: difflib.SequenceMatcher(None, s, h).ratio())
        if difflib.SequenceMatcher(None, s, best).ratio() >= 0.6:
            print(f"  dropped template {i} (near v16 validation template {best!r}): {t[3]!r}")
            drop.add(i)
    while True:
        tr, va = build17(drop)
        bad = set()
        for r in tr + va:                             # messages close to a v16 validation message
            n = B.norm(r["message"])
            if runs(r["message"]) & va_runs or any(difflib.SequenceMatcher(None, n, m).ratio() >= 0.8 for m in va_msgs):
                bad.add(r["tmpl"])
        msgs = sorted({r["message"] for r in tr + va})
        lc = B.leak_check(msgs)
        lc["hits"] += B.contains_eval(msgs)
        of = {r["message"]: r["tmpl"] for r in tr + va}
        bad |= {of[h[1]] for h in lc["hits"]}
        if not bad:
            break
        for i in sorted(bad):
            print(f"  dropped template {i} {T17[i][0]}/{T17[i][1]}: {T17[i][3]!r}")
        drop |= bad
    print(f"leak check: {len(msgs)} new messages vs {lc['n_eval']} eval/test strings; max edit similarity "
          f"{lc['max_sim'][0]:.3f} ({lc['max_sim'][1]!r} ~ {lc['max_sim'][2]!r})")
    train = v16_tr + tr
    random.Random(SEED + 1).shuffle(train)
    for name, rows in (("train", train), ("validation", va)):
        p = OUT / f"toolchoice_v17_{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} -> {p}")
        for k in ("kind", "tool", "lang", "gen"):
            print(f"  by {k}:", dict(collections.Counter(r[k] for r in rows)))
    print(f"new train rows {len(tr)}, new validation rows {len(va)}, templates dropped {len(drop)}")


if __name__ == "__main__":
    main()
