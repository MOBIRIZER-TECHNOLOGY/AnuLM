"""Calculate, then save the answer as a note" training traces for v10 (AGENT_DISTILL_PLAN.md, round 5 data).

Why (logs/agent_distill/fresh_s41_v8.json, 2026-12-15): v8 saved the answer as an SMS on 16 fresh
"calculate, then write it down / नोट कर लो" commands that v6 got right. In compose_traces.REF the only
add_note template per language that training may use is English "{calc} and save the answer in my notes":
the Hindi and Hinglish add_note templates (REF 7, 10) and English "then note it down" (REF 4) are held out
for the test file. So training shows the note step only in English, with one wording, and after a sum it
shows an SMS about seven times as often as a note (v6 reviewed: 2,249 vs 326 traces).

This adds new training-only add_note templates in all three languages (REF_NOTE below). They do not copy the
held-out templates or the fresh set's rewordings: no "note it down", "नोट कर लो", "note kar lo", "write it
down", "jot it down", "लिख लो" or "note karo". Every trace still goes through the v6 checks
(compose_extra_v6): compose_traces._emit (spans, the phone's parsers, check()), the constrained decoder
(undecodable), merge_train.merge against every test, fresh and multi-query eval message (exact), Near
(near-duplicates of a test or fresh message), flaw(), dup_key() against the training file it is added to,
and at most MAX_FRAME traces per message frame.

    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 mobile/agent/distill/compose_note_v10.py
        -> data/omni/multistep_train_note_v10.jsonl (the new traces alone)
           data/omni/multistep_train_v10.jsonl (multistep_train_v9 + the new traces)
           logs/agent_distill/v10_note_data.md (stats and a sample for review)
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compose_extra_v6 as X     # noqa: E402  (sets up sys.path for agent, toolcall_data, merge_train)
import compose_traces as C       # noqa: E402
import merge_train as MT         # noqa: E402
import toolcall_data as TD       # noqa: E402

SEED = 101
BASE = "multistep_train_v9"
OUT_NEW = X.DATA / "multistep_train_note_v10.jsonl"
OUT_ALL = X.DATA / "multistep_train_v10.jsonl"
REPORT = X.ROOT / "logs" / "agent_distill" / "v10_note_data.md"

# Written with Claude Code on 2026-12-15 and self-reviewed (Pawan's rule of 2026-12-15: Claude reviews the
# datasets it builds). Training only; none rewords a held-out REF template or a fresh-set wording (see above).
REF_NOTE = [
    ("en", "{calc} and add the result to my notes"),
    ("en", "{calc}, then keep the answer in my notes"),
    ("en", "{calc} and store the result as a note"),
    ("hi", "{calc} और नतीजा मेरे नोट्स में सेव कर दो"),
    ("hi", "{calc}, फिर उत्तर को नोट्स में जोड़ दो"),
    ("hi", "{calc} और जवाब को एक नोट में सहेज लो"),
    ("hinglish", "{calc} aur result mere notes mein save kar do"),
    ("hinglish", "{calc}, phir answer notes mein add kar do"),
    ("hinglish", "{calc} aur jawab ko ek note mein rakh lo"),
]
N_TRY = {"en": 350, "hi": 550, "hinglish": 550}   # per language, before the checks


def compose(seed: int, seen: set[str]) -> tuple[list[dict], Counter]:
    rnd = random.Random(seed)
    train, test, stats = [], [], Counter()
    for lang in X.LANGS:
        calc = X.pools(lang).get("calculator", [])
        tmpls = [(j, t) for j, (lg, t) in enumerate(REF_NOTE) if lg == lang]
        for _ in range(N_TRY[lang]):
            j, rt = rnd.choice(tmpls)
            g1, tm1, am1 = rnd.choice(calc)
            calc_s, _, _ = C.fill(rnd, lang, tm1, am1)
            msg = X.polite(rt.format(calc=calc_s.rstrip("?")), lang, rnd, "calculator")
            stats["note tried"] += 1
            C._emit(msg, [("calculator", {}), ("add_note", {"text": "{result}"})], lang,
                    f"note{j}-{g1}|v10s{seed}", False, train, test, seen, stats)
    assert not test
    return train, stats


def main():
    if X.D is None:
        sys.exit("needs torch for the decoder check (CPU only): run with the training Python, CUDA_VISIBLE_DEVICES=")
    base = MT.read(BASE)
    names = sorted(p.stem for p in X.DATA.glob("multistep*.jsonl")
                   if ("test" in p.stem or "fresh" in p.stem) and ".log" not in p.stem)
    held_msgs = {r["message"] for name in names for r in MT.read(name)}
    mq = sorted(p.stem for p in X.DATA.glob("multiquery_eval_*.jsonl"))
    eval_msgs = held_msgs | {r["message"] for name in mq for r in MT.read(name)}
    base_msgs = {r["message"] for r in base}

    new, stats = compose(SEED, set(base_msgs))
    keep = []
    for msg, st in X.by_trace(new).items():
        if X.undecodable(st):
            stats["skip undecodable"] += 1
            continue
        keep.extend(st)
    clean, mstats = MT.merge([keep], eval_msgs)
    stats.update({"merge " + k: v for k, v in mstats.items()})
    near = X.Near(held_msgs)
    base_keys = {X.dup_key(m) for m in base_msgs}
    frames = Counter(" ".join(X.mask(m)) for m in base_msgs)
    final, near_hits, keys = [], [], set()
    for msg, st in X.by_trace(clean).items():
        h = near.hit(msg)
        if h:
            near_hits.append((msg, h))
            continue
        f = X.flaw(st)
        if f:
            stats["skip flaw: " + f] += 1
            continue
        k = X.dup_key(msg)
        if k in base_keys or k in keys:
            stats["skip same request"] += 1
            continue
        fr = " ".join(X.mask(msg))
        if frames[fr] >= X.MAX_FRAME:
            stats["skip frame full"] += 1
            continue
        frames[fr] += 1
        keys.add(k)
        final.extend(sorted(st, key=lambda r: r["step"]))
    stats["skip near-duplicate"] = len(near_hits)

    with open(OUT_NEW, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    merged, ms2 = MT.merge([base, final], eval_msgs)
    with open(OUT_ALL, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tr = X.by_trace(final)
    by_lang = Counter(st[0]["lang"] for st in tr.values())
    by_tmpl = Counter(st[0]["src"].split("-")[0] for st in tr.values())
    rnd = random.Random(0)
    sample = rnd.sample(sorted(tr), min(30, len(tr)))
    L = ["# v10 note traces (compose_note_v10.py)", "",
         f"- new traces: {len(tr)} by language {dict(by_lang)}, by template {dict(sorted(by_tmpl.items()))}",
         f"- {OUT_ALL.name}: {ms2['traces']} traces, {len(merged)} rows ({dict(ms2)})", "", "## stats", ""]
    L += [f"- {k}: {v}" for k, v in sorted(stats.items())]
    if near_hits:
        L += ["", "## near-duplicates left out (first 15)", ""]
        L += [f"- {h[0]}: `{a}` ~ `{h[1]}`" for a, h in near_hits[:15]]
    L += ["", "## sample (30, seed 0): message -> answers", ""]
    for m in sample:
        L.append(f"- `{m}` -> " + " | ".join(r["answer"] for r in sorted(tr[m], key=lambda r: r["step"])))
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:6]))


if __name__ == "__main__":
    main()
