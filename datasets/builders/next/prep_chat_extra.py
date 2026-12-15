"""Build data/next/chat_extra.jsonl (human-written) and data/next/chat_extra_hi_mt.jsonl
(Hindi machine translations of human-written English, IndicTrans2) without touching
any existing file. Run: python -I prep_chat_extra.py C:/workspace/AnuLM"""
import gzip, json, re, sys, random, collections
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(sys.argv[1])
DATA = ROOT / "data"
NEXT = DATA / "next"
NEXT.mkdir(parents=True, exist_ok=True)
DEV = re.compile(r"[\u0900-\u097f]")
MAX_ANSWER = 1500
MAX_QUESTION = 2500
PUNCT = re.compile(r"[\W_]+", re.U)


def norm(s):
    return PUNCT.sub(" ", s.casefold()).strip()


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


train = jl(DATA / "chat_train.jsonl")
held = jl(DATA / "chat_heldout.jsonl")
dolly_held = jl(DATA / "dolly_heldout.jsonl") if (DATA / "dolly_heldout.jsonl").exists() else []
train_pairs = {(norm(r["question"]), norm(r["answer"])) for r in train}
train_q = {norm(r["question"]) for r in train}
held_q = {norm(r["question"]) for r in held} | {norm(r["question"]) for r in dolly_held}
held_a = {norm(r["answer"]) for r in held} | {norm(r["answer"]) for r in dolly_held}
# heldout questions from dolly carry the context under the instruction; also index first line
held_q |= {norm(r["question"].split("\n\n")[0]) for r in held + dolly_held}
held_q.discard(""); held_a.discard("")
DOLLY_WITH_CONTEXT = {norm(r["question"].split("\n\n")[0]) for r in jl(DATA / "dolly_train.jsonl") + dolly_held
                      if "\n\n" in r["question"]}
drops = collections.Counter()


def is_held(texts):
    return any(norm(t) in held_q or norm(t) in held_a for t in texts)


def bad_labels(m):
    lb = m.get("labels") or {}
    v = lambda k: (lb.get(k) or {}).get("value", 0.0)
    return (v("spam") >= 0.5 or v("pii") >= 0.3 or v("not_appropriate") >= 0.5 or v("hate_speech") >= 0.3
            or v("toxicity") >= 0.5 or v("sexual_content") >= 0.3 or v("fails_task") >= 0.5
            or ("quality" in lb and v("quality") < 0.4))


def ok_msg(m):
    return not m.get("deleted") and m.get("review_result") is not False and not m.get("synthetic") and not bad_labels(m)


LBL = {"en": ("User", "Assistant"), "hi": ("उपयोगकर्ता", "सहायक")}


def oasst2():
    p = DATA / "raw" / "oasst2" / "2023-11-05_oasst2_ready.trees.jsonl.gz"
    out = []
    for line in gzip.open(p, "rt", encoding="utf-8"):
        t = json.loads(line)
        root = t["prompt"]
        if root.get("lang") not in ("en", "hi"):
            continue
        if is_held([root["text"]]):
            drops["oasst2 tree dropped: root prompt in chat_heldout"] += 1
            continue
        # make_chat already took: root + its rank-0 (or first) reply. Mark that to skip.
        replies = [r for r in root.get("replies", []) if r.get("role") == "assistant"]
        ranked = [r for r in replies if r.get("rank") == 0] or replies[:1]
        used_id = ranked[0]["message_id"] if ranked and ranked[0].get("text") else None

        def walk(msg, path):
            path = path + [msg]
            if msg["role"] == "assistant" and len(path) >= 2:
                emit(path)
            for r in msg.get("replies", []):
                if ok_msg(r):
                    walk(r, path)

        def emit(path):
            a = path[-1]
            if a["message_id"] == used_id:
                return
            rank = a.get("rank")
            if rank is not None and rank > 1:
                drops["oasst2 reply rank>1 skipped"] += 1
                return
            lang = "hi" if DEV.search(path[-2]["text"]) else "en"
            if len(path) == 2:
                q = root["text"].strip()
                kind = "oasst2_first_turn_alt_reply"
            else:
                u, s = LBL[lang]
                ctx = []
                for m in path[:-1]:
                    ctx.append(f"{u if m['role'] == 'prompter' else s}: {m['text'].strip()}")
                q = "\n\n".join(ctx)
                kind = "oasst2_later_turn"
            ans = a["text"].strip()
            if is_held([m["text"] for m in path]):
                drops["oasst2 row dropped: a turn matches chat_heldout"] += 1
                return
            out.append({"question": q, "answer": ans, "lang": lang, "source": kind})

        if ok_msg(root):
            walk(root, [])
    return out


def aya():
    import pandas as pd
    df = pd.read_parquet(DATA / "raw" / "CohereLabs__aya_dataset" / "data" / "train-00000-of-00001.parquet")
    test = pd.read_parquet(DATA / "raw" / "CohereLabs__aya_dataset" / "data" / "test-00000-of-00001.parquet")
    test_q = {norm(x) for x in test["inputs"]}
    df = df[df["language"].isin(["English", "Hindi"])]
    out = []
    for q, a, lg in zip(df["inputs"], df["targets"], df["language"]):
        if norm(q) in test_q:
            drops["aya row dropped: in aya test split"] += 1
            continue
        if is_held([q, a]):
            drops["aya row dropped: matches chat_heldout"] += 1
            continue
        out.append({"question": q.strip(), "answer": a.strip(), "lang": "hi" if lg == "Hindi" else "en",
                    "source": f"aya_{'hi' if lg == 'Hindi' else 'en'}"})
    return out


PY = re.compile(r"\bpython\b|```py|\bdef \w+\(|\bimport \w+", re.I)


def finish(rows, name):
    seen, kept = set(), []
    for r in rows:
        if not r["question"] or not r["answer"]:
            drops[f"{name}: empty"] += 1; continue
        if len(r["answer"]) > MAX_ANSWER:
            drops[f"{name}: answer > {MAX_ANSWER} chars"] += 1; continue
        if len(r["question"]) > MAX_QUESTION:
            drops[f"{name}: question > {MAX_QUESTION} chars"] += 1; continue
        key = (norm(r["question"]), norm(r["answer"]))
        if key in train_pairs:
            drops[f"{name}: pair already in chat_train"] += 1; continue
        if key in seen:
            drops[f"{name}: duplicate within new rows"] += 1; continue
        seen.add(key)
        kept.append(r)
    return kept


def indicalign_hi_mt():
    """Hindi (Devanagari) side of IndicAlign Dolly-T and OpenAssistant-T (IndicTrans2
    translations of human-written English). Single-turn pairs only; dedupe on the English."""
    import pandas as pd
    out = []
    srcs = [("indicalign_dolly_t", DATA / "raw" / "ai4bharat__indic-align" / "indicalign-instruct" / "dolly" / "Dolly.parquet"),
            ("indicalign_oasst_t", DATA / "indic_align" / "indicalign-instruct__oasst__oasst.parquet")]
    for name, p in srcs:
        df = pd.read_parquet(p, columns=["eng_Latn", "hin_Deva"])
        for en, hi in zip(df["eng_Latn"], df["hin_Deva"]):
            if en is None or hi is None or len(en) == 0 or len(hi) == 0:
                continue
            en, hi = list(en), list(hi)
            en_t = [str(x) for x in (en[0] if not isinstance(en[0], str) else en)]
            hi_t = [str(x) for x in (hi[0] if not isinstance(hi[0], str) else hi)]
            if len(en_t) < 2 or len(hi_t) < 2:
                continue
            if name == "indicalign_dolly_t" and norm(en_t[0]) in DOLLY_WITH_CONTEXT:
                drops[f"{name}: Dolly row needs a context passage the translation dropped"] += 1
                continue
            if is_held(en_t[:2]):
                drops[f"{name}: English source matches chat_heldout"] += 1
                continue
            q, a = hi_t[0].strip(), hi_t[1].strip()
            if not DEV.search(q + a):
                continue
            out.append({"question": q, "answer": a, "lang": "hi", "source": name})
    return out


def main():
    rows = finish(oasst2(), "oasst2") + finish(aya(), "aya")
    rng = random.Random(0)
    rng.shuffle(rows)
    for r in rows:
        if PY.search(r["question"]) and ("```" in r["answer"] or "def " in r["answer"]):
            r["source"] += "+python"
    with open(NEXT / "chat_extra.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = collections.Counter(r["source"] for r in rows)
    print("chat_extra:", len(rows), dict(c), collections.Counter(r["lang"] for r in rows))
    mt = finish(indicalign_hi_mt(), "indicalign_mt")
    rng.shuffle(mt)
    with open(NEXT / "chat_extra_hi_mt.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in mt:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("chat_extra_hi_mt:", len(mt), collections.Counter(r["source"] for r in mt))
    for k, v in sorted(drops.items()):
        print(f"  drop {v:6d}  {k}")
    json.dump({"chat_extra": dict(c), "chat_extra_hi_mt": dict(collections.Counter(r["source"] for r in mt)),
               "drops": dict(drops)}, open(NEXT / "chat_extra.stats.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
