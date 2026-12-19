"""Topic knowledge base, Classes 1-10 (CBSE and Bihar Board): what AnuLM teaches from when a child brings their own book.

    python -X utf8 experiments/tutor/gen_topic_kb_v1.py plan  [--classes 6] [--pilot]
    python -X utf8 experiments/tutor/gen_topic_kb_v1.py gen   [--classes 6,10] [--langs en,hi] [--pilot]   -> data/edtech/topic_kb_v1/raw.jsonl
    python -X utf8 experiments/tutor/gen_topic_kb_v1.py judge                                             -> .../judge.jsonl

Written by the LOCAL model qwen3:30b-a3b from OUR topic list only (edtech/syllabus/classes.json). The NCERT books in
data/edtech/private_ncert/ are never put in a prompt here: they are all rights reserved, so they serve only as a check
on coverage and facts afterwards. One job = one topic in one language, and gives these pieces (one search chunk each):
  explain   the idea in simple words            another   the same idea another way (story, home example, picture in words)
  example   one worked example with steps       mistakes  two common mistakes and the fix
  activity  something to do at home or a moving picture to show          checks  4 questions with answers
gen and judge append, resume, and wait while the GPU is training. Hindi literature/grammar topics are left out (the model's
Hindi language teaching was unusable, REVIEW_hindi_grammar_v1.md); Hindi for the other subjects must pass a hand read first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "edtech" / "topic_kb_v1"
LOCK = ROOT / "logs" / "agent_multistep" / "TRAINING.lock"
MODEL, SEED = "qwen3:30b-a3b", 1219
URL = "http://127.0.0.1:11434/api/chat"
ORDER = [6, 10, 7, 8, 9, 5, 4, 3, 2, 1]        # Class 6 seed data first, then the owner's class order
# one topic per subject and level, read by hand before the full run
PILOT = [("maths", 2), ("evs", 4), ("maths", 6), ("science", 6), ("social", 6), ("english", 6), ("maths", 8), ("science", 8),
         ("science", 10), ("maths", 10), ("social", 10)]
S = {"type": "string"}
QA = {"type": "object", "properties": {"q": S, "a": S}, "required": ["q", "a"]}
SCHEMA = {"type": "object", "properties": {
    "explain": S, "another": S,
    "example": {"type": "object", "properties": {"question": S, "steps": {"type": "array", "items": S}, "answer": S}, "required": ["question", "steps", "answer"]},
    "mistakes": {"type": "array", "items": {"type": "object", "properties": {"wrong": S, "right": S}, "required": ["wrong", "right"]}, "minItems": 2, "maxItems": 2},
    "activity": S, "checks": {"type": "array", "items": QA, "minItems": 4, "maxItems": 4}},
    "required": ["explain", "another", "example", "mistakes", "activity", "checks"]}
FIELDS = list(SCHEMA["required"])
JSCHEMA = {"type": "object", "properties": {"parts": {"type": "array", "items": {"type": "object", "properties": {
    "part": {"type": "string", "enum": FIELDS}, "ok": {"type": "boolean"}, "reason": S}, "required": ["part", "ok", "reason"]}}}, "required": ["parts"]}


def topics() -> list[dict]:
    seen = {}
    for c in json.load(open(ROOT / "edtech/syllabus/classes.json", encoding="utf-8"))["classes"]:
        if c["class"] > 10:
            continue
        for s in c["subjects"]:
            for ch in s["chapters"]:
                for t in ch["topics"]:
                    r = seen.setdefault(t["id"], {"topic_id": t["id"], "class": c["class"], "subject": s["subject"], "boards": [],
                                                  "chapter_no": ch["no"], "chapter_en": ch["en"], "chapter_hi": ch["hi"], "en": t["en"], "hi": t["hi"]})
                    r["boards"].append(c["board"])
    return [r for r in seen.values() if r["subject"] != "hindi"]


def jobs(a) -> list[dict]:
    ts = sorted(topics(), key=lambda r: (ORDER.index(r["class"]), r["subject"], r["topic_id"]))
    if a.pilot:
        ts = [max((r for r in ts if (r["subject"], r["class"]) == k), key=lambda r: hashlib.sha256(r["topic_id"].encode()).hexdigest()) for k in PILOT]
    if a.classes:
        ts = [r for r in ts if r["class"] in {int(c) for c in a.classes.split(",")}]
    return [{**r, "lang": l, "job": f"{r['topic_id']}.{l}"} for r in ts for l in a.langs.split(",") if not (l == "hi" and r["subject"] == "english")]


def prompt(j: dict) -> str:
    c = j["class"]
    n = "40-70" if c <= 3 else "70-110" if c <= 6 else "100-160"
    lang = "simple, correct, everyday Hindi in Devanagari (keep common English science words only where children use them)" if j["lang"] == "hi" else "simple English"
    return (f"You are writing new teaching notes for a Class {c} child (about {c + 5} years old) in a small town in Bihar, India.\n"
            f"Subject: {j['subject']}. Chapter: {j['chapter_en']}. Topic: {j['en']} ({j['hi']}).\n"
            f"Write everything in {lang}. Use your own words and your own examples; do not repeat any textbook's wording. "
            f"Stay exactly on this topic and at this class level.\n"
            f"- explain: the main idea, step by step, {n} words.\n"
            f"- another: the SAME idea taught a different way (a short story, a home or market example, or a picture described in words), {n} words.\n"
            "- example: one worked example with its steps and the final answer. Check every number.\n"
            "- mistakes: two real mistakes children make on this topic, and the right idea for each.\n"
            "- activity: one safe thing to do with things found at home, or a simple moving picture that would show the idea.\n"
            "- checks: 4 questions, easy to hard, each with one clear correct answer.\n"
            "Only state facts you are sure of. Reply as JSON.")


def ask(text: str, schema: dict, seed: int, temperature: float, num_predict: int) -> dict:
    body = {"model": MODEL, "stream": False, "think": False, "format": schema, "messages": [{"role": "user", "content": text}],
            "options": {"temperature": temperature, "num_ctx": 8192, "seed": seed, "num_predict": num_predict}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as f:
        return json.loads(json.loads(f.read())["message"]["content"])


def run(todo: list[dict], out: Path, call):
    t0 = time.time()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for i, j in enumerate(todo, 1):
            while LOCK.exists():
                print("TRAINING.lock: waiting", flush=True)
                time.sleep(60)
            try:
                row = call(j)
            except Exception as e:                       # noqa: BLE001  one bad reply does not stop the run; a rerun retries it
                print(j["job"], "failed:", str(e)[:150], flush=True)
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s each", flush=True)


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "gen", "judge"])
    ap.add_argument("--classes", default="")
    ap.add_argument("--langs", default="en,hi")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw, jf = OUT / "raw.jsonl", OUT / "judge.jsonl"
    if a.cmd == "judge":
        done = {r["job"] for r in read(jf)}
        def check(g):
            p = (f"Check these Class {g['class']} {g['subject']} teaching notes on '{g['en']}'. Be strict. For each part give ok=false if any fact, "
                 "number, step or answer is wrong, it is off the topic or level, or the language is broken or unnatural; say why in a few words.\n"
                 + json.dumps(g["notes"], ensure_ascii=False))
            return {"job": g["job"], "parts": ask(p, JSCHEMA, 0, 0.0, 1200)["parts"]}
        todo = [g for g in read(raw) if g["job"] not in done]
        print("to judge:", len(todo), flush=True)
        return run(todo, jf, check)
    done = {r["job"] for r in read(raw)}
    todo = [j for j in jobs(a) if j["job"] not in done]
    print(f"jobs to do: {len(todo)} (done before: {len(done)})", flush=True)
    if a.cmd == "plan":
        for j in todo[:30]:
            print(" ", j["job"], j["subject"], j["en"], "/", j["hi"])
        return
    run(todo, raw, lambda j: {**j, "src": "anulm_written", "generator": MODEL, "notes": ask(
        prompt(j), SCHEMA, int(hashlib.sha256(f"{SEED}{j['job']}".encode()).hexdigest()[:8], 16), 0.5, 3500)})


if __name__ == "__main__":
    main()
