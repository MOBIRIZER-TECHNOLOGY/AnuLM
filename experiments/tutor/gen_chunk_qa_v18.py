"""Class 9-10 study questions written by a LOCAL model (Ollama, default qwen3:30b-a3b) from openly licensed
study text (data/edtech/open/chunks.jsonl: OpenStax CC BY, DIKSHA CC BY, Wikipedia CC BY-SA; see
edtech/data/REVIEW_open_sources.md). No paid API; nothing leaves the PC.

    python -X utf8 experiments/tutor/gen_chunk_qa_v18.py gen [--limit 50] [--model qwen3:30b-a3b]
        -> data/edtech/chunkqa_v18/raw.jsonl (appends; a chunk already done is skipped, so it resumes)
    python -X utf8 experiments/tutor/gen_chunk_qa_v18.py finish
        -> data/edtech/chunkqa_v18/{train,validation}.jsonl and a report

Run `gen` only when the GPU is free (no logs/agent_multistep/TRAINING.lock): the model needs it.

Which text: chunks whose class_hint covers Class 9 or 10, subjects science, maths, social_science, in English or
Hindi. Each chunk gives up to 3 questions in the chunk's own language, answerable from the chunk alone.

Kept only if (finish):
  * the answer is grounded: at least 60% of its content words are in the chunk (a model's own facts are dropped);
  * question 6-40 words, answer 4-80 words, the right script for the language, no "passage"/"the text" talk;
  * no exact or shared-8-word-run match with any eval/test text (the numericals builder's check), and the private
    eval by hash (anulm.data.licences);
  * not a duplicate question.
Every row keeps src (the chunk's manifest id), share_alike, chunk id, and generator = the model name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from build_numericals_v18 import eval_texts, runs, words   # noqa: E402

CHUNKS = ROOT / "data/edtech/open/chunks.jsonl"
OUT = ROOT / "data/edtech/chunkqa_v18"
URL = "http://127.0.0.1:11434/api/chat"
SUBJECTS = {"science", "maths", "social_science"}
SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "maxItems": 3, "items": {
    "type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["question", "answer"]}}}, "required": ["items"]}

PROMPT = {
    "en": ("You write study questions for Class 9-10 students in India (CBSE and Bihar Board).\n"
           "Read the passage. Write up to 3 short questions a teacher would ask about its main ideas, each with a "
           "correct answer of 1-3 simple sentences. Use ONLY facts stated in the passage. Do not mention 'the passage' "
           "or 'the text'. Write in simple English. If the passage is not useful for a Class 9-10 student, return no items.\n\n"
           "Passage:\n{text}"),
    "hi": ("आप भारत के कक्षा 9-10 के विद्यार्थियों (CBSE और बिहार बोर्ड) के लिए अध्ययन प्रश्न लिखते हैं।\n"
           "नीचे दिया अंश पढ़िए। इसके मुख्य विचारों पर अधिकतम 3 छोटे प्रश्न लिखिए, हर प्रश्न का सही उत्तर 1-3 सरल वाक्यों में। "
           "केवल अंश में दिए तथ्यों का प्रयोग कीजिए। 'अंश' या 'पाठ' शब्द का उल्लेख मत कीजिए। सरल हिंदी में लिखिए। "
           "यदि अंश कक्षा 9-10 के लिए उपयोगी नहीं है, तो कोई प्रश्न मत लौटाइए।\n\nअंश:\n{text}"),
}
META = re.compile(r"\b(passage|the text|this text|the article|according to the)\b|अंश|अनुच्छेद|गद्यांश", re.I)
DEV = re.compile(r"[ऀ-ॿ]")
STOP = set("the a an of in on to and or is are was were be by for with as at from that this it its which who what "
           "how why when where do does did can will not no have has had their they them he she his her we our you "
           "your also than then so such these those there here into about over under more most".split())


def picked():
    for l in open(CHUNKS, encoding="utf-8"):
        r = json.loads(l)
        hint = str(r.get("class_hint") or "")
        nums = [int(x) for x in re.findall(r"\d+", hint)]
        covers = len(nums) == 2 and nums[0] <= 10 and nums[1] >= 9 or (len(nums) == 1 and nums[0] in (9, 10))
        if covers and r.get("subject") in SUBJECTS and r.get("lang") in ("en", "hi"):
            yield r


def ask(model: str, prompt: str, schema: dict = SCHEMA, temperature: float = 0.6, num_ctx: int = 4096,
        seed: int | None = None, think: bool = False, num_predict: int | None = None) -> list[dict]:
    """One local Ollama call; the reply's `items` (the JSON schema forces the shape). Defaults are v18's."""
    opts = {"temperature": temperature, "num_ctx": num_ctx, **({"seed": seed} if seed is not None else {}),
            **({"num_predict": num_predict} if num_predict else {})}
    body = {"model": model, "stream": False, "think": think, "format": schema, "options": opts,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as f:
        out = json.loads(f.read())
    return json.loads(out["message"]["content"]).get("items", [])


def gen(a):
    if (ROOT / "logs/agent_multistep/TRAINING.lock").exists():
        sys.exit("TRAINING.lock exists: the GPU is training; run this later")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "raw.jsonl"
    done = set()
    if raw.exists():
        done = {json.loads(l)["chunk"] for l in open(raw, encoding="utf-8")}
    todo = [r for r in picked() if r["id"] not in done]
    todo.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())    # a fixed, mixed order
    todo = todo[:a.limit] if a.limit else todo
    print(f"chunks to do: {len(todo):,} (done before: {len(done):,})", flush=True)
    t0 = time.time()
    with open(raw, "a", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(todo, 1):
            try:
                items = ask(a.model, PROMPT[r["lang"]].format(text=r["text"]))
            except Exception as e:                       # one bad reply does not stop the run
                items, err = [], str(e)[:200]
            else:
                err = None
            f.write(json.dumps({"chunk": r["id"], "lang": r["lang"], "subject": r["subject"], "src": r["src"],
                                "share_alike": r.get("share_alike"), "generator": a.model, "items": items,
                                **({"error": err} if err else {})}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s/chunk", flush=True)


def content(t: str) -> list[str]:
    return [w for w in words(t) if w not in STOP and len(w) > 2]


def finish(_):
    chunks = {r["id"]: r for r in picked()}
    ev = eval_texts()
    ev_exact = {" ".join(words(t)) for t in ev}
    ev_runs = set().union(*(runs(t) for t in ev))
    rows, why, seen = [], Counter(), set()
    for l in open(OUT / "raw.jsonl", encoding="utf-8"):
        g = json.loads(l)
        text = chunks[g["chunk"]]["text"]
        cw = set(words(text))
        for n, it in enumerate(g["items"]):
            q, ans = it.get("question", "").strip(), it.get("answer", "").strip()
            nq, na = len(words(q)), len(words(ans))
            if not (6 <= nq <= 40 and 4 <= na <= 80):
                why["length"] += 1; continue
            if META.search(q) or META.search(ans):
                why["talks about the passage"] += 1; continue
            if (g["lang"] == "hi") != bool(DEV.search(q + ans)) or (g["lang"] == "en" and DEV.search(q + ans)):
                why["wrong script"] += 1; continue
            c = content(ans)
            if not c or sum(w in cw for w in c) / len(c) < 0.6:
                why["not grounded in the chunk"] += 1; continue
            key = " ".join(words(q))
            if key in seen:
                why["duplicate"] += 1; continue
            if key in ev_exact or runs(q) & ev_runs:
                why["eval overlap"] += 1; continue
            seen.add(key)
            rows.append({"question": q, "answer": ans, "lang": g["lang"], "language": g["lang"], "subject": g["subject"],
                         "kind": "chunk_qa", "src": g["src"], "share_alike": g["share_alike"], "chunk": g["chunk"],
                         "generator": g["generator"], "id": f"cqa18_{hashlib.sha256((g['chunk'] + str(n)).encode()).hexdigest()[:12]}"})
    val = [x for x in rows if int(x["id"][6:], 16) % 25 == 0]
    tr = [x for x in rows if int(x["id"][6:], 16) % 25 != 0]
    for name, part in (("train", tr), ("validation", val)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for x in part:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"kept {len(rows):,} (train {len(tr):,}, validation {len(val):,}); dropped {dict(why)}")
    print("by language:", dict(Counter(x["lang"] for x in rows)), "by subject:", dict(Counter(x["subject"] for x in rows)),
          "by source:", dict(Counter(x["src"] for x in rows)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--model", default="qwen3:30b-a3b")
    sub.add_parser("finish")
    a = ap.parse_args()
    {"gen": gen, "finish": finish}[a.cmd](a)


if __name__ == "__main__":
    main()
