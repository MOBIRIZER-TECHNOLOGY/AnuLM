"""readbook_v1: "read the passage, answer from it, or say it is not there" in Hindi, English and Hinglish, for v29.

    python -X utf8 experiments/tutor/gen_readbook_v1.py plan
    python -X utf8 experiments/tutor/gen_readbook_v1.py gen [--hours 6] [--limit N] [--model qwen3:30b-a3b] [--cpu] [--out DIR]
    python -X utf8 experiments/tutor/gen_readbook_v1.py finish [--out DIR]      -> train.jsonl, validation.jsonl, manifest.json

Why: on our Class 6 packs the reader says "not found" for 69 to 79 of 80 questions the passage answers (docs/RESULTS.md, 20 Dec 2026).
Questions are written by the LOCAL qwen3:30b-a3b; the answer must be copied from a line of the passage. Then the same model, shown only the
passage and the questions in mixed order, answers them again: a row is kept only when both agree, a "not there" row only when it finds nothing.

Passages: our own answer bank (neighbouring answers joined) and own pack passages, with one DIKSHA (CC BY) or, later, OpenStax (CC BY) passage to three.
Left out: NCERT and state-board text; ShareAlike text (Wikipedia, MLQA, XQuAD, SQuAD); IndicQA, because it is one of our reading TESTS;
and every Class 6 passage that edtech/packs/rag_eval tests on, with any question or passage sharing 8 words in a row with a test.
Rows have the app's prompt form (make_rc.py): 1 to 3 numbered passages and the question; lang rc-en / rc-hi. `gen` appends and resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from build_numericals_v18 import eval_texts, runs, words   # noqa: E402

OUT = ROOT / "data/edtech/readbook_v1"
LOCK = ROOT / "logs/agent_multistep/TRAINING.lock"
URL = "http://127.0.0.1:11434/api/chat"
NOT_FOUND = {"en": "not found in the passages", "hi": "अनुच्छेदों में उत्तर नहीं मिला"}
SENT = re.compile(r"(?<=[।.!?])\s+")
DEV = re.compile(r"[ऀ-ॿ]")
QUIZ = re.compile(r"विकल्प\s*:|Options?\s*:|\(क\).*\(ख\)|\(a\).*\(b\)", re.S)   # quiz pages: questions with choices, not book text
META = re.compile(r"\b(passage|the text|paragraph)\b|अनुच्छेद|गद्यांश", re.I)
S = {"type": "string"}


def obj(**kw):
    return {"type": "object", "properties": kw, "required": list(kw)}


def arr(item, n):
    return {"type": "array", "items": item, "maxItems": n}


GEN = {"en": obj(items=arr(obj(question=S, line=S, answer=S), 4), not_there=arr(S, 2)),
       "hi": obj(items=arr(obj(question=S, hinglish=S, line=S, answer=S), 4), not_there=arr(obj(question=S, hinglish=S), 2))}
CHECK = obj(answers=arr(obj(n={"type": "integer"}, answer=S), 8))
PROMPT = {
    "en": ("Read this passage from a school book.\n\n{text}\n\n"
           "1) items: up to 4 short questions that a child of 8 to 15 would ask and that the passage answers. Use the child's own simple words, not the "
           "passage's sentence turned round. Mix what, why, how, who, where, how many. For each: line = the one sentence of the passage that answers it, copied "
           "exactly; answer = the shortest part of that sentence that answers the question, copied exactly (1 to 15 words).\n"
           "2) not_there: 2 questions on the same topic that sound as if the passage might answer them, but it does not.\n"
           "Never write 'the passage' or 'the text' in a question. If the passage is broken, a list of links or not useful for school, return empty lists. Reply as JSON."),
    "hi": ("स्कूल की किताब का यह अंश पढ़िए।\n\n{text}\n\n"
           "1) items: 4 तक छोटे सवाल जो 8 से 15 साल का बच्चा पूछेगा और जिनका जवाब इस अंश में है। बच्चे के अपने आसान शब्दों में लिखिए, अंश का वाक्य उलटकर नहीं। "
           "क्या, क्यों, कैसे, कौन, कहाँ, कितने: मिले-जुले सवाल। हर एक में: question = सवाल देवनागरी में; hinglish = वही सवाल रोमन अक्षरों में, जैसे बच्चे फ़ोन पर लिखते हैं "
           "(\"paudhe ki jad kya karti hai\"); line = अंश का वह एक वाक्य जिसमें जवाब है, हूबहू; answer = उसी वाक्य का सबसे छोटा हिस्सा जो जवाब है, हूबहू (1 से 15 शब्द)।\n"
           "2) not_there: इसी विषय के 2 सवाल (question और hinglish), जो लगें कि अंश में होंगे, पर उनका जवाब अंश में नहीं है।\n"
           "सवाल में 'अंश' या 'पाठ' मत लिखिए। अंश टूटा-फूटा हो या पढ़ाई का न हो तो ख़ाली सूचियाँ लौटाइए। JSON में जवाब दीजिए।")}
CHECK_P = ("Passage:\n{text}\n\nQuestions:\n{qs}\n\nFor each question copy the shortest part of the passage that answers it, exactly as written. Use only the passage, not "
           "what you know. If the passage does not state the answer, write NOT FOUND. Reply as JSON: answers = a list of n (question number) and answer.")


def cut(text: str, most: int = 130) -> str:
    out, n = [], 0
    for s in SENT.split(re.sub(r"\s+", " ", text).strip()):
        k = len(s.split())
        if n and n + k > most:
            break
        out.append(s)
        n += k
    return " ".join(out)


def tests() -> tuple[set, set]:
    """Exact texts and 8-word runs of every test, with the book-search questions and the passages that answer them."""
    ev = list(eval_texts())
    for f in (ROOT / "edtech/packs/rag_eval/questions.jsonl", *(ROOT / "edtech/packs").glob("vectors/*quer*.jsonl")):
        ev += [r.get("q") or r.get("query") or r.get("question") or "" for r in map(json.loads, open(f, encoding="utf-8"))]
    ev += [c["text"] for c in gold_chunks()]
    return {" ".join(words(t)) for t in ev if t}, set().union(*(runs(t) for t in ev if t))


def pack_chunks():
    for d in sorted((ROOT / "edtech/packs").glob("class*/chunks.jsonl")):
        for c in map(json.loads, open(d, encoding="utf-8")):
            yield c


def _topic(i: str) -> str:
    a, _, c, d = i.split("_")
    return f"{a[2:]}_{c}_{d}"


def gold_chunks() -> list[dict]:
    gold = {g for r in map(json.loads, open(ROOT / "edtech/packs/rag_eval/questions.jsonl", encoding="utf-8")) for g in r["gold"]}
    return [c for c in pack_chunks() if c["id"].startswith("c6") and _topic(c["id"]) in gold]


def passages(held: bool = True) -> list[dict]:
    """held=True also skips the passages kept for the private reading test (edtech/eval_private_passages.txt)."""
    ep = ROOT / "edtech/eval_private_passages.txt"
    test_ids = {l.strip() for l in ep.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")} if held and ep.exists() else set()
    held = {c["id"] for c in gold_chunks()}
    _, ev_runs = tests()
    own, opened = [], []
    for c in pack_chunks():
        if c["src"] == "anulm_written" and c["id"] not in held:
            own.append({"id": c["id"], "src": c["src"], "lang": c["lang"], "group": c["id"].split("_")[0], "text": cut(c["text"])})
    for f in sorted((ROOT / "mobile/android/app/src/main/assets/packs").glob("class6_*.pack")):
        with zipfile.ZipFile(f) as z:
            qa = [json.loads(x) for x in z.read("qa.jsonl").decode("utf-8").splitlines() if x.strip()]
        by = defaultdict(list)
        for r in qa:
            by[r["lang"], r["chapter_no"]].append(r)
        for (lang, ch), rs in sorted(by.items()):
            hold, n = [], 0
            for r in rs:
                hold.append(r["answer"])
                n += len(r["answer"].split())
                if n >= 70:
                    own.append({"id": "bank_" + r["id"], "src": "anulm_written", "lang": lang, "group": f.stem.split("_")[1], "text": cut(" ".join(hold))})
                    hold, n = [], 0
    for r in map(json.loads, open(ROOT / "data/edtech/open/chunks.jsonl", encoding="utf-8")):
        nums = [int(x) for x in re.findall(r"\d+", str(r.get("class_hint") or ""))]
        if r["src"] in ("diksha_cc_by", "openstax_cc_by") and not r.get("share_alike") and (not nums or min(nums) <= 10) and r["lang"] in NOT_FOUND:
            opened.append({"id": r["id"], "src": r["src"], "lang": r["lang"], "group": str(r.get("subject")), "text": cut(r["text"]),
                           **{k: r.get(k) for k in ("licence", "attribution", "url")}})
    mix = lambda rows: sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())     # noqa: E731
    own, opened = mix(own), mix(opened)
    # Open text: Hindi first, DIKSHA before OpenStax, and no more OpenStax than keeps the two languages level.
    opened.sort(key=lambda r: (r["src"] != "diksha_cc_by", r["lang"] != "hi"))
    # Three of our own to one open passage, so that the hours allowed cover both.
    order = [r for i in range(0, len(own), 3) for r in own[i:i + 3] + opened[i // 3:i // 3 + 1]] + opened[(len(own) + 2) // 3:]
    seen, out = set(), []
    for r in order:
        key = " ".join(words(r["text"]))
        if len(r["text"].split()) >= 30 and key not in seen and r["id"] not in test_ids and not runs(r["text"]) & ev_runs:
            seen.add(key)
            out.append(r)
    return out


def ask(model: str, text: str, schema: dict, seed: int, temperature: float, cpu: bool) -> dict:
    body = {"model": model, "stream": False, "think": False, "format": schema, "keep_alive": "3m", "messages": [{"role": "user", "content": text}],
            "options": {"temperature": temperature, "num_ctx": 4096, "seed": seed, "num_predict": 1400, **({"num_gpu": 0, "num_thread": 6} if cpu else {})}}
    if "qwen3" not in model:
        del body["think"]
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as f:
        return json.loads(json.loads(f.read())["message"]["content"])


def one(p: dict, model: str, cpu: bool) -> dict:
    seed = int(hashlib.sha256(p["id"].encode()).hexdigest()[:7], 16)
    g = ask(model, PROMPT[p["lang"]].format(text=p["text"]), GEN[p["lang"]], seed, 0.6, cpu)
    qs = [dict(it, there=True) for it in g["items"]] + [dict(it if isinstance(it, dict) else {"question": it}, there=False) for it in g["not_there"]]
    qs = [q for q in qs if q["question"].strip()]
    random.Random(seed).shuffle(qs)
    if qs:
        listed = "\n".join(f"{i}. {q['question']}" for i, q in enumerate(qs, 1))
        for a in ask(model, CHECK_P.format(text=p["text"], qs=listed), CHECK, 0, 0.0, cpu)["answers"]:
            if 1 <= a["n"] <= len(qs):
                qs[a["n"] - 1]["check"] = a["answer"]
    return {**p, "generator": model, "qs": qs}


def gen(a) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "raw.jsonl"
    done = {json.loads(x)["id"] for x in open(raw, encoding="utf-8")} if raw.exists() else set()
    todo = [p for p in passages() if p["id"] not in done][:a.limit or None]
    print(f"passages to do: {len(todo)} (done before: {len(done)})", flush=True)
    spent = a.out / "seconds.txt"                                 # time used so far, so that a restart does not start the hours again
    before, t0, bad = float(spent.read_text()) if spent.exists() else 0.0, time.time(), 0
    with open(raw, "a", encoding="utf-8", newline="\n") as f:
        for i, p in enumerate(todo, 1):
            used = before + time.time() - t0
            spent.write_text(f"{used:.0f}")
            if a.hours and used > a.hours * 3600:
                print(f"{a.hours} hours used: stopping with {len(todo) - i + 1} passages left", flush=True)
                break
            if LOCK.exists() and not a.cpu:
                sys.exit("TRAINING.lock: the GPU is training; run this from the queue")
            try:
                row = one(p, a.model, a.cpu)
            except Exception as e:                                 # noqa: BLE001  one bad reply does not stop the run
                bad += 1
                print(p["id"], "failed:", str(e)[:150], flush=True)
                if bad >= 10 and bad > i / 2:
                    sys.exit("more than half of the calls fail: is Ollama running?")
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s each", flush=True)
    print("GEN DONE", flush=True)
    (a.out / "gen_done.txt").write_text("GEN DONE\n")


def norm(t: str) -> str:
    return " ".join(words(t))


def finish(a) -> None:
    from anulm.data.licences import eval_keys, key
    rng = random.Random(29)
    ev, ev_runs = tests()
    private = eval_keys()
    why, rows, seen = Counter(), [], set()
    raw = [json.loads(x) for x in open(a.out / "raw.jsonl", encoding="utf-8")]
    why["quiz page, not book text"] = sum(len(p["qs"]) for p in raw if QUIZ.search(p["text"]))
    raw = [p for p in raw if not QUIZ.search(p["text"])]
    pool = defaultdict(list)
    for p in raw:
        pool[p["lang"], p["group"]].append(p)

    def near(p, q, ans, n):
        """The n passages of the same subject most like the question that do not hold the answer: what a search would bring along."""
        qw = set(words(q))
        c = [x for x in rng.sample(pool[p["lang"], p["group"]], min(60, len(pool[p["lang"], p["group"]]))) if x["id"] != p["id"] and norm(ans) not in norm(x["text"])]
        return sorted(c, key=lambda x: -len(qw & set(words(x["text"]))))[:n]

    for p in raw:
        hi, text = p["lang"] == "hi", norm(p["text"])
        for q in p["qs"]:
            ques, ans, chk = q["question"].strip(), q.get("answer", "").strip(" .।"), q.get("check", "").strip(" .।")
            none = "not found" in chk.lower()
            bad = ("length" if not 3 <= len(ques.split()) <= 25 else "talks about the passage" if META.search(ques) else
                   "wrong script" if hi != bool(DEV.search(ques)) else "test overlap" if norm(ques) in ev or runs(ques) & ev_runs or key(ques) in private or key(q.get("hinglish", "")) in private else
                   "duplicate" if norm(ques) in seen else "no check" if not chk else None)
            if not bad and q["there"]:
                aw, cw = set(words(ans)), set(words(chk))
                bad = ("answer not in the passage" if not aw or norm(ans) not in text or len(ans.split()) > 18 else "answer is the question" if aw <= set(words(ques)) else
                       "check found nothing" if none else "check disagrees" if len(aw & cw) < 0.5 * min(len(aw), len(cw)) else None)
            elif not bad and not none:
                bad = "said not there, but the check found an answer"
            if bad:
                why[bad] += 1
                continue
            seen.add(norm(ques))
            rl = q.get("hinglish", "").strip()
            roman = bool(hi and rl and not DEV.search(rl) and rng.random() < 0.4)
            rows.append((p, rl if roman else ques, "hinglish" if roman else p["lang"], ans if q["there"] else None))
    yes, no = [r for r in rows if r[3]], [r for r in rows if not r[3]]
    rng.shuffle(no)
    why["more not-there rows than needed"] += max(0, len(no) - len(yes) // 4)
    rows = yes + no[:len(yes) // 4]                                # one in five says it is not there
    parts = {"train": [], "validation": []}
    for p, ques, style, ans in rows:
        ps = [p] + near(p, ques, ans or "\0", rng.choice((0, 0, 1, 1, 1, 2)))
        rng.shuffle(ps)
        body = "\n\n".join(f"[{i}] {x['text']}" for i, x in enumerate(ps, 1))
        out = ans or NOT_FOUND[p["lang"]]
        h = hashlib.sha256((p["id"] + ques).encode()).hexdigest()
        parts["validation" if int(hashlib.sha256(p["id"].encode()).hexdigest(), 16) % 20 == 0 else "train"].append(
            {"id": f"rb1_{h[:12]}", "question": f"{body}\n\n{'प्रश्न' if p['lang'] == 'hi' else 'Question'}: {ques}", "answer": out, "answers": [out], "lang": f"rc-{p['lang']}",
             "unanswerable": not ans, "question_style": style, "src": p["src"], "srcs": sorted({x["src"] for x in ps}), "passages": [x["id"] for x in ps], "src_passage": p["id"], "generator": p["generator"]})
    man = {"name": "readbook_v1", "for": "v29", "status": "generated, NOT reviewed: do not train on it before REVIEW_readbook_v1.md is written", "publish": False,
           "passages_read": len(raw), "dropped": dict(why), "files": {}, "licences": {
               "anulm_written": "own work (questions and answers by the local qwen3:30b-a3b, Apache 2.0)", "diksha_cc_by": "CC BY 4.0, DIKSHA; only items marked CC BY, none ShareAlike",
               "openstax_cc_by": "CC BY 4.0, OpenStax; only the books licensed CC BY"},
           "attribution": sorted({x["attribution"] for x in raw if x.get("attribution")})}
    for name, rs in parts.items():
        rng.shuffle(rs)
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs).encode("utf-8")
        (a.out / f"{name}.jsonl").write_bytes(data)
        man["files"][name] = {"rows": len(rs), "sha256": hashlib.sha256(data).hexdigest(), "by_question": dict(Counter(r["question_style"] for r in rs)),
                              "not_there": sum(r["unanswerable"] for r in rs), "by_source": dict(Counter(r["src"] for r in rs))}
    (a.out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "attribution"}, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "gen", "finish"])
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="qwen3:30b-a3b")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.cmd == "plan":
        ps = passages()
        print(len(ps), "passages", Counter((p["src"], p["lang"]) for p in ps), f"{len(gold_chunks())} test passages held out")
        for p in ps[:2] + ps[-2:]:
            print(p["id"], p["lang"], len(p["text"].split()), p["text"][:200])
        return
    {"gen": gen, "finish": finish}[a.cmd](a)


if __name__ == "__main__":
    main()
