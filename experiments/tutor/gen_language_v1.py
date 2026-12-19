"""Language learning practice for Classes 1-12 (English and Hindi), written by the LOCAL model qwen3:30b-a3b
through Ollama (no paid API, nothing leaves the PC). Every passage, poem, question and model answer is new text
written for AnuLM (src anulm_written); the prompt forbids textbook or published text and the judge checks it.

    python -X utf8 experiments/tutor/gen_language_v1.py plan              # the job list, no model call
    python -X utf8 experiments/tutor/gen_language_v1.py gen [--limit N]   # -> data/edtech/language_v1/raw.jsonl
    python -X utf8 experiments/tutor/gen_language_v1.py judge             # -> .../judge.jsonl
    python -X utf8 experiments/tutor/gen_language_v1.py finish            # -> .../{train,validation,dropped}.jsonl
gen and judge append and resume and wait while logs/agent_multistep/TRAINING.lock exists.

One job = one syllabus topic (edtech/syllabus/classes.json, subjects english / hindi, CBSE ids; the same topic id
holds for bseb-N) and one variant seed. The topic decides the job's kind:
  reading   an original passage or poem sized for the class, then 4 questions (2 MCQ with 4 options, 2 short)
  grammar   6 items (MCQ, fill in the blank, or change the sentence), each with the answer and a one-line reason
  writing   one writing task, a model answer of the class's length, and 3-4 points a teacher would mark
  words     6 word items for Classes 1-3: the word, its meaning, a short sentence (and the word in the other language)
  speaking  4 everyday questions with a sample answer a child could say
English items carry `hint_hi`: the question's meaning in simple Hindi, for Hindi-medium children.

The order (CLASSES_ORDER): Classes 6-10, then 5 down to 1, then 11-12 last (owner, 18 Dec: focus on 1-10). judge: a second qwen3 pass at
temperature 0 marks each item ok / wrong (answer wrong, more than one right option, unclear, not this topic, looks
copied from a published text). finish keeps judged-ok items that also pass: the right script (hi >= 60% Devanagari
letters in question and answer; en <= 5% outside hint_hi / why), lengths, MCQ answer is one of 4 distinct options,
no near duplicate (difflib >= 0.9) within a topic, no exact / near (>= 0.85) / shared 8-word run with any eval or
test text (edtech/qa/check_qa.py EVAL_GLOBS), not in the private eval by hash. validation = 1 id-hash bucket in 25.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "edtech" / "qa"))
from anulm.data.ask import as_asked                   # noqa: E402
from anulm.data.licences import check_rows            # noqa: E402
import check_qa as cq                                 # noqa: E402

OUT = ROOT / "data" / "edtech" / "language_v1"
SYL = ROOT / "edtech" / "syllabus" / "classes.json"
LOCK = ROOT / "logs" / "agent_multistep" / "TRAINING.lock"
MODEL = "qwen3:30b-a3b"
SEED = 1218
# 19 Dec hand read: the model's Hindi is not usable (invented idioms and sandhi, questions on poems it never wrote),
# and the same model as judge does not catch that. Hindi topics are written by hand instead.
SKIP_SUBJECTS = {"hindi"}
CLASSES_ORDER = [6, 7, 8, 9, 10, 5, 4, 3, 2, 1, 11, 12]   # owner, 18 Dec: Classes 1-10 first, 11-12 last

# passage length (words) and writing length by class
def size(c: int) -> tuple[int, int]:
    return (30, 60) if c <= 2 else (60, 110) if c <= 5 else (120, 190) if c <= 8 else (180, 260)


def kind_of(t: dict, chapter: str, c: int) -> str:
    s = (t["en"] + " " + chapter).lower()
    if any(w in s for w in ("letter", "diary", "notice", "paragraph", "essay", "article", "report", "invitation",
                            "writing", "media", "creative", "application", "story writing", "message")):
        if not any(w in s for w in ("letters and words", "joined letters", "letters of", "letter sounds")):
            return "writing"
    if any(w in s for w in ("passage", "stor", "poem", "poetry", "prose", "reading", "rhyme", "lesson", "play")):
        return "reading"
    if any(w in s for w in ("speaking", "listening", "asking", "conversation", "greeting")):
        return "speaking"
    if c <= 3 and any(w in s for w in ("word", "letter", "vowel", "matra", "sign", "alphabet", "opposite", "one and many")):
        return "words"
    return "grammar"


def topics() -> list[dict]:
    d = json.load(open(SYL, encoding="utf-8"))
    out = []
    for c in d["classes"]:
        if c["board"] != "cbse":
            continue
        for s in c["subjects"]:
            if s["subject"] not in ("english", "hindi"):
                continue
            for ch in s["chapters"]:
                for t in ch["topics"]:
                    out.append({"class": c["class"], "subject": s["subject"], "chapter": ch["en"], "chapter_hi": ch["hi"],
                                "topic_id": t["id"], "en": t["en"], "hi": t["hi"],
                                "kind": kind_of(t, ch["en"], c["class"])})
    out.sort(key=lambda t: (CLASSES_ORDER.index(t["class"]), t["subject"], t["topic_id"]))
    return out


def jobs(variants: int, classes: set[int] | None = None) -> list[dict]:
    return [{**t, "variant": v, "job": f"{t['topic_id']}.v{v}"} for v in range(variants) for t in topics()
            if classes is None or t["class"] in classes]


# ------------------------------------------------------------------ prompts
RULES_EN = ("Write everything yourself, new, for this app. Do NOT copy or retell any textbook (NCERT, state board) "
            "lesson, poem or story, or any published text; invent your own Indian names, places and events. Simple, "
            "correct English for a Class {c} child in India. Facts must be true.")
RULES_HI = ("पूरा उत्तर (गद्यांश, प्रश्न, विकल्प, उत्तर) केवल हिंदी में, देवनागरी लिपि में लिखो, अंग्रेज़ी में नहीं। सब कुछ अपने शब्दों में, नया लिखो। किसी पाठ्यपुस्तक (NCERT, बोर्ड) का पाठ, कविता या कहानी, या कोई छपी हुई "
            "रचना न लिखो, न दोहराओ; नाम, जगहें और घटनाएँ खुद सोचो। कक्षा {c} के बच्चे के लिए सरल, शुद्ध हिंदी, "
            "देवनागरी में। तथ्य सही हों।")

ITEM = {"type": "object", "properties": {
    "question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}},
    "answer": {"type": "string"}, "why": {"type": "string"}, "hint_hi": {"type": "string"},
    "word": {"type": "string"}, "meaning": {"type": "string"}, "other_lang": {"type": "string"}},
    "required": ["question", "answer"]}
SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}, "passage": {"type": "string"},
                                           "items": {"type": "array", "items": ITEM}}, "required": ["items"]}

TASK_EN = {
    "reading": "First write an original {form} with a title in `title`, {length}, in `passage`. Then 4 items about it: "
               "2 MCQ (`options`: 4 short choices, exactly one right; `answer` = the right option's text) and 2 short "
               "questions (`answer`: 1-2 sentences). Answers must come from the passage.",
    "grammar": "Write 6 practice items on this grammar point: a mix of MCQ (`options`: 4, exactly one right; `answer` = "
               "its text), fill in the blank (use ____ in `question`), and change-the-sentence items. `why`: one short "
               "line saying the rule. Each item must have exactly one correct answer.",
    "writing": "Write ONE writing task of this kind in `question` (the situation and what to write, word limit "
               "{lo}-{hi}), a model answer in `answer` with the right format, and in `why` 3-4 points a teacher marks "
               "(format, content, language), separated by ' | '.",
    "words":   "Write 6 word items for small children: `word` (a common English word), `meaning` (in very simple "
               "English), `other_lang` (the Hindi word in Devanagari), `question` (a short question using the topic, "
               "e.g. the opposite, the plural, the action), `answer`.",
    "speaking": "Write 4 everyday questions a teacher or friend might ask a child on this topic in `question`, and "
                "a sample answer the child could say in `answer` (1-2 short sentences).",
}
TASK_HI = {
    "reading": "पहले `title` में शीर्षक और `passage` में एक नया {form_hi} लिखो, {length_hi}। फिर उस पर 4 प्रश्न: 2 बहुविकल्पी "
               "(`options` में 4 छोटे विकल्प, केवल एक सही; `answer` = सही विकल्प का पाठ) और 2 लघु प्रश्न (`answer` 1-2 "
               "वाक्य)। उत्तर उसी गद्यांश / पद्यांश से हों।",
    "grammar": "इस व्याकरण विषय पर 6 अभ्यास प्रश्न लिखो: बहुविकल्पी (`options` 4, केवल एक सही; `answer` = उसका पाठ), "
               "रिक्त स्थान (`question` में ____) और वाक्य बदलने वाले प्रश्न मिलाकर। `why` में एक छोटी पंक्ति में नियम। "
               "हर प्रश्न का केवल एक सही उत्तर हो।",
    "writing": "इस प्रकार का एक लेखन कार्य `question` में लिखो (स्थिति और क्या लिखना है, शब्द-सीमा {lo}-{hi}), `answer` "
               "में सही प्रारूप में आदर्श उत्तर, और `why` में 3-4 बातें जिन पर अंक मिलते हैं (प्रारूप, विषय-वस्तु, भाषा), "
               "' | ' से अलग।",
    "words":   "छोटे बच्चों के लिए 6 शब्द: `word` (आम हिंदी शब्द), `meaning` (बहुत सरल हिंदी में अर्थ), `other_lang` "
               "(वही शब्द अंग्रेज़ी में), `question` (विषय पर छोटा प्रश्न, जैसे विलोम, बहुवचन, मात्रा), `answer`।",
    "speaking": "इस विषय पर बच्चे से पूछे जा सकने वाले 4 रोज़मर्रा के प्रश्न `question` में, और बच्चा जो उत्तर दे सके "
                "वह `answer` में (1-2 छोटे वाक्य)।",
}


NAMES = ["Aarav", "Meena", "Imran", "Sunita", "Gopal", "Fatima", "Ravi", "Lakshmi", "Kabir", "Pooja", "Deepak", "Salma",
         "Harish", "Neha", "Mohan", "Anjali", "Tenzing", "Kavya", "Raju", "Shabnam", "Vikram", "Geeta", "Sohan", "Nisha",
         "Arjun", "Bholu", "Champa", "Dinesh", "Esha", "Farhan", "Gauri", "Jyoti", "Karan", "Lata", "Manoj", "Rekha"]


def names(j: dict) -> str:
    h = int(hashlib.sha256(j["job"].encode()).hexdigest(), 16)
    return ", ".join(NAMES[(h >> (6 * k)) % len(NAMES)] for k in range(3))


def poem_job(j: dict) -> bool:
    return any(w in (j["en"] + j["chapter"]).lower() for w in ("poem", "poetry", "rhyme"))


def prompt(j: dict) -> str:
    c = j["class"]
    lo, hi = size(c)
    poem = poem_job(j)
    form = "short poem (8-16 lines)" if poem else ("short story" if "stor" in j["en"].lower() else "passage")
    form_hi = "छोटी कविता (8-16 पंक्तियाँ)" if poem else ("छोटी कहानी" if "stor" in j["en"].lower() else "गद्यांश")
    vary = ["about village or school life", "about nature, animals or science around us", "about a festival, a journey or a game",
            "about helping others, health or saving water", "about a market, a farm or a family"][j["variant"] % 5]
    if j["subject"] == "english":
        return (f"Class {c}, English. Topic: {j['en']} (chapter: {j['chapter']}). Theme idea: {vary}.\n"
                + RULES_EN.format(c=c) + "\n" + TASK_EN[j["kind"]].format(form=form, lo=lo, hi=hi,
                length="8-16 lines" if poem else f"{lo}-{hi} words")
                + f"\nUse these names if you need people: {names(j)}."
                + "\nFor every item also give `hint_hi`: ONLY the question translated into simple Hindi (Devanagari), "
                  "keeping any blank as ____ and ending with ? if the question does. Never put the answer in hint_hi."
                + "\nReply as JSON.")
    return (f"कक्षा {c}, हिंदी। विषय: {j['hi']} (अध्याय: {j['chapter_hi']}). भाव: {vary}.\n"
            + RULES_HI.format(c=c) + "\n" + TASK_HI[j["kind"]].format(form_hi=form_hi, lo=lo, hi=hi,
                length_hi="8-16 पंक्तियाँ" if poem else f"{lo}-{hi} शब्दों का")
            + f"\nलोगों के नाम चाहिए तो ये लो: {names(j)}।"
            + "\nउत्तर JSON में दो।")


def wait_free():
    while LOCK.exists():
        print("TRAINING.lock: waiting", flush=True)
        time.sleep(300)


def gen(a):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "raw.jsonl"
    done = {json.loads(l)["job"] for l in open(raw, encoding="utf-8")} if raw.exists() else set()
    todo = [j for j in jobs(a.variants, a.classes) if j["job"] not in done]
    todo = todo[:a.limit] if a.limit else todo
    print(f"jobs to do: {len(todo)} (done before: {len(done)})", flush=True)
    t0 = time.time()
    with open(raw, "a", encoding="utf-8", newline="\n") as f:
        for i, j in enumerate(todo, 1):
            wait_free()
            seed = int(hashlib.sha256(f"{SEED}{j['job']}".encode()).hexdigest()[:8], 16)
            t1 = time.time()
            try:
                out = ask_full(a.model, prompt(j), seed=seed, temperature=0.7)
                err = None
            except Exception as e:
                out, err = {"items": []}, str(e)[:200]
            f.write(json.dumps({**j, "generator": a.model, "seed": seed, "seconds": round(time.time() - t1, 1),
                                "title": out.get("title"), "passage": out.get("passage"), "items": out.get("items", []),
                                **({"error": err} if err else {})}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s/job", flush=True)


def ask_full(model, p, seed, temperature, schema=SCHEMA, num_ctx=8192, num_predict=-1):
    """ask() returns only `items`; reading jobs also need `passage`, so this keeps the whole reply."""
    import urllib.request
    from gen_chunk_qa_v18 import URL
    body = {"model": model, "stream": False, "think": False, "format": schema,
            "options": {"temperature": temperature, "num_ctx": num_ctx, "seed": seed, "num_predict": num_predict},
            "messages": [{"role": "user", "content": p}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as f:
        return json.loads(json.loads(f.read())["message"]["content"])


# ------------------------------------------------------------------ judge
JSCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
    "n": {"type": "integer"}, "ok": {"type": "boolean"}, "reason": {"type": "string"}}, "required": ["n", "ok"]}},
    "copied": {"type": "boolean"}}, "required": ["items", "copied"]}


def judge_prompt(g: dict) -> str:
    lines = []
    for n, it in enumerate(g["items"]):
        opt = f"  options: {it.get('options')}" if it.get("options") else ""
        lines.append(f"[{n}] Q: {it.get('question')}{opt}\n    A: {it.get('answer')}" + (f"\n    why: {it['why']}" if it.get("why") else ""))
    p = (f"You check practice items for Class {g['class']} {g['subject']} on the topic '{g['en']}'. Be strict.\n"
         + (f"Passage:\n{g['passage']}\n\n" if g.get("passage") and g["kind"] == "reading" else "")
         + "Items:\n" + "\n".join(lines)
         + "\n\nFor each item n give ok=true only if: the answer is correct (for grammar and idioms: by standard usage a "
           "teacher would accept; an invented idiom or a wrong meaning is not correct) (and, for a passage, supported by it); an "
           "MCQ has exactly one right option and the answer is that option; the item is clear and on this topic; the "
           "language is correct. Otherwise ok=false with a short reason. Set copied=true if the passage or any model "
           "answer looks like a well-known published or textbook text rather than new writing. Reply as JSON.")
    return p


def judge(a):
    raw, jf = OUT / "raw.jsonl", OUT / "judge.jsonl"
    old = [json.loads(l) for l in open(jf, encoding="utf-8")] if jf.exists() else []
    done = {r["job"] for r in old if not r.get("error")}          # a job that failed is judged again; finish() takes its last line
    todo = [json.loads(l) for l in open(raw, encoding="utf-8")]
    todo = [g for g in todo if g["items"] and g["job"] not in done and g["subject"] not in SKIP_SUBJECTS]
    print(f"to judge: {len(todo)}", flush=True)
    t0 = time.time()
    with open(jf, "a", encoding="utf-8", newline="\n") as f:
        for i, g in enumerate(todo, 1):
            wait_free()
            for seed in (0, 1):             # the model sometimes never ends a reply: a length limit, then one more try
                try:
                    v, err = ask_full(a.model, judge_prompt(g), seed=seed, temperature=0.3 * seed, schema=JSCHEMA, num_predict=2500), None
                    break
                except Exception as e:
                    v, err = {"items": [], "copied": None}, str(e)[:200]
            f.write(json.dumps({"job": g["job"], "items_hash": hashlib.sha256(json.dumps(g["items"], ensure_ascii=False).encode()).hexdigest()[:16],
                                "copied": v.get("copied"), "verdicts": v.get("items", []), **({"error": err} if err else {})},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s/job", flush=True)


# ------------------------------------------------------------------ finish
def dev(s: str) -> float:
    return cq.dev_share(s or "")


def finish(a):
    raw = [json.loads(l) for l in open(OUT / "raw.jsonl", encoding="utf-8")]
    jv = {}
    if (OUT / "judge.jsonl").exists():
        for l in open(OUT / "judge.jsonl", encoding="utf-8"):
            r = json.loads(l)
            jv[r["job"]] = r
    rows, dropped, why = [], [], collections.Counter()

    def drop(g, it, reason):
        why[reason.split(":")[0]] += 1
        dropped.append({"job": g["job"], "reason": reason, "question": it.get("question"), "answer": it.get("answer")})

    for g in raw:
        if g["subject"] in SKIP_SUBJECTS:
            for it in g["items"]: drop(g, it, "hand review: Hindi from this model")
            continue
        v = jv.get(g["job"])
        if g.get("error") or not g["items"]:
            why["no reply"] += 1; continue
        if v is None or v.get("error"):
            for it in g["items"]: drop(g, it, "not judged")
            continue
        if v.get("copied"):
            for it in g["items"]: drop(g, it, "judge: looks copied")
            continue
        ok = {x["n"]: x for x in v["verdicts"]}
        passage = (g.get("passage") or "").strip() if g["kind"] == "reading" else ""   # others: not asked for
        if g["kind"] == "reading":
            lo, hi = size(g["class"])
            n = len(cq.words(passage))
            if poem_job(g):
                lo = 25
            if not (0.6 * lo <= n <= 1.5 * hi):
                for it in g["items"]: drop(g, it, f"passage length {n}")
                continue
        for n, it in enumerate(g["items"]):
            q, ans = (it.get("question") or "").strip(), (it.get("answer") or "").strip()
            if not ok.get(n, {}).get("ok"):
                drop(g, it, "judge: " + (ok.get(n, {}).get("reason") or "no verdict")[:80]); continue
            nq, na = len(cq.words(q)), len(cq.words(ans))
            amax = 2 * size(g["class"])[1] if g["kind"] == "writing" else 80
            if not (2 <= nq <= 120 and 1 <= na <= amax):
                drop(g, it, f"length q {nq} a {na}"); continue
            opts = [o.strip() for o in it.get("options") or [] if o.strip()]
            if opts and cq.norm(ans) not in {cq.norm(o) for o in opts}:
                # "The poet sees green fields." for the option "Green fields": take the one option inside the answer
                inside = [o for o in opts if cq.norm(o) and cq.norm(o) in cq.norm(ans)]
                if len(inside) == 1:
                    ans = inside[0]
            if opts:
                if len(opts) != 4 or len({cq.norm(o) for o in opts}) != 4 or cq.norm(ans) not in {cq.norm(o) for o in opts}:
                    drop(g, it, "mcq options"); continue
            if g["subject"] == "hindi":
                if dev(q) < 0.6 or dev(ans) < 0.6 or (passage and dev(passage) < 0.6):
                    drop(g, it, "wrong script"); continue
            else:
                if dev(q + " " + ans + " " + passage) > 0.05:
                    drop(g, it, "wrong script"); continue
                h = (it.get("hint_hi") or "").strip()
                if not q.rstrip().endswith("?"):
                    h = re.sub(r"\s*\?+$", "", h).strip()
                it["hint_hi"] = h
                # a hint is the question in Hindi: Devanagari, the blank kept, a question kept a question
                if h and (dev(h) < 0.5 or ("____" in q and "__" not in h) or (q.rstrip().endswith("?") and not h.rstrip().endswith(("?", "।?")))):
                    why["hint removed"] += 1
                    it["hint_hi"] = ""
            row = {"question": q, "answer": ans, "lang": "hi" if g["subject"] == "hindi" else "en",
                   "class": g["class"], "class_id": f"cbse-{g['class']}", "class_ids": [f"cbse-{g['class']}", f"bseb-{g['class']}"],
                   "subject": g["subject"], "topic_id": g["topic_id"], "kind": g["kind"],
                   "item_kind": "mcq" if opts else ("fill" if "____" in q else "short"),
                   "src": "anulm_written", "generator": g["generator"], "job": g["job"]}
            if opts: row["options"] = opts
            for k in ("why", "hint_hi", "word", "meaning", "other_lang"):
                if (it.get(k) or "").strip(): row[k] = it[k].strip()
            if passage:
                row["passage"] = passage
                row["passage_id"] = "lp_" + hashlib.sha256(passage.encode()).hexdigest()[:10]
                if g.get("title"): row["title"] = g["title"].strip()
            rows.append(row)

    # near duplicates within a topic (question text)
    keep, by = [], collections.defaultdict(list)
    for r in rows:
        nq = cq.norm(r["question"] + " " + r["answer"])
        if any(difflib.SequenceMatcher(None, nq, o).ratio() >= cq.NEAR_DUP for o in by[r["topic_id"]]):
            why["near duplicate"] += 1; dropped.append({"job": r["job"], "reason": "near duplicate", "question": r["question"]}); continue
        by[r["topic_id"]].append(nq); keep.append(r)
    rows = keep
    for r in rows:
        r["id"] = "lang1_" + hashlib.sha256((r["job"] + r["question"]).encode()).hexdigest()[:12]
    rejected = json.load(open(Path(__file__).with_name("reviewed_drops_language_v1.json"), encoding="utf-8"))   # hand read
    for r in rows:
        if r["id"] in rejected:
            why["hand review"] += 1; dropped.append({"job": r["job"], "reason": "hand review: " + rejected[r["id"]], "question": r["question"]})
    rows = [r for r in rows if r["id"] not in rejected]

    # eval / test sets: exact, near, shared 8-word run (questions, answers and passages); private hash
    ev, files = cq.eval_strings()
    evn = [cq.norm(e) for e in ev]
    evset = set(evn)
    idx4 = collections.defaultdict(set)
    for i, e in enumerate(evn):
        ws = e.split()
        for g4 in {tuple(ws[k:k + 4]) for k in range(len(ws) - 3)}:
            idx4[g4].add(i)
    probe = [{"id": r["id"], "question": r["question"], "answer": r["answer"] + " " + r.get("passage", "")} for r in rows]
    run_idx = cq.row_runs(probe, cq.EVAL_RUN)
    firsts = {g8[0] for g8 in run_idx}
    run_hit = set()
    for e in evn:
        for g8 in cq.found_runs(e.split(), cq.EVAL_RUN, run_idx, firsts):
            run_hit.update(rid for rid, _ in run_idx[g8])
    priv = {int(b.split(":")[0].split()[1]) for b in check_rows(rows) if "private eval" in b}
    keep = []
    for i, r in enumerate(rows):
        nq = cq.norm(r["question"])
        ws = nq.split()
        cand = collections.Counter(j for g4 in {tuple(ws[k:k + 4]) for k in range(len(ws) - 3)} for j in idx4.get(g4, ()))
        near = any(difflib.SequenceMatcher(None, nq, evn[j]).ratio() >= 0.85 for j, c in cand.items() if c >= 2)
        reason = ("eval exact" if nq in evset else "eval near duplicate" if near else
                  "eval 8-word run" if r["id"] in run_hit else "private eval hash" if i in priv else None)
        if reason:
            why[reason] += 1; dropped.append({"job": r["job"], "reason": reason, "question": r["question"]}); continue
        keep.append(r)
    rows = keep

    val = [r for r in rows if int(hashlib.sha256((r.get("passage_id") or r["id"]).encode()).hexdigest(), 16) % 25 == 0]   # a passage stays on one side
    train = [r for r in rows if r not in val]
    for name, part in (("train", train), ("validation", val), ("dropped", dropped)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in part:
                f.write(json.dumps(r if name == "dropped" else as_asked(r), ensure_ascii=False) + "\n")
    stats = {"eval_files": len(files), "train": len(train), "validation": len(val), "dropped": dict(why),
             "by_class_subject": dict(collections.Counter(f"{r['class']} {r['subject']}" for r in rows)),
             "by_kind": dict(collections.Counter(r["kind"] for r in rows)),
             "passages": len({r['passage_id'] for r in rows if 'passage_id' in r})}
    json.dump(stats, open(OUT / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def plan(a):
    js = jobs(a.variants, a.classes)
    print(f"{len(js)} jobs ({a.variants} per topic)")
    print(collections.Counter(j["kind"] for j in js))
    print(collections.Counter(f"{j['class']:02d} {j['subject']}" for j in js))
    for j in js[:3]:
        print("---", j["job"], j["kind"]); print(prompt(j))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "gen", "judge", "finish"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--classes", default="", help="e.g. 1-10 or 6,7,8 (default: all)")
    a = ap.parse_args()
    if a.classes:
        lo, _, hi = a.classes.partition("-")
        a.classes = set(range(int(lo), int(hi) + 1)) if hi else {int(c) for c in a.classes.split(",")}
    else:
        a.classes = None
    {"plan": plan, "gen": gen, "judge": judge, "finish": finish}[a.cmd](a)


if __name__ == "__main__":
    main()
