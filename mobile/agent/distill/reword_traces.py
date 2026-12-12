"""Reword composed two-step traces with an open teacher model (AGENT_DISTILL_PLAN.md, Phase 2b).

compose_traces.py makes traces that are right by construction but read like templates. Here a
local teacher model (through Ollama) rewords each message the way a person would say it, and a
rewording is kept only when the checks pass:
- every argument span of the trace is still in it, character for character;
- a calculator trace still computes the same number with the phone's own calculator;
- it differs from the original and from the rewordings already kept;
- the rebuilt rows pass compose_traces.check() (spans of the question, known tools and keys).
The teacher never writes a tool call or a result: those stay the composer's, from the real parsers.

Licence: use a teacher whose outputs may train another model commercially (the plan's Phase 0).
Default qwen3:30b-a3b (Apache 2.0).

    python -X utf8 mobile/agent/distill/reword_traces.py --split train [--model qwen3:30b-a3b] [--limit 50]
Writes data/omni/multistep_reworded_<split>.jsonl (rows, like the composer's) and
data/omni/multistep_reworded_<split>.log.jsonl (every rewording with its verdict, for review).
Resumes: messages already in the log are skipped.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import agent as A               # noqa: E402
import compose_traces as C      # noqa: E402
from anulm.inference import toolcall_decode as D   # noqa: E402

URL = "http://127.0.0.1:11434/api/chat"
LANG = {"en": "English", "hi": "Hindi in Devanagari script", "hi-latn": "Hinglish in Latin script"}
SYSTEM = ("You reword voice commands that people in India give their phone. Keep the meaning and "
          "the order of the two actions. Every phrase listed under KEEP must appear in your reworded "
          "message exactly as written, character for character. Keep the same language and script. "
          "Write THREE rewordings that differ clearly from the original and from each other: change "
          "the verbs and joining words, the word order, add or drop polite or filler words "
          "(please, zara, na, yaar, bhai), or split it into two short sentences. Do not add new "
          "requests, names, numbers or times. Reply with JSON only.")
SCHEMA = {"type": "object", "properties": {"rewordings": {"type": "array", "minItems": 3, "maxItems": 3,
          "items": {"type": "string"}}}, "required": ["rewordings"]}


def traces(split: str) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for line in open(C.OUT / f"multistep_{split}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        by.setdefault(r["message"], []).append(r)
    for rows in by.values():
        rows.sort(key=lambda r: r["step"])
    return by


def spans(rows: list[dict]) -> list[str]:
    out = set()
    for r in rows:
        tool, _, rest = r["answer"].partition(" ")
        for k, v in (json.loads(rest) if rest else {}).items():
            if k not in C.TD.ENUMS and v in r["message"]:
                out.add(v)
    return sorted(out, key=len, reverse=True)


def ask(model: str, msg: str, lang: str, keep: list[str]) -> tuple[list[str], dict]:
    body = {"model": model, "stream": False, "think": False, "format": SCHEMA,
            "options": {"temperature": 1.0, "num_ctx": 2048},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Language: {LANG[lang]}\nMessage: {msg}\nKEEP: "
                          + json.dumps(keep, ensure_ascii=False)}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.load(r)
    try:
        news = [x.strip() for x in json.loads(res["message"]["content"])["rewordings"] if x.strip()]
    except (KeyError, ValueError, TypeError):
        news = []
    return news, res


def rebuild(rows: list[dict], new: str, model: str) -> list[dict] | None:
    """The same steps and results, with the reworded message in every question."""
    q_old, q_new = C.TD.TOOL_Q.format(t=rows[0]["message"]), C.TD.TOOL_Q.format(t=new)
    out = []
    for r in rows:
        r2 = dict(r, question=r["question"].replace(q_old, q_new, 1), message=new,
                  src=r["src"] + "|reword:" + model)
        if C.check(r2):
            return None
        out.append(r2)
    return out


REF_WORD = re.compile(A.REFER.pattern + r"|\banswer\b|\bresult\b|जवाब", re.I)


def cue(tool: str, text: str):
    """Where the phone's own rule for `tool` matches, or None (agent.RULES)."""
    f = A.fold(A.spoken(text))
    hits = [mt.start() for t, pat in A.RULES if t == tool for mt in [re.search(pat, f)] if mt]
    return min(hits) if hits else None


def anchor(tool: str, args: dict, text: str, other_spans: list[str]):
    """A position that stands for one step in `text`: its first span, else its numbers
    (calculator), else where its command word is."""
    pos = [text.find(v) for k, v in args.items() if k not in C.TD.ENUMS and v and v in text]
    if pos:
        return min(pos)
    if tool == "calculator":
        masked = text
        for s in other_spans:
            masked = masked.replace(s, " " * len(s))
        mt = re.search(r"\d", masked)
        return mt.start() if mt else None
    c = cue(tool, text)
    return None if c is None else c


def steps_of(rows: list[dict]) -> list[tuple[str, dict]]:
    out = []
    for r in rows:
        if r["answer"] != "done":
            tool, _, rest = r["answer"].partition(" ")
            out.append((tool, json.loads(rest) if rest else {}))
    return out


DEVA = re.compile(r"[ऀ-ॿ]")
HINGLISH = {"karo", "kar", "do", "dena", "ko", "aur", "phir", "hai", "hain", "hota", "kitna", "bhej", "bhejo",
            "lagao", "laga", "band", "mein", "ki", "ka", "ke", "na", "zara", "yaar", "bhai", "kam", "badhao",
            "dikhao", "lo", "le", "se", "pe", "par", "mujhe", "mera", "meri", "baad", "uske", "dilana", "utha", "jaga"}


def wrong_language(lang: str, text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    deva = sum(bool(DEVA.match(c)) for c in letters)
    if lang == "hi":
        return deva < 0.5 * max(len(letters), 1)
    if deva:
        return True                      # English and Hinglish are in Latin script
    if lang == "hi-latn":
        words = re.findall(r"[a-z]+", text.lower())
        return sum(w in HINGLISH for w in words) < 2
    return False


# ---- Checks added after the person's review of REVIEW_train.md (2026-12-12, 14 of 100 wrong).
# Each one is a meaning change the checks above let through; see AGENT_DISTILL_PLAN.md, Phase 2b.

# Where one action ends and the next begins. Not ":" (it starts a message's text).
JOIN = re.compile(r"[,;!?।]|\.(?!\d)|\b(?:and then|and also|and|then|after that|afterwards|phir|fir|aur|"
                  r"uske baad|iske baad)\b|(?<!\S)(?:और फिर|और|फिर|उसके बाद|इसके बाद|तभी|तब)(?!\S)", re.I)


def masked(text: str, sp: list[str]) -> str:
    """The text with the argument spans blanked, so a message's own words are not judged."""
    for s in sp:
        text = text.replace(s, " " * len(s))
    return text


def chunks(text: str) -> list[tuple[int, int, str]]:
    out, start = [], 0
    for mt in JOIN.finditer(text):
        out.append((start, mt.start(), text[start:mt.start()]))
        start = mt.end()
    out.append((start, len(text), text[start:]))
    return [c for c in out if re.search(r"\w", c[2])]


ENGLISH = {"then", "after", "that", "send", "the", "to", "please", "set", "turn", "and", "result",
           "answer", "message", "it", "of", "for", "my", "a", "on", "off", "is", "what"}


def mixed_hinglish(text: str, sp: list[str]) -> bool:
    """Hinglish with one action in plain English ("…kitna hai, then send the result to Manoj")."""
    for _, _, c in chunks(masked(text, sp)):
        words = re.findall(r"[a-z]+", c.lower())
        hing = sum(w in HINGLISH for w in words)
        eng = sum(w in ENGLISH for w in words)
        if len(words) >= 3 and hing == 0 and eng >= 2:
            return True
    return False


NOT_VERB = {"को", "जो", "वो", "सो", "ko", "jo", "so", "to", "photo", "video", "radio", "zero", "hello",
            "metro", "auto", "kilo", "memo", "info", "pro", "also", "लिए", "liye"}
VERB_HI = re.compile(r"(ो|ें|एँ|एं|िए|इए|िये|ये|ना|ओ)$")
VERB_LATN = re.compile(r"(o|na|en|iye|ie|ye|ein)$")
# English verbs used inside Hinglish ("result send Priya ko").
VERB_EN_IN_HINGLISH = {"send", "call", "set", "add", "save", "dial", "check", "bhej", "laga", "milao"}
QUESTION = {"क्या", "कितना", "कितने", "बताओ", "kya", "kitna", "kitne", "kaun"}


def has_verb(chunk: str, lang: str) -> bool:
    if lang == "en":
        return True
    for w in re.findall(r"[\wऀ-ॿ]+", chunk.lower()):
        if w in QUESTION or w in VERB_EN_IN_HINGLISH or w in ("दो", "do", "dena", "karo", "kar"):
            return True
        if w in NOT_VERB:
            continue
        if (VERB_HI if DEVA.search(w) else VERB_LATN).search(w):
            return True
    return False


def verbless(text: str, lang: str, sp: list[str]) -> int:
    """How many actions have no verb at all ("kam awaaz")."""
    # One word on its own ("अनुलम,", "please,") is an address or a filler, not an action.
    return sum(not has_verb(c, lang) for _, _, c in chunks(masked(text, sp))
               if len(re.findall(r"[\wऀ-ॿ]+", c)) > 1)


# New in the rewording, absent from the original: each changes what the phone is asked to do.
SWAPS = [
    ("past tense, not a request", re.compile(r"दिया|दिये|दिए|गया|गयी|गई|\b(diya|diye|gaya|gayi|sent|called|texted)\b", re.I)),
    ("a condition, not a command", re.compile(r"(?<!\S)(जब|जब भी|अगर)(?!\S)|\b(jab|agar|when|whenever|if)\b", re.I)),
    ("'only then' (तभी)", re.compile(r"तभी|\btabhi\b", re.I)),
    ("'at that time' (तब)", re.compile(r"(?<!\S)तब(?!\S)|\btab\b", re.I)),   # round 2: #34, #40
    ("'share' for a message", re.compile(r"\bshare\b", re.I)),
]
STEP_SWAPS = {  # (tool, what is wrong, pattern) — looked for only in that step's part of the text
    "call": ("dial became add or with", re.compile(r"जोड़|जोड़|के साथ|\b(jod|jodo|add|save|with)\b", re.I)),
    "set_alarm": ("set the alarm became ring it", re.compile(r"बजा|\b(baja|bajao|ring)\b", re.I)),
}
WAKE = re.compile(r"\banulm\b|अनुलम", re.I)


def wake_moved(text: str) -> bool:
    """The wake word is an address at the start, never a contact ("Kavya, ring Anulm", round 2 #85)."""
    if re.search(r",\s*(" + WAKE.pattern + r")\W*$", text, re.I):
        text = re.sub(r",\s*(" + WAKE.pattern + r")\W*$", "", text, flags=re.I)   # "…, Anulm" closing address
    mt = WAKE.search(text)
    before = re.findall(r"[\wऀ-ॿ]+", text[:mt.start()].lower()) if mt else []
    return any(w not in ADDRESS for w in before)


ADDRESS = {"hey", "hi", "ok", "okay", "please", "zara", "suno", "ज़रा", "ज़रा", "कृपया", "अरे", "सुनो"}


def lost_recipient(m: str, new: str, sp: list[str]) -> bool:
    """"dost ko bhej do" must not become "dost ke result" (round 2 #79); "didi ke liye" is fine."""
    for s_ in sp:
        ko = re.compile(re.escape(s_) + r"\s*(ko|को)(?![\wऀ-ॿ])", re.I)
        of = re.compile(re.escape(s_) + r"\s*(ke|ka|ki|के|का|की)(?![\wऀ-ॿ])(?!\s*(liye|लिए|लिये))", re.I)
        if ko.search(m) and of.search(new) and not of.search(m):
            return True
    return False


LEADING = re.compile(r"^\W*(फिर|और|तब|तो|phir|fir|aur|then|and|so)\b", re.I)


def step_chunk(text: str, pos: int | None) -> str:
    if pos is None:
        return ""
    for a, b, c in chunks(text):
        if a <= pos < b:
            return c
    return ""


def meaning_checks(rows: list[dict], new: str) -> list[str]:
    m, lang = rows[0]["message"], rows[0]["lang"]
    sp = spans(rows)
    mm, nm = masked(m, sp), masked(new, sp)
    bad = [why for why, pat in SWAPS if pat.search(nm) and not pat.search(mm)]
    if LEADING.search(nm) and not LEADING.search(mm):
        bad.append("starts with a joining word")
    if wake_moved(new) and not wake_moved(m):
        bad.append("the wake word moved")
    if lost_recipient(m, new, sp):
        bad.append("the recipient lost its ko")
    if lang == "hi-latn" and mixed_hinglish(new, sp) and not mixed_hinglish(m, sp):
        bad.append("one action in English")
    if verbless(new, lang, sp) and not verbless(m, lang, sp):
        bad.append("an action lost its verb")
    steps = steps_of(rows)
    for tool, args in steps:
        if tool in STEP_SWAPS:
            why, pat = STEP_SWAPS[tool]
            others = [s for s in sp if s not in args.values()]
            pos_new = anchor(tool, args, new, others)
            if pat.search(masked(step_chunk(new, pos_new), sp)) and not pat.search(mm):
                bad.append(why)
    # "… and send the answer to X": the answer word must sit in the sending step, not the asking one.
    if rows[0]["src"].startswith("ref") and len(steps) == 2:
        tool, args = steps[1]
        pos = anchor(tool, args, new, [s for s in sp if s not in args.values()])
        part = step_chunk(new, pos)
        orig_part = step_chunk(m, anchor(tool, args, m, [s for s in sp if s not in args.values()]))
        if REF_WORD.search(orig_part) and not REF_WORD.search(part):
            bad.append("the sending step lost the answer")
    return bad


def undecodable(rows: list[dict], new: str) -> bool:
    """Some answer is one the phone's constrained decoder could not write for this message: a span
    that is only part of a word ("25 min" inside "25 minutes"). Same grammar as on the phone, so the
    training data and decoding can never disagree (AGENT_DISTILL_PLAN.md, Phase 3b)."""
    msg = new.encode()
    for r in rows:
        res = [v.encode() for v in D.result_values(r["question"])]
        if D.state((" " + r["answer"]).encode(), msg, res) != "done":
            return True
    return False


def verdict(rows: list[dict], new: str, seen: set[str]) -> list[str]:
    m = rows[0]["message"]
    bad = [f"lost {s!r}" for s in spans(rows) if s not in new]
    if not bad and undecodable(rows, new):
        bad.append("the phone's decoder cannot write a call")
    if wrong_language(rows[0]["lang"], new):
        bad.append("wrong language")
    if not bad:
        bad += meaning_checks(rows, new)
    steps = steps_of(rows)
    # The phone's command word for each step must survive if the original had one.
    for tool, _ in steps:
        if cue(tool, m) is not None and cue(tool, new) is None:
            bad.append(f"lost the {tool} command word")
    # The two steps keep their order.
    if len(steps) == 2 and not bad:
        sp = spans(rows)
        a = [anchor(t, a_, new, [s for s in sp if s not in a_.values()]) for t, a_ in steps]
        if None not in a and a[0] > a[1]:
            bad.append("steps out of order")
    # "… and send the answer to X": the reference must stay, or nothing says what to send.
    if rows[0]["src"].startswith("ref") and not REF_WORD.search(new):
        bad.append("lost the reference to the answer")
    if rows[0]["answer"] == "calculator":
        a, b = A.calc(A.words_to_ops(A.spoken(m))), A.calc(A.words_to_ops(A.spoken(new)))
        if a != b:
            bad.append(f"calculator {a} -> {b}")
    if new == m or new in seen:
        bad.append("not new")
    return bad


def refilter(by: dict, out_rows: Path, out_log: Path, model: str) -> None:
    log = [json.loads(line) for line in open(out_log, encoding="utf-8")]
    kept = 0
    seen_by: dict[str, set[str]] = {}
    with open(out_rows, "w", encoding="utf-8") as fr:
        for d in log:
            rows = by.get(d["was"])
            if rows is None or not d["now"]:
                d["problems"] = d["problems"] or ["no rewording"]
                continue
            seen = seen_by.setdefault(d["was"], set())
            bad = verdict(rows, d["now"], seen)
            new_rows = None if bad else rebuild(rows, d["now"], model)
            if not bad and new_rows is None:
                bad = ["rebuilt rows fail the checks"]
            d["problems"] = bad
            if not bad:
                kept += 1
                seen.add(d["now"])
                for r in new_rows:
                    fr.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_log, "w", encoding="utf-8") as fl:
        for d in log:
            fl.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"refiltered: kept {kept}/{len(log)} -> {out_rows}")


def main():
    ap = argparse.ArgumentParser()
    # train, test, or a --extra file of compose_traces.py ("train_extra_s23" reads multistep_train_extra_s23.jsonl)
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="qwen3:30b-a3b")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many messages (0: all)")
    ap.add_argument("--refilter", action="store_true",
                    help="no teacher calls: re-judge the logged rewordings with the current checks and rewrite the rows")
    args = ap.parse_args()

    by = traces(args.split)
    out_rows = C.OUT / f"multistep_reworded_{args.split}.jsonl"
    out_log = C.OUT / f"multistep_reworded_{args.split}.log.jsonl"
    if args.refilter:
        refilter(by, out_rows, out_log, args.model)
        return
    done = set()
    if out_log.exists():
        for line in open(out_log, encoding="utf-8"):
            done.add(json.loads(line)["was"])
    todo = [m for m in by if m not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(by)} traces, {len(done)} already done, {len(todo)} to do, teacher {args.model}")

    kept = total = toks = 0
    secs = 0.0
    t0 = time.time()
    with open(out_rows, "a", encoding="utf-8") as fr, open(out_log, "a", encoding="utf-8") as fl:
        for i, m in enumerate(todo, 1):
            rows = by[m]
            news, res = ask(args.model, m, rows[0]["lang"], spans(rows))
            toks += res.get("eval_count", 0)
            secs += res.get("eval_duration", 0) / 1e9
            seen: set[str] = set()
            for new in news or [""]:
                bad = verdict(rows, new, seen) if new else ["no rewording"]
                new_rows = None if bad else rebuild(rows, new, args.model)
                if not bad and new_rows is None:
                    bad = ["rebuilt rows fail the checks"]
                total += 1
                if not bad:
                    kept += 1
                    seen.add(new)
                    for r in new_rows:
                        fr.write(json.dumps(r, ensure_ascii=False) + "\n")
                fl.write(json.dumps({"was": m, "now": new, "lang": rows[0]["lang"], "problems": bad},
                                    ensure_ascii=False) + "\n")
            fr.flush()
            fl.flush()
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)} messages, kept {kept}/{total} rewordings, "
                      f"{toks / max(secs, 1e-9):.0f} tokens/s, {el / i:.1f} s per message", flush=True)
    print(f"done: kept {kept}/{total} -> {out_rows}")


if __name__ == "__main__":
    main()
