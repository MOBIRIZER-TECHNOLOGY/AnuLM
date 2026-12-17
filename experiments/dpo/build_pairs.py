"""DPO pairs from v11's own mistakes on TRAINING questions (never an eval or test set).

For each sampled training question the adapter answers as it does in the evals (reasoning: the serve
Engine with calculator steps, as experiments/reasoning/run_eval.py --calc; tutor: greedy with the loop
guard, as experiments/tutor/score_tutor.py). An answer that is clearly wrong or loops becomes the
REJECTED side of a pair whose CHOSEN side is the row's own reference answer. Right answers and unclear
ones make no pair (they are counted).

  reasoning  data/reasoning/calc_v12/train.jsonl   wrong when the final answer is not the row's key
  tutor      data/edtech/tutor_v14/train.jsonl     wrong when it loops, or misses the reference's
                                                   numbers and shares under 20% of its words

Out: data/edtech/dpo_v1/<task>.jsonl  {question, lang, chosen, rejected, why, src, task, id}
     plus <task>.all.jsonl with every answer and its verdict.

  python -X utf8 experiments/dpo/build_pairs.py --task reasoning --n 2400 --ckpt ckpt_agent_multistep_v11.pt
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "tutor"))

SRC = {"reasoning": ROOT / "data/reasoning/calc_v12/train.jsonl",
       "tutor": ROOT / "data/edtech/tutor_v14/train.jsonl"}
OUT = ROOT / "data/edtech/dpo_v1"
# Our own code-made rows: their manifest source is anulm_written; "gen" keeps the builder name.
GEN_SRC = {"build_calc_train": "anulm_written"}
DEV = str.maketrans("०१२३४५६७८९", "0123456789")
WORD = re.compile(r"[\wऀ-ॿ]+")
LOOP = re.compile(r"(\S+(?:\s+\S+){2,}?)(?:\s+\1){2,}")      # a 3+ word phrase said 3 times in a row


def loops(text: str) -> bool:
    words = text.split()
    if LOOP.search(" ".join(words)):
        return True
    # the same 4-word window three times anywhere
    seen = Counter(tuple(words[i:i + 4]) for i in range(max(0, len(words) - 3)))
    return bool(seen) and max(seen.values()) >= 3


def norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).translate(DEV).lower()


def outside_calc(text: str) -> str:
    return re.sub(r"<<.*?>>", " ", text)


def reasoning_verdict(row: dict, reply: str) -> tuple[str, str]:
    if loops(reply):
        return "bad", "loop"
    key = norm(str(row["key"])).replace(",", "")
    text = norm(reply).replace(",", "")
    if re.fullmatch(r"-?\d+(\.\d+)?", key):
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        return ("ok", "") if nums and nums[-1] == key else ("bad", "number")
    return ("ok", "") if key in norm(outside_calc(reply)) else ("bad", "word")


def tutor_verdict(row: dict, reply: str) -> tuple[str, str]:
    if not reply.strip():
        return "bad", "empty"
    if loops(reply):
        return "bad", "loop"
    ref = norm(row["answer"])
    nums = set(re.findall(r"\d+(?:\.\d+)?", outside_calc(ref)))
    got = norm(reply)
    num_ok = all(n in got for n in nums)
    rw = {w for w in WORD.findall(outside_calc(ref)) if len(w) > 2}
    gw = set(WORD.findall(got))
    share = len(rw & gw) / max(1, len(rw))
    if num_ok and share >= 0.5:
        return "ok", ""
    if not num_ok and share < 0.2:
        return "bad", "off"
    if share < 0.1:
        return "bad", "off"
    return "unclear", ""


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n rows spread evenly over (kind, lang)."""
    rng = random.Random(seed)
    groups: dict = {}
    for r in rows:
        groups.setdefault((r.get("kind"), r.get("lang")), []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    out, i = [], 0
    while len(out) < n and any(i < len(g) for g in groups.values()):
        for g in groups.values():
            if i < len(g) and len(out) < n:
                out.append(g[i])
        i += 1
    return out


def reasoning_ask(ckpt: str, device: str):
    from anulm.data.make_qa import template_for
    from anulm.inference import calc_steps
    from anulm.inference.serve import Engine
    eng = Engine(str(ROOT / ckpt), device)

    def ask(row):
        q = row["question"].strip()
        prompt = template_for(q, eng.qa_templates).format(q=q)
        cont = lambda t: eng.generate(t, 80, 0.0, 0, 0, mode="continue", repetition_penalty=1.1)["completion"]
        return calc_steps.generate(cont, prompt).strip().split("\n")[0]
    return ask


def tutor_ask(ckpt: str, device: str, max_new: int):
    import score_tutor as ST
    complete, count = ST.load_model(ckpt, device)
    return ST.make_ask(complete, max_new=max_new, calc=True, count=count)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=tuple(SRC), required=True)
    p.add_argument("--n", type=int, default=2400)
    p.add_argument("--ckpt", default="ckpt_agent_multistep_v11.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new", type=int, default=120)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()

    rows = [json.loads(l) for l in SRC[a.task].read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.task == "tutor":
        rows = [r for r in rows if r.get("kind") not in ("mcq", "fill")]
    rows = sample(rows, a.n, a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    all_path, pair_path = OUT / f"{a.task}.all.jsonl", OUT / f"{a.task}.jsonl"
    done = {}
    if all_path.exists():
        for l in all_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["question"]] = r
    ask = reasoning_ask(a.ckpt, a.device) if a.task == "reasoning" else tutor_ask(a.ckpt, a.device, a.max_new)
    verdict = reasoning_verdict if a.task == "reasoning" else tutor_verdict
    t0 = time.time()
    with open(all_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if r["question"] in done:
                continue
            reply = ask(r)
            v, why = verdict(r, reply)
            rec = {"task": a.task, "id": r.get("id") or f"{a.task}{i}", "question": r["question"],
                   "lang": r.get("lang"), "kind": r.get("kind"), "reference": r["answer"],
                   "reply": reply, "verdict": v, "why": why, "src": GEN_SRC.get(r.get("src"), r.get("src")), "gen": r.get("src")}
            done[r["question"]] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                c = Counter(x["verdict"] for x in done.values())
                print(f"{i}/{len(rows)} {dict(c)} {time.time() - t0:.0f}s", flush=True)
    recs = [done[r["question"]] for r in rows if r["question"] in done]
    pairs = [{"task": x["task"], "id": x["id"], "question": x["question"], "lang": x["lang"],
              "chosen": x["reference"], "rejected": x["reply"], "why": x["why"], "src": x["src"]}
             for x in recs if x["verdict"] == "bad" and x["reply"].strip() != x["reference"].strip()]
    pair_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pairs), encoding="utf-8")
    print(a.task, dict(Counter(x["verdict"] for x in recs)), dict(Counter(x["why"] for x in recs if x["verdict"] == "bad")),
          "pairs", len(pairs), "->", pair_path)


if __name__ == "__main__":
    main()
