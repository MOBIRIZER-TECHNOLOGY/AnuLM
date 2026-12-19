"""Reasoning tests for AnuLM, scored by a script and checked by a local judge model.

Three steps, each resumable (rows already written are skipped):

  answer  a model answers every item of the set
            --model anulm:<checkpoint.pt>   AnuLM in question mode, greedy (the app's settings)
            --model ollama:<name>          a local Ollama model, e.g. qwen3:30b-a3b as a reference
  judge   a local Ollama model reads question, right answer and the model's answer and says
          CORRECT or WRONG; its agreement with the script says how far the judge can be trusted
  report  accuracy by kind and by language, script and judge side by side

Local models only: an Ollama model that runs on a remote host (a ":cloud" tag) is refused, so no
test item or answer leaves this PC. --cpu keeps an Ollama model off the GPU (num_gpu 0).

    python experiments/reasoning/run_eval.py answer --model anulm:ckpt_omni_tools.pt
    python experiments/reasoning/run_eval.py judge  --answers out/anulm_ckpt_omni_tools.jsonl --judge qwen3:30b-a3b
    python experiments/reasoning/run_eval.py report out/anulm_ckpt_omni_tools.jsonl
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OLLAMA = "http://localhost:11434"
DEV = str.maketrans("०१२३४५६७८९", "0123456789")
# The same answer in the other two languages: a Hindi question answered "yes" is still right.
ALIASES = [["yes", "हाँ", "हां", "haan", "han"], ["no", "नहीं", "nahi", "nahin"],
           ["Monday", "सोमवार", "Somvar"], ["Tuesday", "मंगलवार", "Mangalvar"], ["Wednesday", "बुधवार", "Budhvar"],
           ["Thursday", "गुरुवार", "Guruvar"], ["Friday", "शुक्रवार", "Shukravar"], ["Saturday", "शनिवार", "Shanivar"],
           ["Sunday", "रविवार", "Ravivar"]]


# ------------------------------------------------------------------ script grading
def final(reply: str) -> str:
    """The answer part of a reply: Ollama can return qwen3's reasoning ending in a bare </think>."""
    return reply.rsplit("</think>", 1)[-1].strip() or reply


def grade(row: dict, reply: str) -> bool:
    """Right when the reply's final answer is the item's answer.

    Numbers: the last number in the reply (models restate the question's numbers first).
    Words (days, names, yes/no): the option mentioned last, since a reply often repeats
    "today is Monday" before the answer; for yes/no and names the first one, which is where
    a short answer puts it."""
    text = final(reply).translate(DEV)
    if "options" not in row:
        nums = re.findall(r"-?\d+", text.replace(",", ""))
        return bool(nums) and nums[-1] == row["answer"]
    # Calculator steps are working, not the answer: an order step lists every name
    # (<<last(Ravi > Sita > Rahul)=Rahul>>), so options are looked for outside them.
    low = re.sub(r"<<.*?>>", " ", text).lower()
    hits = []
    for o in row["options"]:
        for w in next((g for g in ALIASES if o in g), [o]):
            pat = re.escape(w.lower())
            pat = r"\b" + pat + r"\b" if w.isascii() else pat
            hits += [(m.start(), o) for m in re.finditer(pat, low)]
    if not hits:
        return False
    hits.sort()
    pick = hits[-1][1] if row["kind"] == "weekday" else hits[0][1]
    return pick == row["answer"]


# ------------------------------------------------------------------ Ollama, local only
def ollama_local(name: str) -> None:
    tags = json.load(urllib.request.urlopen(OLLAMA + "/api/tags", timeout=10))["models"]
    m = next((t for t in tags if t["name"] == name), None)
    if m is None:
        sys.exit(f"{name} is not in Ollama's local list")
    if m.get("remote_host") or name.endswith(":cloud") or "-cloud" in name:
        sys.exit(f"{name} runs on a remote host; only local models are allowed here")


def ollama_chat(name: str, prompt: str, cpu: bool, max_tokens: int) -> str:
    body = {"model": name, "stream": False, "think": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_predict": max_tokens, **({"num_gpu": 0} if cpu else {})}}
    req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()


# ------------------------------------------------------------------ steps
def load(path: Path) -> list[dict]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from anulm.data.standard import from_standard
    return [from_standard(json.loads(l)) for l in open(path, encoding="utf-8")] if path.exists() else []


def answer(a):
    rows = load(Path(a.set))
    kind, _, name = a.model.partition(":")
    out = Path(a.out) if a.out else HERE / "out" / (re.sub(r"[^\w.-]", "_", a.model.replace(".pt", "")) + ".jsonl")
    out.parent.mkdir(exist_ok=True)
    done = {r["id"] for r in load(out)}
    if kind == "anulm":
        import torch
        sys.path.insert(0, str(ROOT))
        from anulm.inference.serve import Engine
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        eng = Engine(str(ROOT / name), dev)
        ask = lambda q: eng.generate(q, 160, 0.0, 0, 0, mode="question", repetition_penalty=1.1)["completion"]
        if a.calc:
            # Calculator steps (anulm/inference/calc_steps.py), as the app runs them: the model writes
            # "<<710 - 40 - 80=", the calculator the result, the model the answer. One line, as in question mode.
            from anulm.data.make_qa import template_for
            from anulm.inference import calc_steps

            def ask(q):
                prompt = template_for(q.strip(), eng.qa_templates).format(q=q.strip())
                cont = lambda t: eng.generate(t, 80, 0.0, 0, 0, mode="continue", repetition_penalty=1.1)["completion"]
                # The answer states the last step's result (calc_steps.copy_final, as the app's reason()).
                return calc_steps.copy_final(calc_steps.generate(cont, prompt, question=q.strip()).strip().split("\n")[0])
    elif kind == "ollama":
        ollama_local(name)
        # qwen3 reasons aloud even with think off: a short cap cuts it mid-sum and the last number
        # is then a partial result, so let it finish.
        ask = lambda q: ollama_chat(name, q + "\nGive the final answer in one short sentence.", a.cpu, a.max_tokens)
    else:
        sys.exit("--model is anulm:<ckpt> or ollama:<name>")
    with open(out, "a", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in done:
                continue
            t = time.time()
            reply = ask(r["q"]).strip()
            r = {**r, "model": a.model, "reply": reply, "seconds": round(time.time() - t, 2), "script_ok": grade(r, reply)}
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(("OK " if r["script_ok"] else "XX ") + r["id"], reply[:80].replace("\n", " "), flush=True)
    print("answers ->", out)


JUDGE = """You are grading an answer to a reasoning question. Ignore language, spelling and extra words;
judge only whether the final answer it gives matches the correct answer.

Question: {q}
Correct answer: {answer}
Answer to grade: {reply}

Reply with exactly one word: CORRECT or WRONG."""


def judge(a):
    ollama_local(a.judge)
    path = Path(a.answers)
    rows = load(path)
    for r in rows:
        if "judge_verdict" in r and r.get("judge") == a.judge:
            continue
        # Reasoning models think aloud before the verdict even when asked not to: let them finish
        # and take the last CORRECT or WRONG they write. No verdict counts as wrong, and is logged.
        # A reply is cut at 800 characters: a model that writes two thousand zeros in a row
        # has no answer to grade, and such a reply made the Ollama server fail (HTTP 500) on
        # every retry. A server error on one item is logged and counts as wrong, like no verdict.
        try:
            v = ollama_chat(a.judge, JUDGE.format(q=r["q"], answer=r["answer"], reply=final(r["reply"])[:800] or "(empty)"), a.cpu, 1024)
        except urllib.error.HTTPError as e:
            print(f"!! {r['id']}: judge server error {e.code}; counted as wrong", flush=True)
            v = ""
        verdicts = re.findall(r"\b(CORRECT|WRONG)\b", v.upper())
        r["judge"], r["judge_ok"], r["judge_verdict"] = a.judge, bool(verdicts) and verdicts[-1] == "CORRECT", \
            verdicts[-1] if verdicts else "none"
        print(("OK " if r["judge_ok"] else "XX ") + r["id"], "script", "OK" if r["script_ok"] else "XX", flush=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def report(a):
    for p in a.answers:
        rows = load(Path(p))
        for r in rows:  # re-grade, so a grader fix applies to old answer files too
            r["script_ok"] = grade(r, r["reply"])
        print(f"\n## {rows[0]['model']}  ({len(rows)} items, median {sorted(r['seconds'] for r in rows)[len(rows)//2]} s)")
        judged = [r for r in rows if "judge_ok" in r]
        for key in ("kind", "lang"):
            by = defaultdict(list)
            for r in rows:
                by[r[key]].append(r)
            print(f"\n| {key} | script | judge |\n|---|---|---|")
            for k, rs in by.items():
                js = [r["judge_ok"] for r in rs if "judge_ok" in r]
                print(f"| {k} | {100*sum(r['script_ok'] for r in rs)/len(rs):.0f}% | " +
                      (f"{100*sum(js)/len(js):.0f}% |" if js else "– |"))
        tot = 100 * sum(r["script_ok"] for r in rows) / len(rows)
        line = f"\nall: script {tot:.1f}%"
        if judged:
            agree = sum(r["script_ok"] == r["judge_ok"] for r in judged)
            line += (f", judge {100*sum(r['judge_ok'] for r in judged)/len(judged):.1f}% ({judged[0]['judge']}), "
                     f"script and judge agree on {agree}/{len(judged)}")
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("answer"); s.add_argument("--model", required=True); s.add_argument("--set", default=str(HERE / "reasoning_set.jsonl"))
    s.add_argument("--out"); s.add_argument("--device"); s.add_argument("--cpu", action="store_true")
    s.add_argument("--max-tokens", type=int, default=2048, help="Ollama models only")
    s.add_argument("--calc", action="store_true", help="AnuLM with calculator steps (<<expr=result>>), as the app")
    s = sub.add_parser("judge"); s.add_argument("--answers", required=True); s.add_argument("--judge", default="qwen3:30b-a3b"); s.add_argument("--cpu", action="store_true")
    s = sub.add_parser("report"); s.add_argument("answers", nargs="+")
    a = ap.parse_args()
    {"answer": answer, "judge": judge, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
