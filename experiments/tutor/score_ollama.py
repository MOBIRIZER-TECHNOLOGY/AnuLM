"""Score a small open model, served by the local Ollama, on the same tutor sets as score_tutor.py.

Same rows, same prompts (score_tutor.prompt_for) and the same scoring (score_tutor.run), so the result
files sit in one table with AnuLM's (score_tutor.py --report). The model gets the prompt as one chat
message, with a short system line, greedy, at most --max-new tokens, thinking off. Local only: the
eval rows never leave the PC. Refused while a training run holds the GPU (gpu_guard).

    python -X utf8 experiments/tutor/score_ollama.py --model llama3.2:1b \
        --sets data/edtech/eval_private/class6_bench_v1_dev.jsonl --out logs/tutor/ollama_llama3.2-1b_class6.json
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_tutor  # noqa: E402

URL = "http://127.0.0.1:11434"
SYSTEM = ("You are a tutor for a Class 6 student in India. Answer the question briefly and correctly, "
          "in the language the question is asked in.")


def post(path: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def make_ask(model: str, max_new: int):
    def ask(row):
        r = post("/api/chat", {"model": model, "stream": False, "think": False, "keep_alive": "10m",
                               "options": {"temperature": 0, "num_predict": max_new},
                               "messages": [{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": score_tutor.prompt_for(row)}]})
        return (r.get("message") or {}).get("content", "").strip()
    return ask


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Ollama model name, e.g. llama3.2:1b")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pull", action="store_true", help="download the model first if Ollama lacks it")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
    import gpu_guard
    gpu_guard.check("cuda")                    # Ollama uses the GPU: never beside a training run
    if a.pull:
        have = {m["name"] for m in json.loads(urllib.request.urlopen(URL + "/api/tags", timeout=30).read())["models"]}
        if a.model not in have:
            print(f"pulling {a.model}", flush=True)
            post("/api/pull", {"model": a.model, "stream": False}, timeout=3600)
    rows = []
    for s in a.sets:
        rs = score_tutor.load_sets([s])
        rows += rs[: a.limit] if a.limit else rs
    t0 = time.time()
    meta = {"ckpt": "ollama_" + a.model.replace(":", "-").replace("/", "_").replace(".", "_"), "model": a.model,
            "sets": [str(s) for s in a.sets], "calc": False, "max_new": a.max_new, "limit": a.limit}
    res = score_tutor.run(rows, make_ask(a.model, a.max_new), Path(a.out), meta)
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    post("/api/generate", {"model": a.model, "keep_alive": 0}, 60)    # free the GPU for the next job
    print(json.dumps({"model": a.model, **res["summary"]["all"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
