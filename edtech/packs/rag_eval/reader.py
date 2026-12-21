"""What the model takes out of the passages the search found: the app's prompt, greedy. CPU, below normal priority; goes on where it stopped.

    python -X utf8 edtech/packs/rag_eval/reader.py <checkpoint or adapter> <ours1|ours2|squad|mlqa> <free|force> <out name> [first n]

ours1 / ours2: questions.jsonl with the first one or two passages of the new search. squad / mlqa: the reader's held-out sets (data/rc_eval_*).
force: the first token may not begin "not found in the passages" (the answer is then checked against the passage, as the app does).
"""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
sys.path[:0] = [str(H), str(ROOT)]


def items(which: str):
    T = json.load(open(ROOT / "mobile/android/app/src/main/assets/knowledge.json", encoding="utf-8"))["templates"]
    if not which.startswith("ours"):
        for i, r in enumerate(map(json.loads, open(ROOT / f"data/rc_eval_{which}_{'hi' if which == 'mlqa' else 'en'}.jsonl", encoding="utf-8"))):
            yield {"id": f"{which}{i}", "answers": r["answers"], "unanswerable": r.get("unanswerable", False)}, T[r["lang"]].replace("{q}", r["question"])
        return
    import sweep as S
    e, text = S.Pool(S.packs), {c["id"]: c["text"] for ch, _, _ in S.packs for c in ch}
    for i, r in enumerate(S.rows):
        q = S.conv[r["q"]]
        hits = e.hits(r["q"], None)[:int(which[4:])]
        hi = any("ऀ" <= c <= "ॿ" for c in q)
        body = "\n\n".join(f"[{j + 1}] {text[h['id']]}" for j, h in enumerate(hits))
        yield {"id": f"q{i}", **r, "asked": q, "hits": hits}, T["rc-hi" if hi else "rc-en"].replace("{q}", f"{body}\n\n{'प्रश्न' if hi else 'Question'}: {q}")


def main(ckpt, which, mode, name, first=10**9):
    import psutil
    import torch
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(3)
    from anulm.inference.serve import Engine
    import os
    eng = Engine(str(ROOT / ckpt), os.environ.get("RB_DEVICE", "cpu"))
    m, tok = eng.model, eng.tok
    ban = {tok.encode(p)[0] for p in ("not found in the passages", " not found in the passages", "अनुच्छेदों में उत्तर नहीं मिला", " अनुच्छेदों में उत्तर नहीं मिला")}
    out = H / f"out/{name}.jsonl"
    done = {json.loads(x)["id"] for x in open(out, encoding="utf-8")} if out.exists() else set()
    with open(out, "a", encoding="utf-8") as f, torch.no_grad():
        for n, (r, prompt) in enumerate(items(which)):
            if n >= first or r["id"] in done:
                continue
            ids = tok.encode(prompt)[-(m.cfg.block_size - 48):]
            new = []
            if mode == "force":
                lg = m(torch.tensor([ids], device=eng.device))
                lg = (lg[0] if isinstance(lg, tuple) else lg)[0, -1].float()
                lg[list(ban) + [tok.eos_id]] = -1e9
                new = [int(lg.argmax())]
            o = m.generate(torch.tensor([ids + new], device=eng.device), 48 - len(new), temperature=1.0, top_k=1, eos_id=tok.eos_id)
            new += [t for t in o[0, len(ids) + len(new):].tolist() if t != tok.eos_id]
            f.write(json.dumps({**r, "answer": tok.decode(new).strip().split("\n")[0]}, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main(*sys.argv[1:5], *map(int, sys.argv[5:]))
