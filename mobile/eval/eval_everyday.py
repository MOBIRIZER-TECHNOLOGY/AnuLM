"""Answer the everyday-India question set with one checkpoint, the way the phone app does
(template by script, temperature 0.3, top-k 40, repetition penalty 1.15, stop at EOS or a
new "Question:"), and write the answers for grading.

    python mobile/eval/eval_everyday.py --ckpt release/AnuLM-Omni-400M --out mobile/eval/out/omni.jsonl

CPU only (Smart App Control blocks the CUDA build on this PC): runs the sparse MoE path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from anulm.model import AnuLM, load_checkpoint  # noqa: E402
from anulm.inference.repeat_guard import RepeatGuard  # noqa: E402

DEFAULT_T = {"en": "Question: {q}\nAnswer:", "hi": "प्रश्न: {q}\nउत्तर:"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--questions", default=str(Path(__file__).with_name("everyday_in.jsonl")))
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--rep", type=float, default=1.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--read-rep", type=float, default=1.0,
                    help="repetition penalty in read mode (it also hits the passage's own tokens)")
    ap.add_argument("--pack", action="store_true",
                    help="use the offline knowledge pack (mobile/knowledge): safety cards, "
                         "passage reading, plain answer only when nothing matches")
    args = ap.parse_args()
    pack = None
    if args.pack:
        sys.path.insert(0, str(ROOT / "mobile" / "knowledge"))
        from knowledge import Pack, read_prompt, reader_passages, grounded
        pack = Pack.load()
    torch.set_num_threads(args.threads)

    ck = load_checkpoint(args.ckpt)
    cfg = replace(ck["cfg"], moe_impl="sparse")
    model = AnuLM(cfg).eval()
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    model.text_vocab = ck.get("speech_text_vocab")
    tmpl = ck.get("qa_templates") or DEFAULT_T
    from tokenizers import Tokenizer
    tk_path = Path(args.ckpt) / "tokenizer.json" if Path(args.ckpt).is_dir() else \
        ROOT / "release" / "AnuLM-Omni-400M" / "tokenizer.json"      # same multi32k BPE
    tk = Tokenizer.from_file(str(tk_path))
    eos = tk.token_to_id("<|endoftext|>")

    out = open(args.out, "w", encoding="utf-8")
    for line in open(args.questions, encoding="utf-8"):
        r = json.loads(line)
        prompt = tmpl.get(r["lang"], tmpl.get("en")).format(q=r["q"])
        temp, rep, mode, cards = args.temperature, args.rep, "free", []
        if pack:
            plan = pack.plan(r["q"])
            mode, cards = plan["mode"], [p for _, p in plan["hits"]]
            if mode == "card":            # checked text, nothing generated
                r.update(mode=mode, passages=[p["id"] for p in cards], model_answer="",
                         answer="\n\n".join(p["text"] for p in cards), tokens=0, seconds=0.0,
                         ckpt=args.ckpt)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(r["id"], "card", r["passages"], flush=True)
                continue
            if mode == "read":                                       # read greedily
                prompt, temp = read_prompt(r["q"], reader_passages(pack, plan), tmpl), 0.0
                rep = args.read_rep
        ids = torch.tensor([tk.encode(prompt).ids])
        torch.manual_seed(args.seed)
        t0 = time.time()
        stop_q = ("\nQuestion:", "\nप्रश्न:")
        with torch.no_grad():
            guard = RepeatGuard()            # same loop stop as serve.py and the phone (RepeatGuard.kt)
            y = model.generate(ids, args.max_new, temperature=temp, top_k=40,
                               eos_id=eos, repetition_penalty=rep, on_token=guard.hook())
        new = y[0, ids.shape[1]:].tolist()
        if eos in new:
            new = new[:new.index(eos)]
        text = tk.decode(new)
        for s in stop_q:
            text = text.split(s)[0]
        text = text.strip()
        r.update(answer=text, tokens=len(new), seconds=round(time.time() - t0, 1), ckpt=args.ckpt)
        if guard.tripped:
            r["stopped_by_guard"] = guard.tripped
        if pack:
            r.update(mode=mode, passages=[p["id"] for p in cards], model_answer=text)
            if mode == "read":            # the app shows the source passage under the answer,
                src = "Source" if r["lang"] == "en" else "स्रोत"     # and the model's answer
                ok = grounded(text, cards[0])                        # only when grounded
                r["grounded"] = ok
                r["answer"] = (text + "\n\n" if ok else "") + f"{src}: {cards[0]['title']}. {cards[0]['text']}"
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()
        print(r["id"], len(new), "tok", r["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
