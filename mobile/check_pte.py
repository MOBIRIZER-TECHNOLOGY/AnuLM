"""Run an exported .pte through the ExecuTorch runtime (the same C++ runtime and
XNNPACK kernels the phone uses, built for x86) and compare it with the eager
quantized model token for token.

    python mobile/check_pte.py mobile/out/anulm_omni_8da8w.pte
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPTS = ["What is the capital of India?",
           "भारत की राजधानी क्या है?",
           "Write a short note on saving money."]


def greedy(step, prompt_ids, n, eos):
    """step(tokens (1,S), pos (1,)) -> logits (1, V). Prompt in one chunk, then one token at a time."""
    out = []
    t0 = time.time()
    logits = step(torch.tensor([prompt_ids]), torch.tensor([0]))
    t_prefill = time.time() - t0
    pos = len(prompt_ids)
    t1 = time.time()
    for _ in range(n):
        tok = int(logits[0].argmax())
        if tok == eos:
            break
        out.append(tok)
        logits = step(torch.tensor([[tok]]), torch.tensor([pos]))
        pos += 1
    dt = time.time() - t1
    return out, t_prefill, (len(out) / dt if dt > 0 else 0.0)


def write_golden(pte: Path):
    """Greedy answers of the eager quantized model, for the app's on-device self-test
    (the PC runtime cannot load here: Smart App Control blocks its unsigned DLL)."""
    meta = json.loads(pte.with_suffix(".json").read_text(encoding="utf-8"))
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(ROOT / "release" / meta["source"] / "tokenizer.json"))
    import export_pte
    m, _ = export_pte.build(str(ROOT / "release" / meta["source"]), meta["max_len"], meta.get("fast", False))
    export_pte.quantize(m, meta["quant"], meta["group"], meta["embed"])
    torch.set_num_threads(8)
    cases = []
    for q in PROMPTS:
        tmpl = meta["templates"]["hi" if any("ऀ" <= c <= "ॿ" for c in q) else "en"]
        text = tmpl.format(q=q)
        ids = tk.encode(text).ids
        m.reset()
        with torch.no_grad():
            out, pf, tps = greedy(lambda t, p: m(t, p), ids, 24, meta["eos_id"])
            # Top-1 minus top-2 at every step: the phone's int8 kernels round differently
            # from this simulation (logit gaps up to ~2 seen on 8-bit), so it may pick the
            # other word only where the PC itself was nearly undecided.
            m.reset()
            lg = m(torch.tensor([ids]), torch.tensor([0]))[0]
            margins = []
            for i, t in enumerate(out):
                v = torch.topk(lg, 2).values
                margins.append(round((v[0] - v[1]).item(), 4))
                lg = m(torch.tensor([[t]]), torch.tensor([len(ids) + i]))[0]
        cases.append({"prompt": text, "prompt_ids": ids, "greedy_ids": out, "margins": margins})
        print(f"{q} -> {tk.decode(out)!r}  (PC eager {tps:.1f} tok/s)")
    gold = pte.with_name(pte.stem + "_golden.json")
    gold.write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {gold}")


def main():
    pte = Path(sys.argv[1])
    if "--golden" in sys.argv:
        return write_golden(pte)
    meta = json.loads(pte.with_suffix(".json").read_text(encoding="utf-8"))
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(ROOT / "release" / meta["source"] / "tokenizer.json"))
    eos = meta["eos_id"]

    from executorch.runtime import Runtime
    rt = Runtime.get()
    prog = rt.load_program(str(pte))

    import export_pte
    m, _ = export_pte.build(str(ROOT / "release" / meta["source"]), meta["max_len"], meta.get("fast", False))
    export_pte.quantize(m, meta["quant"], meta["group"], meta["embed"])
    torch.set_num_threads(8)

    ok = True
    for q in PROMPTS:
        tmpl = meta["templates"]["hi" if any("ऀ" <= c <= "ॿ" for c in q) else "en"]
        ids = tk.encode(tmpl.format(q=q)).ids
        method = prog.load_method("forward")         # fresh method = fresh (zeroed) cache
        pte_ids, pf, tps = greedy(lambda t, p: method.execute([t, p])[0], ids, 40, eos)
        m.reset()
        with torch.no_grad():
            eag_ids, _, _ = greedy(lambda t, p: m(t, p), ids, 40, eos)
        same = pte_ids == eag_ids
        ok &= same
        print(f"Q: {q}\nA: {tk.decode(pte_ids)!r}")
        print(f"   prefill {len(ids)} tok {pf * 1000:.0f} ms, decode {tps:.1f} tok/s, "
              f"{'matches eager' if same else 'DIFFERS from eager: ' + repr(tk.decode(eag_ids))}\n")
    print("PTE OK" if ok else "PTE MISMATCH")


if __name__ == "__main__":
    main()
