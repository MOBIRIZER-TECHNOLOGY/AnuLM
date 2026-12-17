"""DPO on v11's own mistakes: continue the v11 adapter so the reference answer beats v11's wrong or looping one.

Policy: the base (ckpt_omni_tools.pt) + v11's LoRA adapters, the adapters trainable, all else frozen.
Reference: the same model before training; its log-probabilities are computed once, before step 1.

  loss = DPO(beta) on (chosen, rejected)                        Rafailov et al. 2023
       + nll * NLL(chosen) per token                            keeps the chosen answers likely (RPO)
       + replay * NLL on agent rows (multi-step, tool calls)    so the planner the phone runs stays put

Pairs: data/edtech/dpo_v1/{reasoning,tutor}.jsonl (experiments/dpo/build_pairs.py, training questions
only). Replay: v11's own agent training files. Holds logs/agent_multistep/TRAINING.lock while it runs.
Writes a checkpoint in v11's format (merged "model" + "lora" + v11's other keys), so every eval loads it.

  python -X utf8 experiments/dpo/train_dpo.py --out ckpt_agent_dpo_v1.pt --steps 400
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LOCK = ROOT / "logs/agent_multistep/TRAINING.lock"
PAIRS = [ROOT / "data/edtech/dpo_v1/reasoning.jsonl", ROOT / "data/edtech/dpo_v1/tutor.jsonl"]
REPLAY = [ROOT / "data/omni/multistep_train_v10.jsonl", ROOT / "data/omni/toolcall_train.jsonl"]
# v2: calculator-step rows too, so the <<expr=value>> format stays (v1 lost the "=" and fell 66 -> 55)
REPLAY_CALC = ROOT / "data/reasoning/calc_v12/train.jsonl"
MAX_ANS = 160          # answer tokens kept (a looping rejected answer is long; its start is what matters)


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_policy(v11: str, base: str, dev: str):
    from anulm.hf_tok import load_tokenizer
    from anulm.lora import apply_lora, load_lora
    from anulm.model import AnuLM, load_checkpoint
    ck = load_checkpoint(str(ROOT / v11), "cpu")
    b = load_checkpoint(str(ROOT / base), "cpu")
    cfg = replace(ck["cfg"], moe_impl="grouped" if dev.startswith("cuda") else "sparse")
    m = AnuLM(cfg)
    m.load_state_dict(b["model"])
    # v11's router bias moved during its training (lora.router_state_dict): put it back
    m.load_state_dict({k: v for k, v in ck["model"].items() if k.endswith("expert_bias")}, strict=False)
    apply_lora(m, r=32, alpha=64)
    load_lora(m, ck["lora"])
    m = m.to(dev)
    m.enable_gradient_checkpointing()
    del b
    return m, ck, load_tokenizer(cfg.tokenizer_path), ck.get("speech_text_vocab") or cfg.vocab_size


def encode(tok, question: str, answer: str, lang):
    from anulm.training.finetune import _pair_ids
    p, a = _pair_ids(tok, {"question": question, "answer": answer, "lang": lang or "hi"})
    return p[-(1024 - MAX_ANS - 1):], a[:MAX_ANS]


def seq_logps(m, tv, batch, dev, starts=None):
    """Sum of answer-token log-probs and answer length for each (prompt, answer) in batch.
    starts[k]: score answer tokens from this index on (the first token where chosen and rejected differ)."""
    emb = m.embed_tokens
    S = max(len(p) + len(a) for p, a in batch)
    eb = torch.zeros(len(batch), S, m.cfg.hidden_size, device=dev, dtype=emb.weight.dtype)
    tb = torch.full((len(batch), S), -1, dtype=torch.long, device=dev)
    for k, (p, a) in enumerate(batch):
        ids = torch.tensor(p + a, device=dev)
        eb[k, :len(ids)] = emb(ids)
        s0 = min(starts[k], len(a) - 1) if starts else 0
        tb[k, len(p) - 1 + s0: len(p) - 1 + len(a)] = ids[len(p) + s0:]
    caught = {}
    h = m.norm.register_forward_hook(lambda _m, _i, out: caught.setdefault("h", out))
    try:
        m(None, None, embeds=eb)
    finally:
        h.remove()
    mask = tb != -1
    logits = m._head(caught["h"][mask])[:, :tv].float()
    lp = torch.log_softmax(logits, -1).gather(1, tb[mask].unsqueeze(1)).squeeze(1)
    row = torch.arange(len(batch), device=dev).unsqueeze(1).expand_as(tb)[mask]
    sums = torch.zeros(len(batch), device=dev).index_add(0, row, lp)
    lens = torch.zeros(len(batch), device=dev).index_add(0, row, torch.ones_like(lp))
    return sums, lens


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v11", default="ckpt_agent_multistep_v11.pt")
    ap.add_argument("--base", default="ckpt_omni_tools.pt")
    ap.add_argument("--out", default="ckpt_agent_dpo_v1.pt")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4, help="pairs per step")
    ap.add_argument("--replay-batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll", type=float, default=0.2)
    ap.add_argument("--replay", type=float, default=0.5)
    ap.add_argument("--held", type=int, default=120, help="pairs held out to watch the margin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default="reasoning,tutor", help="pair files to use, by task name")
    ap.add_argument("--from-diverge", action="store_true",
                    help="DPO terms score only the answer tokens from where chosen and rejected first differ")
    ap.add_argument("--calc-replay", type=int, default=0, help="calculator-step rows added to the replay")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device
    if LOCK.exists():
        sys.exit(f"{LOCK} exists: another training run holds the GPU")
    LOCK.write_text(f"{os.getpid()} dpo {a.out}\n")
    try:
        run(a, dev)
    finally:
        LOCK.unlink(missing_ok=True)


def run(a, dev):
    from anulm.lora import lora_parameters, lora_state_dict, merged_state_dict
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    m, ck, tok, tv = load_policy(a.v11, a.base, dev)
    tasks = set(a.tasks.split(","))
    pairs = [r for p in PAIRS if p.exists() and p.stem in tasks for r in read(p)]
    rng.shuffle(pairs)
    held, train = pairs[:a.held], pairs[a.held:]
    enc = lambda r, side: encode(tok, r["question"], r[side], r.get("lang"))
    replay = []
    for p in REPLAY:
        rows = read(p)
        rng.shuffle(rows)
        replay += [encode(tok, r["question"], r["answer"], r.get("lang")) for r in rows[:4000]]
    if a.calc_replay:
        rows = read(REPLAY_CALC)
        rng.shuffle(rows)
        replay += [encode(tok, r["question"], r["answer"], r.get("lang")) for r in rows[:a.calc_replay]]
    rng.shuffle(replay)
    cache = {}

    def enc_pair(r):
        """(chosen, rejected, start): start = first answer token where they differ (0 without --from-diverge)."""
        if id(r) not in cache:
            c, j = enc(r, "chosen"), enc(r, "rejected")
            s0 = 0
            if a.from_diverge:
                while s0 < min(len(c[1]), len(j[1])) and c[1][s0] == j[1][s0]:
                    s0 += 1
            cache[id(r)] = (c, j, s0)
        return cache[id(r)]

    def pair_logps(chunk):
        e = [enc_pair(r) for r in chunk]
        st = [x[2] for x in e]
        c, _ = seq_logps(m, tv, [x[0] for x in e], dev, st)
        j, _ = seq_logps(m, tv, [x[1] for x in e], dev, st)
        return c, j
    print(f"pairs {len(pairs)} (train {len(train)}, held {len(held)}), replay rows {len(replay)}", flush=True)

    # Reference log-probs, once, before any update
    m.eval()
    ref = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        for i in range(0, len(pairs), 8):
            chunk = pairs[i:i + 8]
            c, j = pair_logps(chunk)
            for r, x, y in zip(chunk, c.tolist(), j.tolist()):
                ref[id(r)] = (x, y)
    print(f"reference log-probs for {len(ref)} pairs", flush=True)

    def margin(rows):
        """Mean DPO margin and how often the chosen answer wins, on rows (no grad)."""
        m.eval()
        wins, tot = 0, 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            for i in range(0, len(rows), 8):
                chunk = rows[i:i + 8]
                c, j = pair_logps(chunk)
                for r, x, y in zip(chunk, c.tolist(), j.tolist()):
                    rc, rj = ref[id(r)]
                    d = (x - rc) - (y - rj)
                    tot += d
                    wins += x > y
        m.train()
        return round(tot / max(1, len(rows)), 3), round(wins / max(1, len(rows)), 3)

    print("step 0 held margin, chosen-wins", margin(held), flush=True)
    params = lora_parameters(m)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    m.train()
    t0, pi, ri = time.time(), 0, 0
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / 20)
        for g in opt.param_groups:
            g["lr"] = lr
        if pi + a.batch > len(train):
            rng.shuffle(train)
            pi = 0
        chunk = train[pi:pi + a.batch]
        pi += a.batch
        rep = replay[ri:ri + a.replay_batch]
        ri = (ri + a.replay_batch) % max(1, len(replay) - a.replay_batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            c, j = pair_logps(chunk)
            fc, cl = seq_logps(m, tv, [enc_pair(r)[0] for r in chunk], dev)   # whole chosen answer, for the NLL
            rc = torch.tensor([ref[id(r)][0] for r in chunk], device=dev)
            rj = torch.tensor([ref[id(r)][1] for r in chunk], device=dev)
            dpo = -F.logsigmoid(a.beta * ((c - rc) - (j - rj))).mean()
            nll = -(fc / cl).mean()
            rs, rl = seq_logps(m, tv, rep, dev)
            rep_nll = -(rs.sum() / rl.sum())
            loss = dpo + a.nll * nll + a.replay * rep_nll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 10 == 0:
            print(f"step {step} loss {loss.item():.4f} dpo {dpo.item():.4f} nll {nll.item():.3f} "
                  f"replay {rep_nll.item():.3f} {time.time() - t0:.0f}s", flush=True)
        if step % 100 == 0 or step == a.steps:
            print(f"step {step} held margin, chosen-wins", margin(held), flush=True)
    out = {k: v for k, v in ck.items() if k not in ("model", "lora")}
    out.update({"model": merged_state_dict(m), "lora": lora_state_dict(m), "step": a.steps,
                "dpo": {"from": a.v11, "pairs": len(pairs), "beta": a.beta, "nll": a.nll, "replay": a.replay,
                        "lr": a.lr, "steps": a.steps, "tasks": a.tasks,
                        "from_diverge": a.from_diverge, "calc_replay": a.calc_replay}})
    torch.save(out, ROOT / a.out)
    print("saved", ROOT / a.out, flush=True)


if __name__ == "__main__":
    main()
