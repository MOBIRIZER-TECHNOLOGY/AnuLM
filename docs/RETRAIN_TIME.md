# How long a retrain takes on this PC (RTX 5070 Ti, 16 GB)

> New here? Start with [TRAINING.md](TRAINING.md): every stage with its command, time, disk and expected score. This page is the detail behind it.

Written 2026-12-18 from measured runs on this GPU (logs named below), not from guesses. The
datasets each stage reads are listed in `docs/DATA_REGISTRY.md`
(`python -X utf8 experiments/chain_datasets.py`).

## The chain

| Stage | Launcher | Makes | Measured time | From |
|---|---|---|---|---|
| 1 pretrain (base v2, 400M MoE) | `experiments/v2_train.sh` | `ckpt_base_v2.pt` | **about 7.1 days**: 1.9M steps x 4 x 1,024 = 7.8B tokens at 12,704 tokens/s | `docs/PLAN_1B.md` (speed measured) |
| 2 Omni (speech, photos, chat, intents) | `experiments/omni_one.py --data v2` | `ckpt_omni.pt` | **about 7.2 h** (3,125 steps) | `docs/OMNI.md`, run 1 |
| 3 tools (the phone base) | `experiments/run_omni_tools.sh` | `ckpt_omni_tools.pt` | **4.7 h** (16,789 s) | `logs/omni_tools/` |
| 4 agent adapter (tools, reasoning, tutor) | `experiments/run_agent_multistep.sh v17` | `ckpt_agent_multistep_v17.pt` | **4.2 h** (v16: 15,243 s) | `logs/agent_multistep/v16.log` |
| export + phone check | `mobile/speech/export_omni.py`, `check_all.py` | `anulm.pte` | about 1 h (not timed exactly) | |

## The answers

- **Retrain only the adapter** (new tool or tutor data, the usual case): **about 4-5 hours**, plus
  about 1 h of scoring. This is what we do every few days.
- **Redo post-training** (stages 2-4, keep the pretrained base): **about 16 GPU hours, call it 1 day**
  with scoring.
- **Pretrain from scratch, same 400M model** (stages 1-4): **about 8 days of GPU** (7.1 days + 16 h),
  call it **9-10 days** with scoring and restarts. Before that, the 11.3B-token corpus must be
  downloaded and tokenised again: about 72 GB of text (6.4 bytes per token); not timed, depends on
  the internet speed. The current corpus is still on disk, so a retrain on the same data skips this.
- **Pretrain the bigger 1B model** (`docs/PLAN_1B.md`): 5,360 tokens/s, so **about 24 days** for the
  full 11.3B tokens, or **about 17 days** for 8B. Post-training is about 2.4x slower too (about 1.6
  days). Total **3-4 weeks** of the GPU doing nothing else.

## Assumptions

- The GPU does only this (no games, no other training); a game on the GPU slows every number above.
- Windows Update restarts are fine: pretraining saves every 10,000 steps and resumes.
- Same data sizes as now. More data scales the time about linearly.
- Image features for captions/VQA are cached (`*.feats.f16`); rebuilding the cache from the 57 GB of
  images adds a few hours (not timed).

## What blocks a clean retrain today (from the code review)

1. **5 data folders live in the other checkout** (`C:/workspace/AnuLM/data`: `omni`, `v2`,
   `omni_img`, `raw`, `next`), reached through links in `data/`. On another PC those links break.
   Fix: move that folder into this checkout once (same disk, so a move is instant), and repoint the
   links. Not done: it is the other checkout's data and another session may be using it.
2. `experiments/make_chat_v6.py` and `make_omni_v2_data.py` default to `C:/workspace/AnuLM/data/next`.
3. The chat-gate script `after_agent_multistep.sh` calls (`chat_gate_clean.py`) was in a scratch
   folder that has since been cleared. It needs to be rewritten and committed before the next release gate.
4. Several scripts hard-code `C:/workspace/...` paths (listed in the review); they should read the
   path from the repo root.
