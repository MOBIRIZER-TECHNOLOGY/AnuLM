# Train AnuLM

The one guide to start from: what each stage costs, the command for it, and the score that tells you it worked.
Every time and score was measured on one RTX 5070 Ti (16 GB), Windows 11, Python 3.14, torch 2.11 with CUDA 12.8.

**Pick your way in:**

| You want to | Go to | You need |
|---|---|---|
| see training happen once | [2. A toy model](#2-a-toy-model-30-seconds) | any PC |
| prove the whole chain works on your PC | [3. The whole chain, small](#3-the-whole-chain-small) | the starter data, 0.7 GB |
| make your own version of our model | [4. The real stages](#4-the-real-stages), from stage 2 | NVIDIA card with 16 GB, 150 GB of disk, about 16 hours |
| train everything from nothing | [4. The real stages](#4-the-real-stages), from stage 1 | the same card, 235 GB of disk, about 8 days |

**The data is public:** [toonist/AnuLM-data](https://huggingface.co/datasets/toonist/AnuLM-data) on Hugging Face has the cleaned data (139.7 GB), the
starter data (0.7 GB) and this code. Only the gated Kathbath recordings are missing; its page says how to get them. To fetch every source
yourself instead, follow [TRAIN_FROM_SCRATCH.md](TRAIN_FROM_SCRATCH.md).

## 1. Set up

Python 3.11 or newer.

```bash
git clone https://github.com/MOBIRIZER-TECHNOLOGY/AnuLM && cd AnuLM
pip install torch --index-url https://download.pytorch.org/whl/cu128    # NVIDIA card; without one use .../whl/cpu
pip install -r requirements.txt huggingface_hub tokenizers
python -m anulm quickstart
```

`quickstart` checks Python, torch, the card and the packages, and prints the command that fixes anything missing.
With an NVIDIA card it must say that CUDA is available; if not, the CPU build of torch was installed.
Speech and photo training also needs `pip install faster-whisper timm pillow`.

## 2. A toy model (30 seconds)

```bash
python -m anulm quickstart --train
```

Trains a 17M model on a little Shakespeare and prints a sample: 30 seconds on a graphics card, 3 to 6 minutes without.
Expect a validation loss around 1.85. The expert imbalance first rises to 4-8x and then falls below 2x; that is normal.

## 3. The whole chain, small

```bash
hf download toonist/AnuLM-data --repo-type dataset --include "starter/*" --local-dir ..
python -X utf8 tools/reproduce.py --data ../starter --out runs/starter --size small
```

The starter data is a slice of every dataset in the same layout as the full folder. This runs all nine steps with a 42M model:
check, data slices, tokenizer, pretrain, chat, speech and photos, tools, adapter, scoring. **The scores mean nothing**; it
shows that your setup, the code and the data work together. Add `--device cpu` if you have no NVIDIA card.

Measured on 19 December 2026 with `--device cpu` (6 threads, while another training used the card): **26 minutes, every step passed.**

| Step | Time on the CPU |
|---|---|
| check, slices, tokenizer | 4 s |
| pretrain (300 steps; 1,500 on a card) | 9.5 min |
| chat | 2 min |
| speech, photos, reading, intents | 7 min |
| phone tools | 5 min |
| adapter | 3 min |
| scoring | 14 s |

To check the data and score the model you made (add `--device cpu` without a card):

```bash
python -X utf8 tools/test_data.py check --data ../starter
python -X utf8 tools/test_data.py score --data ../starter --ckpt runs/starter/adapter.pt --sets dev     # compare models with these
python -X utf8 tools/test_data.py score --data ../starter --ckpt runs/starter/adapter.pt --sets gate    # once, on the chosen model
```

If a step fails, the message names its log. Fix the cause and run the same command again: finished steps are skipped.
To make the starter data from a full data folder: `python -X utf8 tools/build_starter.py`.

## 4. The real stages

| Stage | What it adds | Command | Time | Disk | Output | Score to expect |
|---|---|---|---|---|---|---|
| **1. Pretrain** | reading and writing Hindi, English and Python | `bash experiments/v2_train.sh` | 7.1 days | 85 GB more for the data, 6.5 GB for the model | `ckpt_base_v2.pt` | validation loss 3.35 |
| **2. Chat** | answering instead of continuing | `python experiments/omni_one.py` (its first part) | 13 min | 1.6 GB | `ckpt_chat_v3.pt` | held-out loss 3.44 → 3.14 |
| **3. Omni** | speech, photos, passages, intents | the same command | 7.2 h with scoring | 150 GB, mostly photos and recordings | `ckpt_omni.pt` | [table below](#scores-of-the-published-omni-model) |
| **4. Phone tools** | writing tool calls | `bash experiments/run_omni_tools.sh` | 4.7 h | 2 GB | `ckpt_omni_tools.pt` | right tool 80.8% of 600 held-out commands |
| **5. Adapter** | choosing tools, calculator steps, tutoring | `bash experiments/run_agent_multistep.sh v17` | 4.2 h | 2 GB | `ckpt_agent_multistep_v17.pt` | tool choice 93.6%, calculator steps 99.1% |
| **6. Phone file** | one 508 MB file for Android | `mobile/speech/export_omni.py` ([how](../mobile/README.md)) | about 1 h with checks | 0.5 GB | `anulm.pte`, `anulm.json` | the phone file matches the PC model |

- **Starting at stage 2?** `omni_one.py` downloads our base ([AnuLM-Base-v2-400M](https://huggingface.co/toonist/AnuLM-Base-v2-400M)) by itself.
- **Only new tool or tutor data?** Rerun stage 5 alone: half a day with scoring.
- **If it stops** (power cut, restart), run the same command again. Pretraining saves every 10,000 steps.
- **Nothing else on the card.** A game or a second job slows every time above.
- **Not solved:** word problems. v17 picks the right sum for 44.4% of our development stories; the pass mark is 90%.

With the full data folder, one command does stages 1 to 5 and the scoring:

```bash
hf download toonist/AnuLM-data --repo-type dataset --include "data/*" --local-dir ..
python -X utf8 tools/pack_media.py unpack --data ../data --delete
python -X utf8 tools/reproduce.py --data ../data --out runs/full --size full --dry-run    # prints every command first
python -X utf8 tools/reproduce.py --data ../data --out runs/full --size full
```

It gives a close model, not the same file. It uses cleaner code data than the released base, and the speech part starts fresh.

### Scores of the published Omni model

Measured on the exported AnuLM-Omni-400M (run 1 in [OMNI.md](OMNI.md)). Word errors and loss: lower is better.

| Test | Score | Must reach |
|---|---|---|
| chat, held-out loss | 3.2555 | 3.30 or lower |
| English speech, word errors | 7.9% | 9.0% or lower |
| Hindi speech, word errors: FLEURS / Kathbath / MUCS | 41.6 / 31.1 / 53.0% | FLEURS 43.0% or lower |
| answers from a passage, SQuAD F1 | 37.8 | 30 or higher |
| the same in Hindi, MLQA F1 | 11.9 | not set; weak |
| intent, BANKING77 / MASSIVE Hindi | 85.0 / 80.3% | BANKING77 80% or higher |
| questions about a photo | 12.6% | 10% or higher; weak |

## 5. Rules that keep the numbers honest

- Never train on, or choose a model by, a test set. They are in `6_tests/` and marked `test` in the registry.
- Change one thing at a time, and score it against the model before it on the same sets.
- Register new data in `datasets/registry.json` with its source, licence and builder.
- NCERT and state board books are all rights reserved: never training data.

## More detail

| Page | Use it for |
|---|---|
| [TRAIN_FROM_SCRATCH.md](TRAIN_FROM_SCRATCH.md) | every download and data step, problems and fixes, the 1B model |
| [RETRAIN_FROM_SCRATCH.md](RETRAIN_FROM_SCRATCH.md) | the data folder and the one-command rebuild |
| [RETRAIN_TIME.md](RETRAIN_TIME.md) | where the times come from |
| [OMNI.md](OMNI.md) | stage 3 in depth: the data mix, every run and its gates |
| [TUTORIAL.md](TUTORIAL.md) | the older Hindi, translation and coder models |
| [DATASETS.md](DATASETS.md) | every source and its licence |
