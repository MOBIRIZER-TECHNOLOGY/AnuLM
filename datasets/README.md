# AnuLM datasets: the clean, versioned set

This folder is the source of truth for what AnuLM is trained and tested on. The aim: anyone,
including an outside party who will not reuse our checkpoints, can rebuild every training set and
retrain AnuLM from scratch, with no file that only exists on one PC.

## Layout

| Path | In git | What |
|---|---|---|
| `datasets/registry.json` | yes | Every dataset: stage, path, builder script, source, licence, content filter |
| `datasets/MANIFEST.md`, `MANIFEST.json` | yes | Rows, size, sha256 and date of every registered file |
| `datasets/clean_<version>.json` | yes | One clean version: each set's rows, hash, source hash and what was dropped |
| `datasets/CHANGELOG.md` | yes | One line per clean version |
| `data/clean/<version>/<stage>/<name>.jsonl` | no (data/ is ignored) | The cleaned copies a training run should read |
| `data/…` | no | The original builds. `data/omni`, `data/v2`, `data/omni_img` are links to `C:/workspace/AnuLM/data` on the build PC |

Stages: `pretrain` (token corpora), `tokenizer`, `sft` (chat, reading, intents), `post`
(tool calls, multi-step, reasoning), `multimodal` (speech and image tasks), `test` (never trained on).

## The rules

1. **Every new dataset is registered** in `registry.json` with its builder script, seed, source and
   licence before it is used for training.
2. **Every training run reads a clean version**, `data/clean/<version>/…`, and the run's script names
   that version. Make a new one with
   `python tools/data_registry.py clean --version vN --note "what changed"`. It drops exact
   duplicates and any row whose question, image or audio clip is in a test set, applies the
   per-set content filter, and logs counts.
3. **Check before training:** `python tools/data_registry.py check` must report no leaks in the
   sets the run uses.
4. **Refresh the manifest** after any data change: `python tools/data_registry.py manifest`, then commit.
5. **Never edit an original in place.** A fix is a builder change plus a new version.
6. **Test sets are only added to, never trained on.** A new test set goes into `registry.json`
   with stage `test`, and the next clean version removes its items from training data.

## Feeding post-training back

Whatever post-training teaches us goes back into a builder, not into a one-off file:

- **A weak spot found on the phone or in an eval** becomes a test item first, in `mobile/agent/*.jsonl`
  or `experiments/reasoning/`, and then a builder rule or template that makes training rows for it.
- **Good examples** (reviewed multi-step traces, computed reasoning rows) are written by a builder
  with a fixed seed and registered as a `post` set.
- **The reasoning data** (`experiments/reasoning/build_train.py`) is built from templates with
  computed answers. The same generator can produce a pretraining slice of worked steps; see the
  retrain recipe below.

## Clean versions so far

- **v1:** exact duplicates and test leaks removed from all 12 jsonl training sets: 662,891 rows.
- **v2:** v1, plus chat answers that claim another assistant's identity are removed (Open Assistant,
  LAION, ChatGPT, "as a language model"): 662,289 rows.
  - Leaks removed in v2, mostly chat questions that are also test questions: dolly 193 into
    chat_heldout, intent 195 into intent_test, intent 144 into toolcall_test.
  - **The chat gate (`chat_heldout ≤ 3.30`) has been measured on questions that were also in
    training. Its past numbers are optimistic.**
  - **Measured 2026-12-13:** 191 of chat_heldout's 300 questions are also in a training set.
    The other 109 (48 en, 61 hi) are `data/chat_heldout_clean.jsonl`. Chat held-out loss, all / clean:

    | checkpoint | all 300 | clean 109 | vs released, clean |
    |---|---|---|---|
    | ckpt_omni.pt (released) | 3.2538 | 3.3353 | |
    | ckpt_omni_tools.pt (phone now) | 3.2915 | 3.3779 | +1.28% |
    | ckpt_agent_multistep_v3.pt | 3.2993 | 3.3857 | +1.51% |
    | ckpt_reasoning_probe.pt (not released) | 3.3287 | 3.4146 | +2.38% |

    The order is the same, so past decisions stand. But the gate's room is a little smaller than
    it looked: 3.30 is +1.42% over the released model, and on the clean set v3 is +1.51%.
    109 rows is small; a larger clean held-out set is still to build.

## Still open (from the 2026-12-12 review)

- [ ] **Commit the `data/next` builders and their manifest.** They live only in
      `C:/workspace/AnuLM/data/next/scripts/`, and Omni run 2, the phone model's ancestor, used them.
- [ ] **Record exact provenance for the shipped phone model:**
  - the run-2 Omni command line;
  - the round-1 tool-call data commit (`fda3a89`);
  - Hugging Face dataset revisions for every download.
- [ ] **Fill every `TODO` source and licence** in `registry.json`. Settle codeparrot GPL/AGPL and the
      opc-sft provenance, record Kathbath's gated terms, and keep the CC BY attribution CSVs.
- [ ] **Pin the environment:** versions in `requirements.txt` or a lockfile.
- [ ] **Remove machine-specific paths:**
  - absolute `C:\workspace\AnuLM\data\…` paths inside the image and audio rows;
  - the hard-coded python and `cd` paths in `experiments/run_*.sh`.
- [ ] **Coverage gaps with no training rows yet:**
  - Hindi answers about photos;
  - calling two people ("mummy aur papa ko call karo");
  - Hinglish multi-command tool calls outside the multistep set;
  - "who is tallest" ordering;
  - weekday sums: only 102 rows.
- [ ] **Remaining quality fixes:**
  - **intent_train:** 23 questions have two different labels.
  - **chat_v6:**
    - 5,447 questions have differing answers;
    - about 222 long answers may be truncated;
    - only 9 rows are Hinglish.
  - **toolcall_validation:** decontaminate against train for rows that differ only in a number.
  - **Test sets:** the toolcall test has only 84 Hinglish rows.

## Retraining from scratch, with reasoning built in

**Time on one RTX 5070 Ti, measured from the logs:** reaching today's phone model takes about
**172–197 GPU-hours** of training (7–8 GPU-days). Downloads and data building add 0.5–2 days, so
plan for **9 days at best and about 2 weeks** in practice. Base pretraining is 158–180 h of that.

**The 400M phone line, in order:**

| Step | What | GPU time |
|---|---|---|
| 0 | Tokenizer: the committed `multi32k`, with a digit-isolating pre-tokenizer (`Split(\p{Nd}, isolated)`), so every digit, ASCII or Devanagari, is one token | CPU, 1 h + 3–5 h re-encoding |
| 1 | Corpus: English, Hindi and code as in `data/v2`, plus math: FineMath-4+ / OpenWebMath (ODC-BY), GSM8K train (MIT, decontaminated against its test set) and 0.2–0.3B tokens of computed worked steps in Hindi, English and Hinglish | CPU, about 1 day |
| 2 | Base pretraining, ending with a math/reasoning anneal: in the last 16%, about 30% math, 12% code, the rest the best English and Hindi | about 160–180 h |
| 3 | Chat SFT on `data/clean/<version>/sft/chat_v6` | 0.2 h |
| 4 | Omni joint training (speech, captions, VQA, reading, intents) | about 8.4 h |
| 5 | Tool calls, then multi-step and reasoning as LoRA with chat replay | about 5 h + 2–4 h |

**What to try first, before a full retrain:** re-warm `ckpt_base_v2.pt` and decay it on the math
mix with the digit tokenizer, 0.3–0.4B tokens (about 7–9 h). This tests the mix cheaply and can
upgrade the phone model directly. The 1B run's own decay phase (from about step 2.33M) can then
use the same mix at no extra GPU cost.

**Expected gains (guesses until measured):**
- The anneal: the reasoning set from 6.9% to 20–40% after the same SFT. Precedent: Llama 3's
  math annealing, and this repo's own §35 decay result.
- One token per digit: +5–15 points on the sums.
- Free-form GSM8K stays under about 10% at 400M.
