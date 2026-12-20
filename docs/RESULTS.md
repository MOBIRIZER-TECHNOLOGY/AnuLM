# Experiment log

Everything measured in this project, with the setup needed to reproduce it.

Sections 1–5 ran on **CPU** (torch 2.14.0+cpu) — the CUDA-capable GPU on the
machine went unnoticed at first because the CPU-only torch wheel had been
installed, and `torch.cuda.is_available()` dutifully said False. Read those
wall-clock numbers as CPU numbers; comparisons between them are valid because
they share a machine. Section 6 onward runs on the GPU (RTX 5050 8 GB,
torch 2.14.0+cu130, bf16 autocast, fused AdamW).

Read the numbers as *relative* evidence about architecture choices, not as
absolute quality. These are 17M and 47M parameter models.

## What is in here

Sections 1–8 are the two reference presets on CPU, then the first GPU
sizing and the tokenizer; 9–16 are the recipe and architecture ablations
that produced the configuration every released checkpoint uses; 17–21 are
the Hindi ladder that configuration was scaled on; 22–25 are the released
models.

| § | what it measures | the number it produced |
| --- | --- | --- |
| [1](#1-english-tinyshakespeare-112-mb), [2](#2-hindi) | MLA vs GQA at matched steps and at matched wall clock | MLA +0.034 bits/byte per step, GQA ahead per second |
| [3](#3-does-yarn-earn-its-place) | YaRN against a wide `rope_theta`, 2× and 4× the training length | θ=1e4 collapses without YaRN (1.54 → 3.03), is flat with it |
| [4](#4-moe-dispatch-sparse-vs-dense) | the three `moe_impl` paths: speed, Dynamo graphs, equivalence | `dense` bit-identical and 1 graph; `grouped` 1.48× on GPU |
| [5](#5-load-balancing-behaviour) | the aux-loss-free bias rule | imbalance rises before it falls; the `sign()` rule oscillates |
| [6](#6-scaling-to-the-gpu-sizing-base_350m) | sizing a 350M preset to an 8 GB card; AdamW vs Muon | `--grad-ckpt` 6.34 GB vs 15.75; Muon 2.6× slower here |
| [7](#7-the-tokenizer-experiment-bytes-vs-bpe-at-matched-compute) | a 16k Hindi BPE against bytes at matched compute | −0.162 bits/byte — the largest single lever in the project |
| [8](#8-corpus-cleaning-v2) | scrubbing wikitext out of the dump | −0.054 bits/byte |
| [9](#9-the-v4-recipe-ab-at-matched-compute-on-a-shared-benchmark) | documents + sampling without replacement + regularisers | −0.022 bits/byte at matched compute |
| [10](#10-architecture-ablations-on-the-v4-recipe) | shared expert, fine-grained experts, top-k, the window | fine-grained −0.008; the shared expert costs more than it gives |
| [11](#11-the-data-lever-the-whole-dump-at-the-same-compute) | 3.3× unique text at fixed compute | −0.007 |
| [12](#12-the-ablation-winners-together) | the winners combined — the configuration every checkpoint uses | same loss at 76% of the active compute |
| [13](#13-prose-filtering-a-clean-negative) | dropping list-shaped articles | +0.023: a clean negative |
| [14](#14-out-of-register-hindi-wikisource) | scoring on literature instead of Wikipedia | the ranking transfers; the register gap is a flat 0.24 |
| [15](#15-what-the-sliding-window-costs-past-the-training-length) | the sliding window past the training length | nothing — it extrapolates *better* |
| [16](#16-bias_update_rate-for-fine-grained-experts) | `bias_update_rate` with 24 experts | 3e-3; 1e-2 makes balance worse; imbalance costs no loss |
| [17](#17-closing-the-register-gap-wikisource-as-training-data), [18](#18-more-steps-on-more-data-the-mixed-corpus-at-3-the-budget), [21](#21-twice-the-steps-18k--36k-and-what-reaches-the-answers) | Wikisource in the mix, then 3× and 6× the steps | the best Hindi model: 0.588 / 0.648 bits/byte |
| [19](#19-accuracy-a-golden-set) | 600 Hindi cloze items: exact match and 4-way choice | 11.2% / 85.8%, the whole gap on literature |
| [20](#20-fine-tuning-to-answer-questions) | SFT on 56k mined question-answer pairs | names the subject 86% of the time, from 12% |
| [22](#22-three-scripts-one-budget-hindi--english--python-with-a-32k-tokenizer) | Hindi + English + Python on one budget, 32k tokenizer | `ckpt_multi36k`, **AnuLM-Base-400M** |
| [23](#23-questions-in-three-languages) | the QA recipe in all three languages at once | `ckpt_multi_qa`, **AnuLM-Hindi-QA-400M** |
| [24](#24-english--hindi-translation) | 2M sentence pairs, one pass, chrF on FLORES-200 | **41.5 / 43.4**, `ckpt_translate`, **AnuLM-Translate-400M** |
| [25](#25-a-python-coder-700000-steps-then-instruction-tuning) | 700k steps on 2.87B tokens, then instruction tuning | **MBPP 12.5%**, HumanEval 4.9%, **AnuLM-Coder-400M** |
| [26](#26-reading-the-val-loss-what-the-numbers-own-error-is) | what the four quoted decimals are actually worth | the log prints its own error; strided windows land 4-11x closer |
| [27](#27-the-released-400m-past-its-training-length-zero-shot) | the 400M base at 2x and 4x its training length, no retraining | it degrades 0.13, not 1.5; YaRN buys 0.028 at 4x, all of it at the far end |
| [28](#28-training-at-2048-what-it-actually-bought) | continuing that base at 2,048 with YaRN for 10,000 steps | better everywhere, but zero-shot YaRN had already bought most of the *context* |
| [29](#29-lora-against-a-full-fine-tune-at-398m) | is LoRA the right way to fine-tune a model this small? | it works, and at 398M full fine-tuning is still the better default |
| [30](#30-four-thousand-prompts-through-the-serving-path) | what the released models do over 4,131 real prompts | no crashes, no empty replies, and the base degenerates on 81% of greedy continuations |
| [32](#32-the-lab-what-learns-faster-on-one-consumer-gpu) | 35 proxy runs: which training ideas buy more learning per token and per GPU-second | ~2.4x the tokens' worth at 88M / 25M tokens -- but **at 400M it is 0.044 better per token and 43% slower, so not worth it**; the gain is early-training only |
| [33](#33-looking-facts-up-retrieval-plus-a-reader) | BM25 over 405k Wikipedia articles + a reader | retrieval works (8-40 ms, 15/20 top-3); pointer reader F1 37 English but 0/20 demo answers: the backbone is the limit |
| [34](#34-anulm-decide-typed-calibrated-decisions-in-one-pass) | a Jev-style decision model on our own base, BANKING77 | **89.2%** (Jev zero-shot 80.1%, BERT 93.6%); ECE 7.6% -> 2.4%; 53 ms/query |
| [35](#35-a-demo-base-in-a-day-decaying-a-copy-of-the-run) | decaying a copy of the run at 700k for the demo | held-out 3.99 -> **3.39**; reader F1 37 -> **57**; chat answers on topic |

---

## The two presets

| | `tiny_gqa` | `tiny_mla` |
| --- | --- | --- |
| attention | GQA, 6 q-heads / 2 kv-heads | MLA (`kv_lora_rank` 48) |
| layers | 8 | 12 |
| total params | 17.44 M | 47.39 M |
| active per token | 6.60 M (37.9%) | 13.33 M (28.1%) |
| experts | 16, top-2, +1 shared | 16, top-2, +1 shared |
| routing | `n_group=1` (ungrouped) | `n_group=4, topk_group=2` |
| RoPE | `theta=1e6`, no scaling | `theta=1e4`, YaRN-ready |

Both mirror their namesake's *ratios* (`moe_intermediate_size` = hidden/4 vs
hidden/2, dense FFN = 2× vs 4× hidden), not just the name. Sparsity is milder
than the originals: 16 experts top-2 is 12.5%, where the real models run 6/128
and 8/128 (~5%). Top-1 at this scale would be degenerate.

Parameter counts were derived analytically before the code ran and match
`model.num_params()` exactly.

---

## 1. English (tinyshakespeare, 1.12 MB)

`--block-size 256 --batch-size 16`, identical seed and data order.

| | GQA, 1000 steps | GQA, 600 steps | MLA, 600 steps |
| --- | --- | --- | --- |
| **val loss** | **1.5190** | 1.5701 | 1.5467 |
| bits/byte | 2.192 | 2.265 | 2.231 |
| wall clock | 1345 s | **921 s** | 1781 s |
| throughput | 3000 tok/s | 2692 tok/s | 1393 tok/s |
| imbalance peak → final | 5.19× → 1.16× | 3.35× → 1.18× | 7.02× → **1.13×** |

**At matched steps (600), MLA wins** — 1.5467 vs 1.5701, worth 0.034 bits/byte.
It should: 2× the active parameters.

**At matched wall clock, GQA wins outright.** The 1000-step GQA run reaches a
*better* loss (1.5190) in *less* time (1345 s) than MLA needs for 1.5467. Two
extra active parameters bought 0.023 nats per step and cost 1.9× the time per
step.

A first comparison at 1000 vs 600 steps was confounded by differing cosine
schedules — at step 350 the longer run was still at lr 2.52e-4 while the shorter
had decayed to 1.65e-4. The 600-step GQA run above was added specifically to
remove that. Steps 0 and 100 are bit-identical across the two GQA runs
(warmup overlaps), confirming determinism.

---

## 2. Hindi

Corpus from `fetch_hindi.py`, which streams the Hindi Wikipedia bz2 dump and
stops early — **12.59 MB of clean prose from 3.1 MB downloaded (1% of the
240 MB dump)**, 450 articles, 73.8% Devanagari. The API route was abandoned:
Wikipedia returns HTTP 429 within a few requests.

`--block-size 512 --batch-size 8`. The doubled block size is deliberate: Hindi
runs at **2.48 bytes per character**, so a 256-byte window is only ~103
Devanagari characters — barely a sentence. Same tokens per step, twice the
linguistic context.

| | GQA 1000 | MLA 1000 | **GQA 2000** |
| --- | --- | --- | --- |
| **val loss** | 0.7373 | 0.7450 | **0.6734** |
| bits/byte | 1.064 | 1.075 | **0.972** |
| bits/char | 2.64 | 2.67 | **2.41** |
| wall clock | 1859 s | 3221 s | 3345 s |
| imbalance peak → final | 7.80× → 1.25× | 5.41× → 1.34× | → 1.23× |

**MLA's per-step advantage did not survive the language change.** It won by
0.034 bits/byte on Shakespeare and *loses* by 0.011 on Hindi, with 2× the active
parameters and 1.7× the wall clock. Most likely neither model is
capacity-limited here: 1000 steps covers 4.1M tokens of an 11.3M-token split, so
extra parameters have nothing to bite on. tinyshakespeare's 1 MB was small
enough that the bigger model's fit mattered.

**Group-limited routing damped rather than amplified collapse.** Prediction
going in was that Devanagari's clustered byte statistics would make the
group constraint collapse harder. It started *better* balanced (5.41× vs 7.80×)
and merely converged more slowly. Wrong prediction, recorded as such.

**Doubling steps bought 0.092 bits/byte** (1.064 → 0.972), inside the 0.05–0.12
predicted from log-linear scaling, and crossed below 1 bit/byte. Mid-run eval at
step 999 of the 2000-step run was 0.7450 — essentially identical to the
1000-step run's final 0.7373 despite a 6× higher LR at that moment — so the gain
came from the extra steps plus the anneal, not a lucky schedule.

### The tokenizer cost, measured

A byte-level model on Hindi pays 2.48 tokens per character where English pays 1.
The trained model learned UTF-8 unaided: over 1512 generated bytes, **zero
decode errors**, 79.1% Devanagari (corpus 73.8%), 2.58 bytes/char (corpus 2.48).
It inferred that Devanagari costs three bytes and which continuation bytes are
legal, purely from byte statistics, before learning any Hindi.

**bits/byte is misleading across scripts:**

| | bits/byte | bytes/char | **bits/char** |
| --- | --- | --- | --- |
| Hindi | 0.972 | 2.48 | **2.41** |
| English | 2.192 | 1.00 | **2.19** |

Hindi looks twice as good per byte, but UTF-8 continuation bytes are nearly free
to predict and drag the average down. Per character Hindi is *harder*. Always
report bits/char when comparing across scripts.

This is the fertility argument made concrete: every Devanagari character costs
2.48 positions of context, KV cache and latency. Bytes are ~15–20 tokens
per word; a tokenizer fitted to the language brings that to 1-2 (§7).

### Samples

1000 steps, prompt `भारत एक`:
> भारत एक राजीवर्ष राष्ट्रीय कांग्रेस के तर्काण करते हैं, जिसके तौर फैलिक भाषाओं के लोगों का एक बाह्य…

2000 steps, prompt `मुंबई शहर`:
> मुंबई शहर की पुराततिमान विद्वानों में संख्या सम्मिलित हैं। उच्च न्यायालय संस्कृत में प्राचीन काल की मृत्यु के गान में सौंप मध्य कोश नाम किया है।

Clear local improvement — real multi-word constructions (उच्च न्यायालय, प्राचीन
काल, के अनुसार), the `को को` stutter gone, clause structure holding longer.
Still semantically incoherent; 17M parameters. Occasional `ref /ref` leakage is
the wikitext scrubber, not the model.

### The 17M model on the big corpus: stopped at step 999

A 6000-step run of the same 17M `tiny_gqa` on a **107.7 MB** corpus
(`fetch_hindi.py --mb 100`, ~26 MB downloaded, 11% of the dump) — 24.6M tokens
against a 96.9 MB split, i.e. **0.25 epochs**, the first run where no text
would repeat. Prior runs did 0.36 and 2.9 epochs. It was **killed at step 999
of 6000** when the GPU turned up (§6), and never resumed: the 353M took over
that corpus instead. What it left behind, `ckpt_hindi_big.pt` (and a `.last`
that `--resume` would continue from):

| | `ckpt_hindi_2k` (12.6 MB, 2000 steps) | `ckpt_hindi_big` (107.7 MB, 999 of 6000 steps) |
| --- | --- | --- |
| own val | 0.6734 | 0.7486 (`eval @ 499`: 0.8598) |
| bits/byte (own split) | 0.972 | 1.080 |

Not comparable: different val splits (§8 is where that lesson was learned)
and a cosine schedule still near its peak at step 999 of 6000. The CPU
question it was asking — does a 17M model gain from text that never repeats —
was answered at 353M instead (§6, §7, §11).

---

## 3. Does YaRN earn its place?

Both Shakespeare checkpoints were trained at `block_size=256` with plain RoPE.
Evaluated at 2× and 4× that, either naively or with the rotary rebuilt for YaRN
(`factor = length/256`). Same weights, **zero fine-tuning**.
Reproduce with `python -m anulm eval_context --ckpt ckpt_mla.pt`.

Loss by position inside a 1024-byte window:

| positions | `tiny-mla` naive | `tiny-mla` YaRN | `tiny-gqa` naive | `tiny-gqa` YaRN |
| --- | --- | --- | --- | --- |
| 0–256 *(in-distribution)* | **1.5421** | 1.6802 | **1.5076** | 1.6808 |
| 256–512 | 1.7924 | **1.6989** | **1.6046** | 1.7052 |
| 512–768 | 2.8697 | **1.7034** | **1.6861** | 1.6898 |
| 768–1024 | 3.0342 | **1.7131** | 1.8616 | **1.6882** |

**For the MLA preset YaRN is the difference between working and not.** Naive
extension collapses 1.54 → 3.03 as you walk out the window. With YaRN the curve
is nearly flat, 1.68 → 1.71 across a 4× extension.

**For the GQA preset YaRN is a net loss — but a close one.** `rope_theta=1e6`
already extrapolates gently (1.51 → 1.86), so there is less for YaRN to repair,
and on average the repair does not pay for itself: +0.0589 at 512, +0.0260 at
1024. What it buys is the same flat curve the MLA preset gets — it never leaves
1.68–1.71 across the window — so it ties in the third quarter (1.6898 vs 1.6861)
and wins
outright in the fourth (1.6882 vs 1.8616).

**YaRN's price is visible in both**: at 0–256 it is *worse* than naive (1.68 vs
1.54; 1.68 vs 1.51). You trade accuracy on the range you trained for against not
falling apart beyond it. A single averaged number hides this entirely — the
position-bucketed view is what exposes it.

**Correction.** The GQA column was regenerated after a fix. `GQAttention` set
`scale = head_dim**-0.5` and never applied YaRN's logit-temperature term
(`mscale**2`, 1.296 at factor 4), which `MLAttention` had carried since it was
written — so the earlier GQA row measured the band blend alone while the prose
credited both halves, and quoted 1.874×, which is `mscale**2` at a factor of
40, not at the factor 4 measured here. With the term applied, YaRN's far-end
win on GQA roughly doubles (1.6882 vs the previous 1.7854, against naive 1.8616)
and its in-distribution cost grows (1.6808 vs 1.6482). The verdict does not change.
The MLA columns are untouched by the fix and reproduce to the fourth decimal,
which is what says the harness itself is stable.

The two presets are **two answers to long context**: a wide `rope_theta`
(tiny-gqa) or a narrow one with YaRN (tiny-mla). Each strategy wins on its own model.

---

## 4. MoE dispatch: `sparse` vs `dense`

| | eager, `tiny_gqa` | eager, `tiny_mla` | Dynamo | equivalence |
| --- | --- | --- | --- | --- |
| `sparse` (default) | **574 ms/step** | **1407 ms/step** | 9 graphs, 8 breaks | — |
| `dense` | 1350 ms/step | 2955 ms/step | **1 graph, 0 breaks** | bit-identical |

Sparse dispatch uses `nonzero`, whose output shape is data-dependent, so Dynamo
cannot capture it. Setting `capture_dynamic_output_shape_ops` does not help, and
neither does removing the `if sel.numel() == 0` guard — both were tested.
`dense` runs every expert on every token and combines through a one-hot weight
matrix: static shapes, `num_experts/top_k` times the expert FLOPs.

Sparse stays the default (it is what a real MoE does, and it wins in eager); use
`--moe-impl dense` when you want `--compile` to mean something. Graph-break
counts are asserted in tests **in both directions**, so if a future torch stops
breaking on `nonzero` the test fails rather than the docs silently rotting.

---

## 5. Load balancing behaviour

The aux-loss-free bias is the one mechanism the released inference code shows
being *consumed* but never *written* — it is training-time only. Findings from
implementing it:

- **Imbalance rises before it falls, in every run.** At `rate=1e-3` the bias
  moves ±0.05 in 50 steps against sigmoid scores spanning (0,1), so the router
  collapses toward favourites faster than the correction pushes back. Past
  ~step 100 the accumulated bias overtakes it. Peaks observed: 5.19×, 7.02×,
  7.80×, 5.41×; finals: 1.13×–1.34×. **Do not read the early climb as a broken
  balancer.**
- **The rule oscillates and never settles.** `sign()` applies a full-size step
  however small the error. Measured ping-pong: 1.188× ↔ 1.734×, period 2, at
  `rate=0.05` on a frozen batch. Inherent to DeepSeek-V3's rule; harmless in
  real training where the rate is 50× smaller and batch variation averages it.
- **Recovery time is arithmetic.** An overloaded expert's bias falls by `rate`
  while a starved one rises by `rate`, so a skew of `S` closes at `2·rate` per
  step and needs **~`S/(2·rate)` steps** before routing can change at all.
  Measured: skew 3.0 at rate 0.01 shows *zero* movement in 120 steps. Check the
  budget before raising `bias_update_rate` because imbalance looks stuck.

---

## 6. Scaling to the GPU: sizing `base_350m`

Target was "500M on the 8 GB RTX 5050". The arithmetic said Muon would make
443M fit; the measurement said otherwise. All rows: batch 8 × block 512, bf16
autocast, gradient checkpointing on unless stated.

| total params | optimizer | ms/step | tok/s | peak GB | verdict |
| --- | --- | --- | --- | --- | --- |
| 443M | AdamW, no ckpt | 31573 | 130 | 15.75 | WDDM spill, thrashing |
| 443M | AdamW | 2716 | 1508 | 9.74 | still spills |
| 443M | Muon | 6997 | 585 | 7.99 | fits, but 2.6× slower |
| **353M** | **AdamW** | **827** | **4955** | **6.34** | **the preset** |
| 281M | AdamW | 696 | 5887 | 5.15 | headroom |

Two findings worth keeping:

- **Windows WDDM hides OOM.** Exceeding VRAM spills to system RAM instead of
  raising an error — the 443M/no-ckpt row "works" at 12× slowdown. On Linux
  those rows would crash, which is kinder.
- **Muon is the wrong tool for fine-grained MoE on one small GPU.** It converges
  faster per step (3.12 vs 3.50 at step 19 of a smoke run) and stores one
  momentum buffer instead of AdamW's two moments (12 vs 16 bytes/param) — but
  Newton–Schulz runs per-tensor, and this model has 383 small 2D matrices
  (12 experts × 3 matrices × 19 layers + attention), so launch overhead makes it
  **2.6× slower per step**. Muon's wins come on dense models with few large
  matrices; use `--optimizer muon` here only when memory, not time, is the
  constraint. Implementation in `muon.py`.

Final preset: `base_350m` — 353M total / 152M active, 20 layers, hidden 1024,
12 experts top-3 + 1 shared, GQA 16q/4kv, `rope_theta 1e6`. Requires
`--grad-ckpt` (15.75 GB without, 6.34 GB with).

### 353M on Hindi (GPU)

6000 steps on the 107.7 MB corpus (0.25 epochs — no repeated text), batch 8 ×
block 512, bf16 autocast, fused AdamW, `--grad-ckpt`, lr 6e-4, 93 minutes.

```
eval @  499 | val 0.8776
eval @ 1499 | val 0.7093      <- near the 17M's *final* result, a quarter in
eval @ 2999 | val 0.6623      <- past it at the halfway mark
eval @ 4999 | val 0.6228
eval @ 5499 | val 0.5975 | bits/byte 0.862   <- best (saved)
eval @ 5999 | val 0.6072      <- noise; best-val checkpointing earned its keep
```

| | 17M `ckpt_hindi_2k` (CPU) | **353M `ckpt_hindi_350m` (GPU)** |
| --- | --- | --- |
| total / active | 17.4M / 6.6M | 353.3M / 151.5M |
| corpus / epochs | 12.6 MB / 2.9 | 107.7 MB / 0.25 |
| **val loss** | 0.6734 | **0.5975** |
| bits/byte | 0.972 | **0.862** |
| bits/char | 2.41 | **2.14** |
| throughput | 2455 tok/s | **4400 tok/s** |
| wall clock | 56 min | 93 min |

20× the parameters and 8.6× the data bought **0.11 bits/byte** (0.27
bits/char) — real, but a reminder that loss compresses logarithmically; the
sample quality moved more than the number suggests. The 353M output holds
idiomatic multi-clause constructions (`के रूप में जाना जाता है`, consistent
postpositional case) across full sentences where the 17M model managed
fragments. Still not factual — that plausibly needs another order of magnitude
in both parameters and tokens.

Load balancing at 353M behaved like every other run: 3.97× early, 1.28–1.40×
at the end, bf16 notwithstanding — the fp32 router and QK-norm did their jobs;
no instability anywhere in the curve.

## 7. The tokenizer experiment: bytes vs BPE at matched compute

The largest single result in this log. `bpe.py` is a from-scratch byte-level
BPE (stdlib only): 16,384-token vocab trained on the 12.6 MB corpus in **10
seconds** (unique-chunk weighting + incremental pair counts + lazy max-heap),
exact roundtrip by construction, byte fallback for unseen scripts.

Fertility, measured on the held-out 107 MB corpus:

| tokenizer | bytes/token | tokens/word | text in a 512-token window |
| --- | --- | --- | --- |
| bytes | 1.00 | ~15–20 | ~206 Devanagari chars |
| **hi16k BPE** | **9.64** | **1.34** | **~2,000 chars** |

1.34 tokens/word, from 16k tokens and 10 seconds of training. Then two runs differing **only in tokenizer**: same 353M trunk
(the BPE model is 386M total — the extra 33M is the bigger embedding+head),
6000 steps, batch 8 × 512, same schedule, same GPU.

| | byte `ckpt_hindi_350m` | **BPE `ckpt_hindi_bpe`** |
| --- | --- | --- |
| vocab | 259 | 16,384 |
| val loss (nats/token) | 0.5975 | 4.6795 |
| **bits/byte** | 0.862 | **0.700** |
| bits/char | 2.14 | **1.74** |
| text seen per step | ~4 KB | **~39 KB** |
| corpus epochs | 0.25 | 2.4 |
| wall clock | 93 min | 100 min |

Raw losses are incomparable across vocabularies (0.60 vs 4.68 — predicting one
of 16,384 is a harder per-token task than one of 259); bits/byte is the honest
axis, and the `.bin` metadata carries the conversion. **The tokenizer bought
0.162 bits/byte at identical compute — more than the 20× parameter scale-up
bought (0.110)**. Mechanism: every training step witnessed 9.64× more Hindi.

Two caveats, stated rather than hidden. The BPE run cycled its corpus 2.4×
where the byte run never repeated — that asymmetry is inherent to the
comparison (a tokenizer compresses the corpus too), and val loss was still
falling at the end (0.717 → 0.700 over the last 1500 steps), so repetition had
not begun to bite. And the byte model gets one structural consolation: it can
never emit an out-of-vocabulary word, while the BPE model's rare-word tail is
thinner.

Sample quality moved more than either loss number. The BPE model produces
paragraph-length, topic-coherent Wikipedia-register Hindi — a Mumbai prompt
yields a sustained tourism description across eight sentences — where the byte
353M managed correct single sentences and the 17M managed fragments. Still
factually unreliable (invented capitals, "पाकिस्तान और पाकिस्तान के बीच"), and
it inherits the corpus's `ref` leakage verbatim.

Generation is also ~9.6× cheaper per character: 120 generated tokens now yield
~1,150 bytes of text where the byte model needed ~1,200 tokens for the same.

All four Hindi models:

| | params | tokenizer | device | **bits/byte** | bits/char |
| --- | --- | --- | --- | --- | --- |
| `ckpt_hindi_2k` | 17M | bytes | CPU | 0.972 | 2.41 |
| `ckpt_hindi_105b` | 47M | bytes | CPU | 1.075* | 2.67* |
| `ckpt_hindi_350m` | 353M | bytes | GPU | 0.862 | 2.14 |
| **`ckpt_hindi_bpe`** | **386M** | **hi16k** | **GPU** | **0.700** | **1.74** |

*\*1000 steps, not directly comparable to the 2000/6000-step rows.*

## 8. Corpus cleaning: v2

The v1 BPE model had *learned the corpus's markup leakage as a genre feature* —
`ref name=` fragments mid-sentence, and one prompt (क्रिकेट) collapsing entirely
into hallucinated `gallery`/`File:` blocks. Two fixes in `fetch_hindi.py`:
entity-decode **before** tag-stripping (the dump stores tags as `&lt;ref&gt;`,
so v1 stripped tags first and left the unmasked text behind), and `--keep-prob`
sampling across the **whole** dump instead of taking the front 11% (which had
monuments but hardly any cricket).

v2 corpus: 192.4 MB from 100% of the dump at keep-prob 0.3. Per MB:
`ref name` 116.7 → **0.01**, `ref /ref` 182.7 → **0.00**, `.jpg` 19.4 → 2.6;
क्रिकेट mentions 2.4×. Tokenizer retrained on the clean text improved slightly
(1.30 tok/word, 9.79 B/tok). Same 6000-step recipe, ~1.25 epochs.

**Fair comparison requires shared text** — each run's own val split is different
text, so own-val numbers (0.700 dirty, 0.631 clean) don't compare. On an
identical 3.8 MB held-out slice, each model using its own tokenizer:

| | bits/byte on shared text |
| --- | --- |
| v1 (dirty corpus) | 0.6631 |
| **v2 (clean corpus)** | **0.6087** |

**Cleaning bought 0.054 bits/byte** at identical compute — about half what the
tokenizer bought, and for ~30 minutes of scrubber work.

Qualitatively: the v1 failure modes are gone (no `ref` fragments anywhere; the
क्रिकेट prompt now degrades gracefully into prose instead of file-markup) — but
cleaning is whack-a-mole, and removing the dominant artifact promoted the
next ones. v2 samples surface **numeric citation brackets** (`[3] [5] [1]`,
present in the source text and untouched by the scrubber, likely unmasked by the
same entity decoding) and occasional English pseudo-title runs from the broader
article mix. Also spotted: `----` (wikitext horizontal rule) survives. Each is a
one-line scrubber fix for the next data pass; the lesson worth keeping is that
**the model is a magnifying glass for whatever is left in the data** — 0.01% 
contamination is invisible in loss and visible in generation.

Operational note: the run was interrupted twice and recovered both times via
`--resume`. The second recovery exposed a real bug — the resume path loaded the
4.6 GB optimizer checkpoint onto the GPU with `map_location=args.device` and
kept it referenced for the life of the run, forcing permanent WDDM spill
(210 tok/s instead of ~4,400, GPU at 24 W). Fix: load to CPU, let
`Optimizer.load_state_dict` place states, `del` the blob. A kill mid-`torch.save`
also truncated the best-val file once; the `.last` file restored it. Both
behaviours are why the two-file checkpoint scheme exists.

## Reproducing

```bash
# from the repository root
python -m anulm train --preset tiny-gqa --steps 1000 --batch-size 16 --block-size 256
python -m anulm train --preset tiny-mla --data data/hindi.txt --block-size 512 \
                --batch-size 8 --steps 1000
python -m anulm eval_context --ckpt ckpt_mla.pt
python -m tests.test_model
```

Seed is 1337 everywhere and runs are deterministic on identical hardware and
torch version.

## 9. The v4 recipe, A/B at matched compute, on a shared benchmark

Hardware note: sections 6–8 ran on an RTX 5050 8 GB; the machine now carries an
**RTX 5070 Ti 16 GB** (torch 2.11.0+cu128). Wall-clock numbers here are not
comparable to earlier sections; everything else is.

### The benchmark

Own-val numbers cannot be compared across corpora or tokenizers (§8). So:
`make_bench.py` builds one fixed held-out file from a *differently seeded*
sample of the dump (`--seed 2024 --keep-prob 0.05`) and drops every document
whose Devanagari-only signature (three 80-letter windows) appears in **any**
corpus a checkpoint here trained on. The first cut used a plain 200-character
substring probe, which missed articles the v1 scrubber had mangled — and
`ckpt_hindi_bpe` (v1 corpus) scored 0.637 bits/byte on it, "best of all".
With the script-only signature that number is 0.734, worst of the BPE models.
**A benchmark leak of 11% of documents moved a model by 0.1 bits/byte**;
1,225 of 2,572 candidate documents had to go. Final file: 1,347 docs,
13.61 MB, 5.41 M chars. `eval_bench.py` scores in non-overlapping
`block_size` windows, plain `encode` (no EOS, so older models are not
penalised), each checkpoint with its own tokenizer.

### The A/B

Same trunk (`base_350m`, 386M with the 16k head), same corpus *text*
(`hindi_v4.txt`, 194 MB, 21,897 articles with titles), same tokenizer
(`hi16k_v4`), same seed, 6000 steps × 8 × 512, lr 6e-4, `--grad-ckpt`,
`--moe-impl grouped`, bf16.

| | A: old recipe | **B: v4 recipe** |
| --- | --- | --- |
| document boundaries | none (articles run together) | EOS after every article |
| sampling | with replacement (random offsets) | `WindowSampler`, no replacement, 1.41 epochs |
| router regularisers | — | seq-balance 1e-4, z-loss 1e-3 |
| own val (nats/token) | 4.5606 | **4.3728** |
| final imbalance | 1.46× | **1.27×** |
| throughput | 11.8k tok/s | 11.0k tok/s (the regularisers cost ~7%) |
| wall clock | 2080 s | 2241 s |
| **benchmark bits/byte** | 0.6878 | **0.6655** |
| benchmark bits/char | 1.7309 | **1.6747** |

**−0.022 bits/byte at identical compute on identical text, scored without
EOS** (so B gets no credit for the boundary tokens it learned). For scale:
the tokenizer bought 0.162, cleaning 0.054, 20× parameters 0.110. This is a
recipe change, not a data change, and it lands at ~40% of what cleaning did.

Own-val is *not* the fair axis here — B's split contains EOS tokens and
document starts (the first tokens after an EOS are near-unpredictable, which is
why B's *training* loss reads 0.4–0.5 higher than A's all run while its val
reads lower). The benchmark is.

### All eight, one axis

| checkpoint | params | tokenizer | corpus | recipe | **bits/byte** | bits/char |
| --- | --- | --- | --- | --- | --- | --- |
| `ckpt_hindi_2k` | 17M | bytes | v1 12.6 MB | old | 1.0711 | 2.6954 |
| `ckpt_hindi_350m` | 353M | bytes | 107 MB | old | 0.9556 | 2.4046 |
| `ckpt_hindi_bpe` | 386M | hi16k | 107 MB (dirty) | old | 0.7342 | 1.8476 |
| `ckpt_hindi_v2` | 386M | hi16k_v2 | v2 192 MB | old | 0.6810 | 1.7136 |
| `ckpt_hindi_v3` | 386M | hi16k_v3 | v3 192 MB | old | 0.6933 | 1.7446 |
| `ckpt_hindi_v4_base` | 386M | hi16k_v4 | v4 194 MB | old | 0.6878 | 1.7309 |
| **`ckpt_hindi_v4`** | 386M | hi16k_v4 | v4 194 MB | **v4** | **0.6655** | **1.6747** |

Two things the single axis exposes. v2 → v3 → v4_base are the *same recipe*
on three re-fetches of the same dump and land within 0.012 of each other —
that is the corpus-to-corpus noise floor, and the v4 recipe's 0.022 clears it
by 2×. And §8's "cleaning bought 0.054" survives (dirty 0.734 → clean 0.681),
though the shared 3.8 MB slice it was measured on was itself fetched with the
same seed as the training corpora and so was probably partly seen.

### Samples, prompt `मुंबई\n\n` (title, blank line — the document format)

Old recipe, 250 tokens, never stops: a temple that becomes a temple inside a
temple —

> मुंबई के महाराजा के रूप में प्रसिद्ध है। इस कारण से मंदिर के दर्शन करने के
> लिए … यह मंदिर शिव के अवतार के रूप में जाना जाता है और मंदिर में एक मंदिर के
> साथ एक मंदिर के रूप में भी पूजा जाता है। …

v4 recipe, **61 tokens, stopped at EOS**: an article-shaped paragraph that
opens on the subject, gives (invented) population figures, closes on a
summary sentence, and ends —

> मुंबई के रूप में जाना जाता है और इसमें 4000 तक के साथ 4000 से अधिक लोग शामिल
> हैं साथ ही साथ 1400 से अधिक लोगों को भी शामिल किया गया है। भारत में 49% भारत
> में रहते हैं और सभी क्षेत्रों में रहते हैं। यह भारत में सबसे अधिक आबादी वाले
> राज्यों में से एक है।

Still not factual — the numbers are made up, and it calls Mumbai a state —
but it now knows what a document is: where one starts, what its first
sentence does, and when to stop. That is what the EOS bought, and no loss
number shows it.

### Dispatch and decoding, same session

`--moe-impl grouped` vs `sparse` on this trunk, 40-step probes: **11.9k vs
8.0k tok/s** (1.48×), and 328 ms/step flat against 330–560 ms jittering —
`sparse` does a `nonzero` and a `.numel()` per expert per layer, a device sync
each. Decoding `ckpt_hindi_v3`, 300 tokens, batch 1: sparse 16 tok/s with or
without the KV cache; grouped 21 uncached → 28 cached → **33** with the
expert stack cached in eval mode. ~1,000 kernel launches per token is the
ceiling on this machine (no host compiler for Inductor or CUDA graphs), and
it is a serving problem, not a model problem.

## 10. Architecture ablations on the v4 recipe

Five runs, everything identical to §9's run B except one `--cfg` override
each, at a **2000-step** budget (a third of §9's), scored on the shared
benchmark. Directions at 2000 steps are usually the directions at 6000;
magnitudes are not, so read the deltas as rankings.

| | params (total / active) | own val | **bench bits/byte** | Δ vs baseline | wall |
| --- | --- | --- | --- | --- | --- |
| baseline (12×384, top-3, +1 shared) | 386M / 185M | 5.2973 | 0.7970 | — | 770 s |
| no shared expert | 364M / 163M | 5.2773 | 0.7937 | **−0.0033** | 779 s |
| fine-grained 24×192, top-6 | 375M / 185M | **5.2415** | **0.7891** | **−0.0079** | 1209 s |
| top-2 instead of top-3 | 386M / 163M | 5.2812 | 0.7941 | −0.0029 | 1099 s |
| sliding window 256 on layers 0–9 | 386M / 185M | 5.2803 | 0.7953 | −0.0017 | 894 s |

Every ablation beat the baseline, which says the preset is mis-tuned rather
than that any single idea is magic. Three of them beat it with *fewer*
active parameters (no shared expert, top-2) or the same (window), so the
"loss vs FLOPs" story is better than the table looks:

- **Fine-grained experts win outright** — same active FLOPs, −0.008
  bits/byte, the largest single move here. Which is DeepSeek-V3's argument
  (many small experts, higher combinatorial capacity) reproduced at 386M. The
  price is launch count: 24 experts is twice the kernels per layer, 1.57× the
  wall clock in this launch-bound regime, and on a compiled stack that tax
  mostly disappears.
- **The shared expert is not earning its 22M parameters** at this scale on
  this data. Drop it and the model gets *better*. With many more experts and
  far more tokens the trade may differ.
- **Top-2 ≥ top-3**: 12% fewer active parameters, slightly better loss. The
  aux-loss-free balancer keeps top-2 at 1.3× imbalance without trouble.
- **Windowing half the layers is free** on 512-token training, as it should
  be — a 256 window at block 512 removes almost nothing a layer-0 head wants —
  and it is the cheapest KV cache reduction available. It needs a long-context
  eval (`eval_context.py`) to say anything about what it costs beyond 512.

Wall-clock varies ±20% run to run on this box (WDDM, background load); the
kernel-count argument for fine-grained experts is sound, the exact ratio is not.

A combined preset — 24×192 experts, top-4, no shared expert, window on the
lower half — is the obvious next run; it was not made here because each
ablation was run against the baseline alone, and interactions are exactly what
that design cannot see.

## 11. The data lever: the whole dump at the same compute

`fetch_hindi.py --keep-prob 1.0` on the full dump: 72,467 articles, 648 MB.
Every benchmark article removed by title (1,347) plus 47 near-duplicates by
signature, leaving **633.7 MB, 71,073 documents, 62.9M tokens** with a
tokenizer trained on it (`hi16k_full`, 10.07 B/tok). Then §9's run B exactly
— same 6000 × 8 × 512, same recipe — so the only change is 3.3× the unique
text: **0.43 epochs instead of 1.41**.

| | `ckpt_hindi_v4` | **`ckpt_hindi_full`** |
| --- | --- | --- |
| unique tokens / epochs | 19.1M / 1.41 | 62.9M / 0.43 |
| own val (own split) | 4.3728 | 4.3259 |
| **bench bits/byte** | 0.6655 | **0.6586** |
| bench bits/char | 1.6747 | **1.6572** |
| wall clock | 2241 s | 2855 s |

**−0.007 bits/byte.** Real, and small — a third of the recipe change, a
seventh of the tokenizer. This is what the repetition literature predicts:
below ~4 epochs, repeated data is nearly as good as fresh data, so a corpus
that was only being cycled 1.4× had little to gain from not being cycled. The
model is compute-bound at this budget, not data-bound. More data starts
paying when steps go up with it; at 6000 steps the 62.9M tokens are 57%
unseen.

The sample (`मुंबई\n\n`, 34 tokens, stopped at EOS) came out as a stub —
a heading and a list of road and airport names — which the full dump has far
more of than the 30% sample the earlier runs saw (the sampled corpora and this
one share the 600-character floor, but the tail of short list-like articles is
long). One draw at temperature 0.8 is not evidence; it is a reminder that
"more data" changed the *mix*, and a corpus filter on prose density would be
the next data-side lever.

### Where this leaves the log

| lever | bits/byte bought | section |
| --- | --- | --- |
| 16k BPE instead of bytes | 0.162 | §7 |
| 20× parameters + 8.6× data | 0.110 | §6 |
| corpus cleaning | 0.054 | §8 |
| v4 recipe (documents, no-replacement sampling, regularisers) | 0.022 | §9 |
| fine-grained experts (2000-step ablation) | 0.008 | §10 |
| 3.3× unique data at fixed compute | 0.007 | §11 |

Best model on the shared benchmark: **`ckpt_hindi_full`, 0.6586 bits/byte,
1.657 bits/char**. The next order-of-magnitude move is not on this list; it is
more steps on more data, which is a GPU-hours question, not an engineering one.

## 12. The ablation winners together

`--cfg num_experts=24 moe_intermediate_size=192 num_experts_per_tok=4
num_shared_experts=0 sliding_window=256 max_window_layers=10`, v4 recipe on
the full corpus, 6000 steps — §11's `ckpt_hindi_full` is the control.

| | `ckpt_hindi_full` | **`ckpt_hindi_combo`** |
| --- | --- | --- |
| experts | 12×384, top-3, +1 shared | 24×192, top-4, no shared, window 256 on 10/20 layers |
| params total / **active** | 386M / 185M | 364M / **140M** (−24%) |
| own val (same split) | **4.3259** | 4.3334 |
| bench bits/byte | **0.6586** | 0.6595 |
| final imbalance | 1.42× | 1.76× |
| wall clock | 2855 s | **2426 s** (−15%) |

**Same loss, three-quarters of the active compute.** The three ablations that
each won at 2000 steps did not add up to a lower loss at 6000; they added up
to a *cheaper* model at the same loss — +0.001 bits/byte, inside the noise,
for 24% fewer active parameters and 15% less wall clock even with twice the
expert launches. Two readings, both probably true: at 2000 steps the wins
were partly "learns faster early", which a 3× longer schedule erases; and
top-4 of 24 (17%) is a coarser selection than top-6 of 24 (25%), so some of
the fine-grained gain was spent buying the FLOP cut.

Balancing got harder: 24 experts finish at 1.76× against 1.42× — the bias
rule has twice the slots to equalise with the same step size. Raising
`bias_update_rate` for fine-grained configs is the obvious knob, untested.

Samples (`--seed 7`, 200 tokens):

- `मुंबई\n\n` — a "how to reach" section: सड़क मार्ग / हवाई मार्ग paragraphs
  about highways and stations, fluent and repetitive, never stopping.
- `भारतीय क्रिकेट टीम\n\n` — two clean sentences (appointed captain, added to
  the team on 7 December 2019) and EOS at 23 tokens.
- `हिन्दी साहित्य\n\n` — one sentence, then an award list: साहित्य अकादमी
  पुरस्कार −2012, −2002, −2009 … EOS after 186 tokens.

Two of three drift into the list register within a paragraph. That is the
corpus, not the architecture — hence §13.

## 13. Prose filtering: a clean negative

`filter_prose.py` on the full corpus — drop lines under 40 characters that do
not end a sentence, then drop articles with under 40% sentence-ended lines —
keeps 89% of the bytes (63,017 of 71,073 documents, 54.7M tokens with the
same `hi16k_full` tokenizer). Same recipe and budget as `ckpt_hindi_full`.

| | `ckpt_hindi_full` | `ckpt_hindi_prose` |
| --- | --- | --- |
| tokens / epochs | 62.9M / 0.43 | 54.7M / 0.50 |
| own val | 4.3259 | 4.3278 (different split) |
| Wikipedia bench bits/byte | **0.6586** | 0.6818 |
| Wikisource bench bits/byte | **0.8947** | 0.9172 |

**Worse on both, by 0.023.** The Wikipedia loss was predictable — the
benchmark is unfiltered, a quarter of it list-shaped, and the model never saw
a list — but the literature benchmark is pure prose and the prose model loses
there too. So the lines the filter removed were carrying signal: headings and
list items are where names, dates and entity types cluster, and a model that
has seen fewer of them predicts them worse *in running prose as well*. The
samples did come out prose-shaped (a film-release paragraph for `मुंबई`, two
clean sentences and EOS for the cricket prompt) — the filter fixed the
generation register and paid for it in loss. That is a real trade, but it is
not the one the section-11 sample implied: the model's list habit is learned
from data that is also teaching it Hindi.

## 14. Out of register: Hindi Wikisource

`fetch_hindi.py --dump …hiwikisource…` gives 1,426 scanned book pages —
Premchand's कर्मभूमि on the first two — 5.94 MB of literary Hindi that no
checkpoint trained on, no de-duplication needed. Every 386M model:

| checkpoint | corpus / recipe | Wikipedia | **Wikisource** | gap |
| --- | --- | --- | --- | --- |
| `ckpt_hindi_bpe` | v1 dirty, old | 0.7342 | 0.9408 | 0.207 |
| `ckpt_hindi_v2` | v2, old | 0.6810 | 0.9242 | 0.243 |
| `ckpt_hindi_v3` | v3, old | 0.6933 | 0.9350 | 0.242 |
| `ckpt_hindi_v4_base` | v4, old | 0.6878 | 0.9276 | 0.240 |
| `ckpt_hindi_v4` | v4, **v4 recipe** | 0.6655 | 0.9032 | 0.238 |
| **`ckpt_hindi_full`** | full, v4 recipe | **0.6586** | **0.8947** | 0.236 |
| `ckpt_hindi_prose` | prose, v4 recipe | 0.6818 | 0.9172 | 0.235 |
| `ckpt_hindi_combo` | full, v4 + §12 preset | 0.6595 | 0.8970 | 0.238 |

Two things. **The ranking transfers**: every gain measured on Wikipedia —
recipe, data, the combined preset's parity — shows up at nearly the same size
on a register none of the models saw, which is the evidence that the numbers
in §9–12 are not benchmark-fitting. And **the register gap is flat at ~0.24
bits/byte** for every model regardless of corpus or recipe, i.e. it is a
property of training on Wikipedia at all, not of how. Closing it means a
different corpus mix, not a better recipe — which is the honest ceiling on
what this log can reach with a single-source dataset.

## 15. What the sliding window costs past the training length

`eval_context.py --device cuda` on the two 2000-step ablations — the baseline
and the window-256-on-layers-0–9 model — at 1×, 2× and 4× the 512-token
training length, naive and with YaRN (`factor = length/512`):

| context | baseline naive | baseline YaRN | window naive | window YaRN |
| --- | --- | --- | --- | --- |
| 512 (trained) | 5.2782 | — | 5.2656 | — |
| 1024 | 5.3835 | 5.3693 | **5.3596** | **5.3554** |
| 2048 | 5.4428 | 5.3593 | **5.3746** | **5.3466** |

| positions in a 2048 window | baseline naive | window naive | baseline YaRN | window YaRN |
| --- | --- | --- | --- | --- |
| 0–512 | 5.3211 | 5.3146 | 5.3433 | 5.3332 |
| 512–1024 | 5.2997 | 5.2646 | 5.2597 | 5.2459 |
| 1024–1536 | 5.5047 | 5.4187 | 5.3917 | 5.3824 |
| 1536–2048 | 5.6454 | **5.5007** | 5.4424 | **5.4247** |

**The window costs nothing and extrapolates better.** Half the layers never
see a position beyond 256, so only the other half meet unseen phases at 2048;
the windowed model degrades 5.27 → 5.37 naive where the baseline goes
5.28 → 5.44, and it still wins with YaRN on. The far-quarter gap is 0.145
nats. At 386M with `rope_theta=1e6` YaRN now *helps* (−0.08 at 4× for the
baseline), unlike the 17M `tiny_gqa` in §3 where it was a net loss — the
larger model's slow-frequency heads are doing more, so there is more to
protect. This is the cheapest KV cache reduction available and it is free on
quality; the §12 preset was right to keep it.

### The ledger, closed

| lever | bits/byte | |
| --- | --- | --- |
| 16k BPE instead of bytes | 0.162 | §7 |
| 20× parameters + 8.6× data | 0.110 | §6 |
| corpus cleaning | 0.054 | §8 |
| v4 recipe (documents, no-replacement sampling, regularisers) | 0.022 | §9 |
| fine-grained experts (2000-step ablation) | 0.008 | §10 |
| 3.3× unique data at fixed compute | 0.007 | §11 |
| §12 preset: same loss at 76% of active compute | 0.000 (−24% FLOPs) | §12 |
| prose filtering | **−0.023** | §13 |
| sliding window on the lower half | 0 at 512, −0.07 at 2048 | §15 |

Best on both benchmarks: **`ckpt_hindi_full`** (0.6586 Wikipedia, 0.8947
Wikisource); **`ckpt_hindi_combo`** matches it at three-quarters of the active
compute and is the model to build on.

## 16. `bias_update_rate` for fine-grained experts

§12 flagged that 24 experts finish at 1.76× imbalance against 12 experts'
1.42×. Three rates on the combo preset, full corpus, 2000 steps each:

| rate | own val | bench bits/byte | imbalance, mean of last 10 logs | range |
| --- | --- | --- | --- | --- |
| 1e-3 (default) | 5.2348 | 0.7885 | 1.90× | 1.58–4.88× |
| **3e-3** | 5.2282 | **0.7870** | 1.88× | 1.58–4.64× |
| 1e-2 | 5.2279 | 0.7870 | 2.59× | 2.02–4.47× |

**The imbalance is not costing loss.** Tripling the rate buys 0.0015
bits/byte and moves the balance by nothing measurable; ten× buys the same
0.0015 and makes the balance *worse* on average (2.59×), because a `sign()`
step of 0.01 against sigmoid scores in (0, 1) overshoots and the rule
ping-pongs — §5's oscillation, now visible at training scale. The 1.7–1.9×
floor at 24 experts is what a fixed-step balancer settles to with twice the
slots per token; a smaller model on more data has enough spare capacity that
the imbalance is paid for in routing, not in perplexity. 3e-3 is marginally
the right default for the fine-grained preset; the difference is inside the
run-to-run noise of §10.

## 17. Closing the register gap: Wikisource as training data

§14 found a flat 0.24 bits/byte gap between Wikipedia and literature for every
model, and said it was a corpus problem. Test: the whole Hindi Wikisource dump
(154,843 scanned book pages, **689 MB — larger than Hindi Wikipedia**), the
1,426 benchmark pages removed by exact title, interleaved document-by-document
with the full Wikipedia corpus so the val split is mixed too. New tokenizer
(`hi16k_mixed`, 9.41 bytes/token — the older orthography costs a little
fertility). Combo preset, same 6000-step budget: **140.6M tokens, 0.17
epochs**, half of them Wikipedia.

| | `ckpt_hindi_combo` (Wikipedia only) | **`ckpt_hindi_mixed`** |
| --- | --- | --- |
| Wikipedia bench | **0.6595** | 0.7068 (+0.047) |
| Wikisource bench | 0.8970 | **0.7660 (−0.131)** |
| register gap | 0.238 | **0.059** |
| mean of the two | 0.778 | **0.736** |
| final imbalance | 1.76× | 1.56× |

**The gap is three-quarters closed, for a fifth of it back on Wikipedia.**
Half the Wikipedia tokens cost 0.047 there; the literature the model had never
seen is worth 0.131 where it matters. Averaged over both registers it is the
best model in the log by 0.042 — more than the recipe change and the data
lever together — and it is the first result here that is not a refinement of
"train on Wikipedia better".

The samples switch register by prompt. `मुंबई\n\n` becomes a political
biography (born 15 May 1927, Congress, chief minister of Delhi, then of Uttar
Pradesh — all invented, all in the encyclopaedic voice). `उसने कहा\n\n` — "he
said" — becomes first-person narrative and *stops at EOS*: "मैं ऐसा ही करना
चाहता हूँ कि मैं भी इस विश्वासके कारण …", with Wikisource's pre-1950s
orthography intact (विश्वासके, बारेमें, उद्देश्यको — postpositions joined to
the noun). It learned the register and its spelling conventions from 0.17
epochs, which says how little of the Wikisource text it needed.

The cost side is real and should not be waved away: a Wikipedia-only
deployment would take the 0.047. But nothing a user asks a Hindi model is
Wikipedia-shaped, and the 0.24 gap was the number that said so.

### The ledger, reopened and closed again

| lever | bits/byte | |
| --- | --- | --- |
| 16k BPE instead of bytes | 0.162 | §7 |
| **mixing in a second register (mean of both benchmarks)** | **0.042** | §17 |
| 20× parameters + 8.6× data | 0.110 (Wikipedia) | §6 |
| corpus cleaning | 0.054 | §8 |
| v4 recipe | 0.022 | §9 |
| fine-grained experts | 0.008 | §10 |
| 3.3× unique data at fixed compute | 0.007 | §11 |
| §12 preset | 0 at −24% active FLOPs | §12 |
| `bias_update_rate` 1e-3 → 3e-3 | 0.0015 | §16 |
| prose filtering | −0.023 | §13 |
| sliding window on the lower half | 0 at 512, −0.07 at 2048 | §15 |

Best on Wikipedia: `ckpt_hindi_full` (0.6586). Best across registers, and
the one to build on: **`ckpt_hindi_mixed`** — combo preset, 364M / 140M
active, 0.7068 / 0.7660.

## 18. More steps on more data: the mixed corpus at 3× the budget

Same configuration as §17 — combo preset, Wikipedia + Wikisource, plus
§16's `bias_update_rate=3e-3` — at **18,000 steps** (73.7M tokens, 0.52
epochs of the 140.6M) with a fresh cosine schedule, so it is a clean 3×
compute comparison. 1 h 56 min.

| | `ckpt_hindi_full` (Wikipedia, 6k) | `ckpt_hindi_mixed` (6k) | **`ckpt_hindi_mixed18k`** |
| --- | --- | --- | --- |
| own val (mixed split) | — | 4.9030 | **4.3017** |
| Wikipedia bench | 0.6586 | 0.7068 | **0.6150** |
| Wikisource bench | 0.8947 | 0.7660 | **0.6794** |
| register gap | 0.236 | 0.059 | 0.064 |
| mean of both | 0.777 | 0.736 | **0.647** |

The curve on the mixed val split: 6.14 (1k) → 5.41 (3k) → 4.95 (6k) → 4.70
(9k) → 4.50 (12k) → 4.36 (15k) → 4.30 (18k), still bending down at the end.

**Best on both benchmarks, by the widest margins in the log.** On
Wikipedia it beats the Wikipedia-only best by 0.044 while seeing half as
much Wikipedia; on literature it is 0.215 under every Wikipedia-only model.
The mean over registers drops 0.09 from §17's best — more than any single
lever since the tokenizer. Which is the point: the model was compute-starved
on this corpus at 6k steps (0.17 epochs of data it had never seen), so 3× the
steps bought nearly 3× the gain that §11 measured when the extra steps were
spent re-reading a small corpus. **Compute pays in proportion to how much of
the data is new**, and the ledger's "3.3× data at fixed compute: 0.007" was
the fixed-compute half of that sentence.

Samples (`--seed 7`, 200 tokens): `मुंबई\n\n` is an invented but internally
consistent renaming story ("मेडल", "रेड") that drifts into a tourism
paragraph; `उसने कहा\n\n` is 200 tokens of sustained dialogue in the
Premchand register — first and second person, rhetorical questions, a
बादशाह entering mid-paragraph — with modern orthography this time; the
cricket prompt gives a five-sentence career paragraph with fabricated
statistics and a clean EOS at 121 tokens. Still not factual; consistently
document-shaped and register-appropriate.

Balancing: imbalance ended at 2.17× — §16's floor for 24 experts, now at 3e-3
for 18k steps, unchanged by the longer schedule.

### The ledger, once more

| lever | bits/byte (mean of both registers unless noted) | |
| --- | --- | --- |
| 16k BPE instead of bytes | 0.162 (Wikipedia) | §7 |
| **3× steps on a mostly-unseen mixed corpus** | **0.089** | §18 |
| 20× parameters + 8.6× data | 0.110 (Wikipedia) | §6 |
| corpus cleaning | 0.054 (Wikipedia) | §8 |
| second register in training | 0.042 | §17 |
| v4 recipe | 0.022 (Wikipedia) | §9 |
| fine-grained experts | 0.008 | §10 |
| 3.3× unique data at fixed compute | 0.007 | §11 |
| §12 preset | 0 at −24% active FLOPs | §12 |
| `bias_update_rate` 1e-3 → 3e-3 | 0.0015 | §16 |
| prose filtering | −0.023 | §13 |
| sliding window | 0 at 512, −0.07 at 2048 | §15 |

**`ckpt_hindi_mixed18k`** — 364M total / 140M active, 0.6150 Wikipedia /
0.6794 Wikisource (1.55 / 1.72 bits/char) — is the model to build on, and
its curve had not flattened. The next order of magnitude is the same run
with more steps and a third register; both are GPU-hours, not code.

## 19. Accuracy: a golden set

Everything above is compression. bits/byte says how well a model predicts
held-out text; it never says whether the model gets anything *right*, and
the samples make clear that fluency and correctness have come apart — every
date, population and captaincy in §9–18's samples is invented. So, the first
accuracy axis: `make_golden.py` builds **600 Hindi cloze items** from the two
benchmark files (no checkpoint trained on either), one per document, and
`eval_golden.py` scores them. An item is a prose prefix of up to 120 words,
ending on the word before a blank, and the gold answer is the content word
that actually follows. Items are filtered to real sentences — the line must
have ten or more words, end on a sentence mark, and carry under 10% digits;
documents must be at least half sentence-ended lines and not Marathi, which
shares the script and turned up in the first draft as a list of plays. Four
cells of 150: Wikipedia and Wikisource, each split into

- **in_context** — the gold word already occurred earlier in the prefix, so
  the passage alone answers it (LAMBADA's construction), and
- **novel** — it did not, so only language knowledge can.

Two scores per checkpoint. **EM**: greedy-decode from the prefix, take the
first word, strip punctuation, exact match against the gold word — a synonym
or an inflection scores zero. **MC**: four-way multiple choice against three
distractors drawn from the same file with similar frequency and length and
absent from the prefix, ranked by total log-probability of each choice's
tokens (the LAMBADA / HellaSwag protocol); chance is 25%. The whole file is
1.07 MB, committed under `golden/`, deterministic from `--seed 7`.

| | `ckpt_hindi_mixed18k` | `ckpt_hindi_full` | `ckpt_hindi_v4` | `ckpt_hindi_350m` (bytes) |
| --- | --- | --- | --- | --- |
| corpus / steps | Wikipedia + Wikisource, 18k | Wikipedia (full), 6k | Wikipedia (30%), 6k | Wikipedia 107 MB, 6k |
| **all 600, EM / MC** | **11.2% / 85.8%** | 6.3% / 76.7% | 6.7% / 76.5% | 1.5% / 51.8% |
| Wikipedia | 12.3 / 87.0 | 9.7 / 84.0 | 9.7 / 85.3 | 2.7 / 60.7 |
| Wikisource | 10.0 / 84.7 | 3.0 / 69.3 | 3.7 / 67.7 | 0.3 / 43.0 |
| in_context | 15.7 / 88.3 | 8.0 / 78.3 | 8.3 / 77.7 | 1.7 / 52.3 |
| novel | 6.7 / 83.3 | 4.7 / 75.0 | 5.0 / 75.3 | 1.3 / 51.3 |
| Wikipedia / in_context | 17.3 / 90.7 | 12.7 / 86.0 | 12.0 / 86.0 | 3.3 / 60.0 |
| Wikipedia / novel | 7.3 / 83.3 | 6.7 / 82.0 | 7.3 / 84.7 | 2.0 / 61.3 |
| Wikisource / in_context | 14.0 / 86.0 | 3.3 / 70.7 | 4.7 / 69.3 | 0.0 / 44.7 |
| Wikisource / novel | 6.0 / 83.3 | 2.7 / 68.0 | 2.7 / 66.0 | 0.7 / 41.3 |

The byte model sees a quarter of the context (512 bytes ≈ 200 characters
against 512 tokens ≈ 2,000), and its generation budget is 48 bytes so a
whole word fits; its first pass at 12 bytes scored 0.0 EM everywhere, a
truncation artefact rather than a result, which is why the scorer scales
the budget for byte checkpoints.

Six readings.

- **MC is the number to quote.** 86% against a 25% floor: the best model
  reliably knows which of four plausible Hindi words fits a sentence. EM is
  low by construction — reproducing the one word the author wrote, with no
  credit for synonyms, is hard for a fluent human on the novel items — and is
  useful for ranking models, not as an absolute.
- **The register result transfers to accuracy.** On literature the mixed
  model is 15 MC points ahead of the Wikipedia-only model and 3× its EM;
  on Wikipedia the two are 3 points apart. Same shape as §17's bits/byte.
- **More Wikipedia did not help accuracy.** The 30%-dump and full-dump
  models are indistinguishable (76.5 vs 76.7 MC, 6.7 vs 6.3 EM) — §11's
  0.007 bits/byte at fixed compute, seen from the other side. The whole
  accuracy gain in the table is the second register and the longer schedule.
- **The tokenizer is worth 34 MC points.** The byte model at the same trunk
  and budget scores 51.8% — above chance, so it knows some Hindi, but
  §7's 0.162 bits/byte is here the difference between a coin-flip-and-a-half
  and reliable: less context per window, and a word is a 15-byte sequence it
  has to get right byte by byte.
- **Copying is worth less than knowing.** in_context items are easier for
  both models, but the MC gap between the two types is 5–8 points; most of
  the 86% is language knowledge, not induction-head copying. On EM the gap
  is 2× — when the exact word is on the page the model can fetch it.
- **This is still not factual accuracy.** A cloze on held-out text scores
  whether the model knows Hindi, not whether it knows the world. Question
  answering with verified answers is the next set to build, and it is a
  data-writing job; the scorer already takes any JSONL with `prefix`,
  `answer`, `choices` and `answer_idx`.

Chance for MC was checked the honest way: an untrained tiny model scores it
in the test suite (`golden_items_are_well_formed_and_the_scorer_runs`),
which also pins the set's contract — the gold word is in the prefix exactly
when the item says so, no distractor is, and the blank is the very next word.

## 20. Fine-tuning to answer questions

The base model continues text; asked a question it produces the article or
story that would follow those words. This section teaches it the other
thing, with the only instruction data a stdlib-only project can make for
itself: **the corpus's own subjects and lead sentences.** `make_qa.py`
turns every Wikipedia article into one pair — a question about its title in
one of six phrasings, and the article's first one or two sentences as the
answer —

    प्रश्न: काशी क्या है?
    उत्तर: काशी नगरी वर्तमान वाराणसी शहर में स्थित पौराणिक नगरी है।

56,478 pairs from 71,073 articles (the rest have no lead that reads as a
definition), mean answer 173 characters, split **by article** 98 / 2 so the
1,129 held-out questions are about subjects whose article the model saw in
pretraining but whose question it never did. That is what "answering" can
mean at 364M: recall of what it read, in a format it was shown.

`finetune.py` packs the pairs into 6,806 rows of 512 tokens (an example
never straddles two rows), masks the prompt to `-1` so the **loss lands on
answer tokens only** (73% of positions), and otherwise runs `train.py`'s
machinery from `ckpt_hindi_mixed18k`: AdamW at lr 5e-5, cosine to 5e-6,
2 epochs = 1,702 steps at batch 8, bf16, grouped dispatch, gradient
checkpointing, bias updates after every step. 15 minutes.

| held-out answer loss | |
| --- | --- |
| before | 3.719 |
| step 249 | 3.325 |
| step 999 | 3.222 |
| step 1701 (end) | **3.202** |

Most of the drop is in the first 250 steps — the format — and the curve
flattens toward the model's ordinary loss on Wikipedia lead sentences.

`eval_qa.py` scores the same held-out questions three ways, with the base
model prompted through the same template so the comparison is on one axis.
**MC**: the gold answer against three other held-out answers, ranked by
mean log-probability per token (chance 25%) — does it know *which* answer
belongs to the question. **F1**: SQuAD's token F1 between the greedy answer
and the gold one. **subj**: does the decoded answer even name the subject
asked about.

| | `ckpt_hindi_mixed18k` (base) | **`ckpt_hindi_qa`** |
| --- | --- | --- |
| MC (400 questions) | 43.0% | **50.2%** |
| token F1 (100 decoded) | 6.3 | **21.8** |
| names the subject | 12% | **81%** |
| answer shape | runs on for 96 tokens, loops, or answers a different question | one to two sentences, encyclopaedic, stops at EOS |

Three readings.

- **It learned to answer.** Subject-mention went from 12% to 81% and F1
  tripled: the model now produces a definition of the thing asked about, in
  the register of a lead sentence, and stops. The base model, given the
  same prompt, mostly wandered into narrative or repeated a phrase 96 tokens
  long.
- **It did not learn much more than it already knew.** MC moved 43 → 50
  against a 25% floor. The base model could already half-recognise which
  answer belonged to which subject; the fine-tune added seven points,
  which is format (it now expects an answer to follow) more than recall.
  Decoded answers name the subject and then attach it to a *plausible
  category* — an obscure cricketer becomes a television serial, a saint a
  BJP politician, a state song a Sony show — because at 0.5 epochs a 364M
  model has the shape of Wikipedia but few of its facts. Every date and
  place in the answers should be read as fiction.
- **Greedy decoding loops.** Two of six printed samples degenerate into a
  repeated phrase. `generate()` now takes `repetition_penalty` (CTRL's
  rule, off by default; the tests confirm 1.0 is bit-identical to before),
  and `serve.py`'s question mode uses 1.3, which breaks the loops without
  changing the answers that were already fine.

What would move MC: more pretraining (the corpus was seen half a time), and
question types that are not definitions. The pipeline is in place for both —
`make_qa.py` is one template away from "where is X" or "when was X born",
and `eval_qa.py` scores any file with `question` / `answer` / `title`.

`serve.py --ckpt ckpt_hindi_qa.pt` serves the result: the page detects the
checkpoint's `qa_template` and offers *answer a question* beside *continue
the text*, the base behaviour, on the same weights.

## 21. Twice the steps: 18k → 36k, and what reaches the answers

§18 ended with "the curve had not flattened" and §20 with "what would move
MC is more pretraining". So: the same run, continued. `ckpt_hindi_mixed18k`
was copied to a new name and `train.py --resume --steps 36000` picked it up
at step 18,000 — weights, AdamW moments and sampler position — with the
cosine now spanning 36k steps. Extending a *finished* run lands mid-cosine,
at 3e-4 against the 3e-5 the weights had annealed to, so `--rewarmup 500`
(new) ramps the lr from zero back to the schedule over 500 steps instead of
jumping. 18,000 more steps, 73.7M tokens, 1 h 58 min; the model ends at
epoch 1.17, so its second half was still 80% first-pass text.

**The restart costs a bump and pays it back.** Held-out loss on the mixed
split, same windows as every earlier eval:

| step | 18k (start) | 19k | 21k | 23k | 25k | 26k | 29k | 32k | **36k** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | 4.302 | 4.507 | 4.456 | 4.385 | 4.316 | 4.287 | 4.197 | 4.141 | **4.099** |

The first eval is 0.2 *worse* than the checkpoint it resumed from: the lr
ramp undid some of the anneal, as a warm restart does. The right comparison
is against the original run at matched lr — 4.70 at step 9k, lr 2.5e-4 —
and by that measure the resumed run was ahead throughout. It crossed below
the old best at step 26k and set a new one at every eval after.

### Benchmarks

| | `ckpt_hindi_mixed18k` | **`ckpt_hindi_mixed36k`** | Δ |
| --- | --- | --- | --- |
| Wikipedia bits/byte | 0.6150 | **0.5876** | −0.027 |
| Wikisource bits/byte | 0.6794 | **0.6479** | −0.032 |
| bits/char | 1.548 / 1.718 | **1.479 / 1.639** | |
| golden set EM / MC (§19) | 11.2 / 85.8 | **12.7 / 86.3** | +1.5 / +0.5 |
| golden, Wikipedia items | 12.3 / 87.0 | **15.3 / 88.7** | |
| golden, Wikisource items | 10.0 / 84.7 | 10.0 / 84.0 | |

**−0.03 bits/byte on both registers** — more than the recipe change (§9),
fine-grained experts (§10) and the data lever (§11) together, and the
second-largest single move in the log after the tokenizer. The golden set
moved a point: its MC column is near saturation at 86%, where the items
left are ones with several genuinely plausible choices, and its stricter
EM column moved 3 points on Wikipedia and none on literature. Compression
keeps improving after the cloze test stops being able to see it.

### The same fine-tune, from the better base

§20's recipe unchanged — the same 55,349 pairs, 2 epochs, lr 5e-5 — from
`ckpt_hindi_mixed36k`, giving `ckpt_hindi_qa36k`. 21 minutes.

| | base 18k | tuned 18k | base 36k | **tuned 36k** |
| --- | --- | --- | --- | --- |
| held-out answer loss | 3.719 | 3.202 | 3.488 | **2.984** |
| MC, answer recognition (chance 25%) | 43.0 | 50.2 | 43.5 | **51.2** |
| token F1 | 6.3 | 21.8 | 8.4 | **23.0** |
| names the subject | 12 | 81 | 36 | **86** |

Three readings.

- **Pretraining carries straight through.** The tuned 36k model's answer
  loss is 0.22 below the tuned 18k model's — the entire gap between the two
  bases, preserved by the fine-tune. And the untuned 36k base already names
  the subject three times as often as the 18k base did (36% vs 12%) when
  handed the question template: the extra pretraining alone made it more
  willing to talk about the thing it was asked about.
- **Recognition barely moves.** MC went 50.2 → 51.2. Twice the pretraining
  compute, −0.03 bits/byte, and the model is one point better at telling
  which of four lead sentences belongs to a subject. F1 +1.2, subject
  mention +5. What improves with compute is *how* it answers; *what* it
  knows about any particular subject is set by how many times that subject
  appeared in 140M tokens, which is usually once. The decoded answers are
  the same kind of wrong as §20's: fluent, the right shape, a plausible
  category, invented dates — and one repeated-name loop in six samples even
  now.
- **This is the ceiling of the corpus, not the model.** A subject that
  appears in one article, read 1.2 times, is not a memory; it is a
  perplexity. Moving MC materially means more mentions per fact — a larger
  corpus with redundancy, or many epochs — or retrieval, where the lead
  sentence is looked up rather than recalled. Both are further than this log
  goes.

### The ledger, closed once more

| lever | bits/byte (mean of both registers unless noted) | |
| --- | --- | --- |
| 16k BPE instead of bytes | 0.162 (Wikipedia) | §7 |
| 3× steps on a mostly-unseen mixed corpus | 0.089 | §18 |
| 20× parameters + 8.6× data | 0.110 (Wikipedia) | §6 |
| corpus cleaning | 0.054 (Wikipedia) | §8 |
| second register in training | 0.042 | §17 |
| **2× steps again, 18k → 36k, warm-restarted** | **0.030** | §21 |
| v4 recipe | 0.022 (Wikipedia) | §9 |
| fine-grained experts | 0.008 | §10 |
| 3.3× unique data at fixed compute | 0.007 | §11 |
| §12 preset | 0 at −24% active FLOPs | §12 |
| `bias_update_rate` 1e-3 → 3e-3 | 0.0015 | §16 |
| prose filtering | −0.023 | §13 |
| sliding window | 0 at 512, −0.07 at 2048 | §15 |

**`ckpt_hindi_mixed36k`** — 364M / 140M active, 0.5876 / 0.6479 bits/byte,
golden 12.7 / 86.3 — is the model to build on, and **`ckpt_hindi_qa36k`**
the one to ask questions of; `serve.py` runs it. Its curve was still
bending down at 36k (4.114 → 4.106 → 4.099 over the last three evals), more
gently than at 18k. The step after this one is a bigger corpus, not a
longer schedule.

---

## 22. Three scripts, one budget: Hindi + English + Python with a 32k tokenizer

Everything to §21 is Hindi. The question here is whether Hindi can share a
vocabulary and a budget with English and code without paying too much for it. So: the same
preset, recipe and budget as `ckpt_hindi_mixed36k` — combo configuration,
36k steps at 8 × 512, lr 6e-4, seq-balance and z-loss on — on a corpus that
adds English and Python to the §17 Hindi, read through a 32k tokenizer
trained on all three. `experiments/build_multi.sh`, `experiments/run_multi.sh`.

### The corpus and the tokenizer

| part | source | text | documents |
| --- | --- | --- | --- |
| Hindi | `data/mixed.txt` (§17: Wikipedia + Wikisource) | 1,323 MB | 224k |
| English | English Wikipedia through `fetch_hindi.py` with the Devanagari filter off (167 MB, the dump server dropped the connection) + C4 through `fetch_web.py` (367 MB) | 523 MB | 114k |
| Python | codeparrot-clean through `fetch_code.py`, hand-written-looking files only | 257 MB | 33k |
| | interleaved, shuffled | **2,104 MB** | 372k |

The last 2% of the English and Python documents are held out as
`bench_english.txt` and `bench_python.txt` before anything is trained,
the same way `make_bench.py` holds out Hindi. `multi32k` was trained on a
550 MB sample (300 Hindi / 150 English / 100 Python) in 588 s. Fertility
on the four benchmarks, bytes per token — higher is cheaper:

| tokenizer | `bench_hindi` | `bench_wikisource` | `bench_english` | `bench_python` |
| --- | --- | --- | --- | --- |
| `hi16k_mixed` (16k, Hindi only) | **9.67** | **9.41** | 2.11 | 1.51 |
| `multi32k` (32k, three scripts) | 9.55 | 9.05 | **4.33** | **4.42** |

Doubling the vocabulary and spending the new half on Latin script costs
Hindi 1–4% of its compression and doubles or triples English and Python's:
the 16k Hindi tokenizer was splitting English into 2.9 tokens a word and
Python into 7.2, near byte level. The encoded corpus is 322.1M tokens at
6.53 bytes/token — roughly 140M Hindi, 120M English, 60M Python — of
which the 36k-step budget (147.5M tokens) reads 0.51 epochs.

### The run

The 32k head adds 33.5M parameters of embedding and unembedding: 397.7M
total, 173.5M active (43.6%). 36k steps took 4 h 2 min at ~10.2k tok/s,
imbalance settling at 1.5–1.7×, own-val loss 6.88 at step 1k → 4.441 at
36k (0.981 bits/byte on the mixed val split, a number comparable to nothing
else in this log because the split is three languages). What is comparable
is the four benchmarks, each model through its own tokenizer:

| bits/byte | `ckpt_hindi_mixed36k` (364M, 16k) | **`ckpt_multi36k`** (398M, 32k) | Δ |
| --- | --- | --- | --- |
| Hindi Wikipedia | **0.5876** | 0.6455 | +0.058 |
| Hindi Wikisource | **0.6479** | 0.7165 | +0.069 |
| English | 2.3010 | **1.5360** | −0.765 |
| Python | 3.7700 | **1.0774** | −2.693 |

Three readings.

- **The Hindi cost is the token budget, not the vocabulary.** The
  tokenizer's 1–4% is a small part of +0.06; the rest is that the same
  147.5M training tokens now hold ~64M Hindi tokens instead of 147.5M. The
  §18 → §21 step measured what halving the Hindi budget is worth at this
  point on the curve: 18k steps cost 0.03 against 36k. Twice that, for a
  model that also reads two other scripts, is the trade.
- **English and Python are learned, not merely tokenized.** The Hindi-only
  model's 2.30 / 3.77 is what a Devanagari model does with Latin text it
  has seen only as loanwords — worse than a byte model would. 1.54 bits/byte
  on held-out English at 120M tokens of English is a real, small language
  model; 1.08 on Python reflects how repetitive code is. The samples say
  the same: `def fibonacci(n):` completes as a syntactically valid
  two-line function with an invented call, then a second `def` whose
  argument list repeats one name to the end of the budget; `Mumbai`
  continues as boilerplate business prose, `मुंबई` as a Wikipedia biography.
- **The model is the same model.** Same 140M active parameters in the
  experts and attention; only the head grew. What changed is what the
  budget bought. The log's answer to "what would a bigger corpus do" (§21)
  has a second half now: a *broader* corpus at the same budget spreads the
  same competence thinner, and only more steps get it back.

### Samples (`--tokens 150 --seed 7`)

> **मुंबई** → मुंबई के नाम से भी जाने जाते हैं। ग्रेवॉन के जन्मस्थान: रीडर के पुत्र: एक भारतीय राजनीतिज्ञ, एक भारतीय विद्वान और राजनेता हैं। …

> **The history of India** → The history of India is also in the process
> of the construction of the Natasha Tongan to the north of India. The land
> has been in use since the early inquiring and is at its peak in the early
> years of the civilization of India's political and cultural expansion,
> the Bajamas and Tongan. The area is further divided into seven regions:
> the Bajamas and Tongan and … — encyclopaedia register, invented proper
> nouns, and a phrase that recurs every sentence.

> **def fibonacci(n):** → `    base = nx.vca(n.uint8)` / `    return base`,
> then `def find_memory(rawmargin, rawmargin, rawmargin, …` to the end of
> the budget — valid syntax, a made-up API, and the repeated-token loop
> every base model in this log shows, now in a new script.

---

## 23. Questions in three languages

§20's recipe, extended to the languages the model now has. Two new pair
builders: `make_qa_en.py` does for English Wikipedia what `make_qa.py`
does for Hindi (`Question: What is Digimon?` / the lead sentence), and
`make_qa_py.py` turns every documented top-level function in the Python
corpus into two kinds of pair — *write* (`Write a Python function
\`add\`: return the sum of two numbers.` → the source, docstring included)
and *explain* (the source with its docstring removed → the docstring's
first sentence) — parsed with `ast`, held out by file. `experiments/run_qa_multi.sh`.

| pairs | train | held out |
| --- | --- | --- |
| Hindi (`make_qa.py`, capped from 55k so it does not drown the rest) | 20,000 | 1,129 |
| English | 6,744 | 137 |
| Python (write + explain, `--max 20000` before the length filter) | 10,763 | 269 |
| | **37,507** | 1,535 |

Packed: 5,642 rows of 512, 1.75M answer tokens (61% of positions). Two
epochs, 1,410 steps, lr 5e-5, 9½ minutes; held-out answer loss 3.893 →
3.315. `ckpt_multi_qa.pt` carries three templates (`hi`, `en`, `py`) and
`serve.py` picks by script. Scored per language on 300 held-out questions
for MC (all 137 for English) and 60 decoded:

| | MC % (chance 25) | token F1 | names the subject % |
| --- | --- | --- | --- |
| Hindi, base `ckpt_multi36k` | 40.0 | 5.1 | 15.0 |
| Hindi, tuned | **48.3** | **18.7** | **65.0** |
| English, base | 34.3 | 8.7 | 38.3 |
| English, tuned | **37.2** | **20.6** | **70.0** |
| Python, base | 45.0 | 4.8 | 18.3 |
| Python, tuned | **72.1** | **14.6** | **51.7** |
| *(§21, Hindi-only: base 36k → `ckpt_hindi_qa36k`)* | *43.5 → 51.2* | *8.4 → 23.0* | *36 → 86* |

- **The format transfers; the facts are where the tokens were.** The
  tuned model learns to answer in all three languages from one fine-tune,
  and the Hindi columns land 3 MC points and 20 subject-mention points
  under the Hindi-only model's — the same gap §22 measured in bits/byte,
  now in answers: half the Hindi tokens is half the Hindi facts.
- **Python is the easy language.** MC 72% is the highest recognition
  number in the log, and it is the least surprising: telling which of four
  function bodies matches a description is mostly matching identifiers,
  and a function's docstring is right there in the *write* pairs. The
  decoded answers are the interesting failure — the base model already
  writes the function's docstring and first comment correctly and then
  invents the body; the tuned one writes a shorter, more plausible body
  that is usually still wrong. What separates this from a coder is
  the coder plan's 2.8B tokens (`docs/history/CODER_PLAN.md`), not the recipe.
### What it answers, decoded (`ask.py`, temperature 0.3, repetition penalty 1.3)

```
Q: काशी क्या है?
A: काशी भारत के उत्तर प्रदेश राज्य का एक प्रमुख नगर है। यह इसी नाम की तहसील का
   मुख्यालय भी है।                                                    <- correct

Q: गंगा नदी के बारे में बताइए।
A: गंगा नदी भारत के उत्तर प्रदेश राज्य का एक प्रमुख शहर है।
   ("The Ganges river is a major city in Uttar Pradesh")               <- a river, called a city

Q: What is a volcano?
A: The island of the Sea of the Republic of the United Kingdom, also known as
   the Sea.

Q: Write a Python function `is_prime`: return True if n is prime.
A: def is_prime(n):
       \"\"\"Return True if n is prime.\"\"\"
       if not is_prime(_ns):
           return False
       return True
```

Every one stops cleanly at EOS, in the right language, in the right shape.
That is the whole of what the fine-tune taught, and the failure is uniform
across all three: **the template is learned and the slot is filled from the
prior, not from knowledge.** "X is a major city in Uttar Pradesh" is the
most probable Hindi Wikipedia lead sentence, so the Ganges gets it. The
`is_prime` body has a correct signature and docstring and then calls
itself on an undefined name. This is §20's finding — "it learns the format
completely and few new facts" — reproduced in three languages at once, and
it is why MC (recognition) moves much further than F1 (production).

- **English is the hard one**, at 37% MC and 6.7k pairs. The English
  Wikipedia slice is 167 MB against Hindi's 1.3 GB, and the pairs are
  1/3 as many; the model's English is mostly C4, which has no subjects
  to ask about.

---

## 24. English ↔ Hindi translation

The demo the three-language model exists for, decided in
`docs/history/TRANSLATE_PLAN.md` to run before the coder because it is a day of
GPU rather than a week. The base already writes both languages; what it
lacks is the alignment between them, which is what parallel text teaches.

**Data.** Samanantar (the AI4Bharat en-hi corpus, 8 parquet shards) and
the IIT Bombay English-Hindi corpus, through `convert_translate.py`:
3–200 words a side, length ratio under 3:1, the Hindi side mostly
Devanagari, de-duplicated on the English side, capped at 2M pairs. Every
pair becomes two items, `English: …\nHindi: …<EOS>` and `Hindi: …\nEnglish:
…<EOS>` (`lang` `en-hi` / `hi-en`), so the one checkpoint translates both
ways and the web page picks the direction from the script. 4M items pack
into 493,370 rows of 512 (105.7M answer tokens, 42% of positions) in 127 s
across 16 encoder processes; 2,000 pairs are held out for the loss curve,
and FLORES-200 devtest — 1,012 sentences, both directions — is the test
set, touched by no training data.

**Run.** `finetune.py` from `ckpt_multi36k`, one epoch = 61,672 steps at
batch 8, lr 1e-4 → 1e-5, warmup 500, eval every 2,000. This is the first
run long enough to need `--stop-at`, and it took three calls: the first
ran to 25,000 (2 h 44 min), the second was left to run to the end and
died after its step-48,000 save (the checkpoint said 47,999; the log
showed nothing past the phase header, because a `grep` in the pipe
buffers 4 KB at a time and the process took the buffer with it), and the
third resumed from `.last` and ran the remaining 13,672 steps in 1 h 28
min. 6 h 1 min of GPU in all, 2.55 steps/s throughout.

| step | 0 | 2k | 4k | 8k | 12k | 16k | 20k | 24k | 25k | 48k | 50k | 54k | 58k | 60k | **61,672** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| held-out answer loss | 4.051 | 3.352 | 3.153 | 2.974 | 2.861 | 2.760 | 2.678 | 2.610 | 2.606 | 2.348 | 2.341 | 2.321 | 2.307 | 2.301 | **2.297** |

Steady and never flat: −0.26 between 25k and 48k, −0.05 over the last
13.7k as the lr annealed to 1e-5, every eval a new best, on data the model
sees exactly once. A second pass, or the 8M Samanantar pairs left unused,
would keep paying.

**The number.** chrF on FLORES-200 devtest, greedy, `eval_translate.py`:

| chrF, FLORES-200 devtest | sentences/direction | en → hi | hi → en |
| --- | --- | --- | --- |
| `ckpt_multi36k` (base, asked with the same template) | 50 | 0.1 | 3.1 |
| `ckpt_translate` @ 48k | 50 | 44.5 | 43.0 |
| **`ckpt_translate` final, 61,672 steps** | **1,012** | **41.5** | **43.4** |
| *reference: NLLB-600M / IndicTrans2, Google* | 1,012 | *~55 / ~60* | *higher for every system* |

The full-devtest number (55 min at 1.6 s/sentence) is the one to quote:
**41.5 / 43.4**. The 50-sentence preview overstated en → hi by three
points — FLORES's first fifty are short news sentences, and the set gets
harder — and hi → en held. Against the plan's "in the 40s after one
pass": yes, at the bottom of them for en → hi, with the base at zero and
NLLB-600M, a model with 1.5× the parameters trained on 40× the pairs, at
about 55.

The base cannot do the task at all — handed `English: … Hindi:` it writes
English, and loops ("the year was a year of the year …"). 22,000 steps of
fine-tuning later the same weights produce Hindi sentences that carry the
structure and most of the content of the source: *Like some other experts,
he is skeptical about whether diabetes can be cured* → कुछ अन्य विशेषज्ञों
की तरह वह इस बात से भी अवगत हैं कि मधुमेह की … — right frame, "aware"
where "skeptical" should be, and *mice* rendered as माइनस, which is where
a 2M-pair, 400M-parameter translator slips: rare nouns, names, numbers.
Decoded from the finished checkpoint (`ask.py --mode translate`, greedy):

```
The train to Mumbai leaves at six in the morning.
  -> मुंबई के लिए ट्रेन सुबह छह बजे से रात को बंद है।
     ("The train for Mumbai is closed from six in the morning until night")

Where is the nearest hospital?
  -> नजदीकी अस्पताल कहां है?                                          <- correct

मुझे कल दिल्ली जाना है।
  -> I have to go to Delhi tomorrow.                                   <- correct
```

Two of three are clean. The third carries subject, destination and time
across and then invents the verb — *leaves* becomes *is closed until
night* — which is what a chrF in the low 40s looks like sentence by
sentence: most of the content, an unreliable predicate. Where it slips is
what the plan predicted: rare nouns, names, numbers. Where it holds is
everyday sentence structure in both directions, which is what the web
page's *translate* mode is for.

---

## 25. A Python coder: 700,000 steps, then instruction tuning

`docs/history/CODER_PLAN.md` is the one-week plan for a checkpoint of this
architecture that writes working Python: 700,000 steps over a 2.78B-token
corpus that is 65% Python, then instruction tuning, then pass@1 on
HumanEval and MBPP. This section is the log of it, kept in the order the
run happened: the zero-point at step 100,000, the probe at 250,000, the
unattended run to 700,000, and the final tune. The finished checkpoint
scores **MBPP 12.5%** and **HumanEval 4.9%** ("The final result", below);
`docs/MODEL_CARD.md` is the one-page summary of what it is.

### The corpus and the tokenizer

`coder_fetch.sh` then `coder_build.sh`, 2 h of CPU after the downloads:

| part | source | text | documents |
| --- | --- | --- | --- |
| Python | codeparrot-clean, shards 1–10 | 7,297 MB | 948k |
| exercises | jinaai/code_exercises, fill-in-the-blank items dropped | 992 MB | 1,289k |
| English | fineweb-edu, 2 shards | 4,090 MB | 833k |
| Hindi | `data/mixed.txt` (§17) | 1,324 MB | 224k |
| | interleaved by `mix_corpus.py` | **13.7 GB** | |

`code32k`, trained on a 500 MB sample of the mix, encodes it to 2.78B
tokens — one pass is exactly the 700,000-step budget at batch 8 × 512.
Against `multi32k` from §22, the vocabulary moved where the sample did:

| benchmark | `code32k` B/tok | `multi32k` B/tok |
| --- | --- | --- |
| Python | 5.18 / 4.83 | 4.42 |
| English | 4.20 | 4.33 |
| Hindi | 8.44 | 9.54 |

Python 10–17% cheaper per byte, Hindi 12% dearer. That is the whole
argument for training a tokenizer per mix rather than reusing one.

### Phase 1: val loss

Same combo preset as every 350M-class run here, lr 6e-4 → 6e-5 cosine over
the full 700k, warmup 2,000. 0.396 s/step, 11 h of GPU.

| step | 5k | 10k | 20k | 30k | 40k | 50k | 60k | 70k | 80k | **85k** | 90k | 100k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | 4.586 | 4.048 | 3.810 | 3.664 | 3.597 | 3.555 | 3.531 | 3.485 | 3.459 | **3.436** | 3.439 | 3.440 |

**The last 20,000 steps are flat**, and the best checkpoint is step 85,000
rather than the newest. Early for a plateau: the cosine has barely decayed
at 100k of 700k, and 410M of 2.78B tokens means nothing has been repeated.
Either noise around a still-falling curve, or lr 6e-4 — carried over from
the 36k-step Hindi runs, where the whole cosine fitted inside the budget —
is too high for this mix. Phase 2 tells them apart at step 150,000.

### Phase 1: pass@1 is zero, and that is the expected zero-point

`eval_code.py` on both tests, greedy, one sample per problem, base
checkpoint in `continue` mode:

| | problems | pass@1 |
| --- | --- | --- |
| HumanEval | 164 | **0.0%** (0/164) |
| MBPP, sanitized test | 257 | **0.0%** (0/257) |
| *CodeParrot-110M, 25B tokens* | | *~4%* |
| *SantaCoder-1.1B / phi-1-small-350M* | | *~18% / ~45%* |

The samples say why, at temperature 0.2:

```
def is_prime(n):         ->  if n == 'default': return False ...
                             then `def check(self, check)` four times over
def fibonacci(n):        ->  # n = n + 1 + n + n + n + n + n + n ...
# Compute the factorial  ->  the factorial of n-neutrality in the number of
                             n-neutralities in the number of ...
```

Valid Python-shaped text, no working logic, and the repeated-token loop
that every base model in this log falls into (§22's `def fibonacci`, §20's
Hindi answers). Nothing here is diagnostic yet: 14% of the schedule is in,
and the plan's 10–25% is the figure for step 700,000 *after* instruction
tuning. What the run buys is a measured floor, so the first non-zero score
at a later phase boundary means something.

Both benchmarks ran concurrently in about an hour. Decoding is
launch-bound (§9), so a second eval process raised GPU utilisation from 8%
to 61% and cost almost nothing; both together alongside training peak at
12.7 GB of the 16.3 GB card.

### Phase 2: steps 100,000 to 250,000 (2026-09-11 09:15 to 2026-09-12 02:24)

Same command with `--stop-at 250000`. 150,000 steps, 16 h of GPU at 0.398
s/step, one interruption (below). Val loss, every 25,000 steps:

| step | 100k | 125k | 150k | 175k | 200k | 225k | **250k** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val | 3.440 | 3.417 | 3.368 | 3.367 | 3.335 | 3.312 | **3.276** |
| best so far | 3.436 | 3.405 | 3.368 | 3.344 | 3.309 | 3.309 | **3.276** |

**−0.160 across the phase, and the last eval is the best one** — the phase
ended on 3.2976, 3.2907, 3.2995, 3.2908, 3.2758, still descending.

**The phase-1 plateau was noise, not the learning rate.** §1 left the
question open: flat over the last 20,000 steps, best checkpoint not the
newest, either fluctuation or lr 6e-4 carried over from runs whose whole
cosine fitted in the budget. The test set at step 150,000 was "materially
below 3.43 or change the schedule". It came in at 3.368, 0.068 below phase
1's best, and had already passed the bar at 125,000. Nothing was changed.
A second flat stretch appeared at 195k–225k (3.3086 → 3.3124, five evals
without a new best) and resolved the same way within 5,000 steps. Read
flat stretches of this length as the noise floor of a single-pass run, not
as a signal.

At step 250,000 the model has seen 1.02B of the corpus's 2.78B tokens,
epoch 0.37, and 36% of the schedule.

### pass@1 at step 250,000: still zero, but the samples moved

| | step 100,000 | step 250,000 |
| --- | --- | --- |
| HumanEval | 0.0% (0/164) | 0.0% (0/164) |
| MBPP, sanitized test | 0.0% (0/257) | 0.0% (0/257) |
| val loss | 3.4361 | 3.2758 |

The score is the same and the model is visibly not. Same three prompts,
same seed and temperature 0.2, at the two checkpoints:

```
def is_prime(n):
  100k   if n == 'default': return False   ... then `def check(self, check)` x4
  250k   if n == 1: return n / else: return n / return 0
         then __add__, __radd__, __rsub__ with isinstance(other, self.__class__)

def fibonacci(n):
  100k   # n = n + 1 + n + n + n + n + n + n + n ...
  250k   \"\"\"Find the index of a fibonacci number from the number of n\"\"\"
         for i in range(0, n + 1, -1):
             if n % n == 0: return i
         return -1

# Compute the factorial of n
  100k   the factorial of n-neutrality in the number of n-neutralities in ...
  250k   n-way of the gyro. / - Ayurvedic: Ayurvedic is the term used to ...
```

At 100,000 steps the completions were Python-shaped noise. At 250,000 they
are *wrong programs* — a docstring that states a plausible task, a `for`
over `range(...)`, a modulo test, a `return -1` sentinel, and a run of
dunder methods using `isinstance` and `self.__class__` correctly as
idiom. The logic is still broken in every case (`range(0, n+1, -1)` is
empty, `n % n` is always 0), the repetition loop is still there, and the
third prompt still escapes into English prose, which is the 30% of the
corpus that is fineweb-edu showing through a comment.

**pass@1 is the wrong instrument at this end of the curve.** It is
thresholded on executing correctly against hidden tests, so it reports
zero across an interval in which the model learned function structure,
docstrings, control flow and class protocol. Val loss moved 0.160 over the
same span and says more. Keep running both benchmarks at each phase
boundary for the series, but read the samples and the loss until the first
non-zero appears.

### Instruction tuning at step 250,000: the first non-zero

Run at 36% of the schedule to decide whether the remaining 50 h of GPU
were worth spending. **They are: the pipeline produces a working coder.**

`ckpt_coder.pt` (step 250,000) tuned for one epoch on 293,691 pairs —
200,000 code_exercises, 43,728 OpenCodeInstruct, 40,000 glaive, 10,763
docstring pairs — 14,727 steps, 1 h, lr 5e-5, loss on answer tokens only.

| | base, step 250k | **instruction-tuned** |
| --- | --- | --- |
| held-out answer loss | 2.2808 | **1.1476** |
| HumanEval pass@1 | 0.0% (0/164) | 0.0% (0/164) |
| MBPP pass@1 (sanitized test) | 0.0% (0/257) | **5.1% (13/257)** |

**Thirteen MBPP problems execute correctly against their hidden tests.**
That is the first non-zero in this log, and it arrives at 36% of the
pretraining schedule, on 1.02B of 2.87B tokens. CodeParrot-110M reaches
~4% on HumanEval after 25B tokens; this is 5.1% on MBPP after 1.02B.

Three readings.

- **Instruction tuning is what converts the model's idiom into programs.**
  The base checkpoint scores zero on the same problems with the same
  decoder. Everything §25 observed — docstrings, `for`/`range`, correct
  `isinstance` — was latent capability that the base model could not aim
  at a task. 293k pairs aimed it.
- **The two benchmarks disagree, and MBPP is the right one to watch here.**
  MBPP's problems are short, self-contained and close in shape to the
  exercise pairs; HumanEval's are longer and need more compositional
  reasoning. A model that solves 5% of MBPP and 0% of HumanEval is exactly
  what a 400M model at a third of Chinchilla-optimal should look like.
  Expect HumanEval to stay at or near zero until much later, if it moves
  at all.
- **The answer loss was still falling when the epoch ended** (1.1476 at
  the last of 30 evals, a new best every time). The 200k cap on exercise
  pairs is leaving value unspent: the final tune at step 700,000 should
  run on more of the 1.29M, and `EX_CAP=0` is the knob.

#### What it means for the remaining budget

Proceed. The 450,000 steps left are now buying a known-good pipeline more
compute rather than testing whether there is one. Revised expectation for
the tuned step-700,000 checkpoint: **MBPP in the low teens, HumanEval in
low single digits**, on the reasoning that MBPP went 0 → 5.1% for the
first 36% of pretraining plus a capped tune, and the remaining 64% plus an
uncapped tune is a larger increment than that but not a multiple of it.
That is below the plan's original 10-25% on HumanEval, and the honest
number to quote is MBPP's.

### The final result: instruction-tuned at step 700,000 (2026-09-15)

`ckpt_coder_sft.pt`: the step-700,000 base instruction-tuned on all
1,383,159 pairs (475,807 packed rows, 87.4M answer tokens), one epoch,
59,476 steps, 6 h 38 min. Held-out answer loss **1.6442 -> 0.9179**, a new
best at the final eval, so even the uncapped epoch had not saturated.

| | base, `continue` | tuned, `question` | tuned, `continue` |
| --- | --- | --- | --- |
| HumanEval | **4.9%** (8/164) | 0.0% (0/164) | 3.0% (5/164) |
| MBPP | 0.0% (0/257) | **12.5%** (32/257) | — |
| *CodeParrot-110M, 25B tokens* | *~4%* | | |
| *SantaCoder-1.1B / phi-1-small-350M* | *~18% / ~45%* | | |

**The headline is MBPP 12.5%**, up from 5.1% at the step-250,000 probe:
2.8x the pretraining and 4.7x the instruction data roughly doubled it.
**HumanEval reached 4.9%**, its first non-zero, on the *base* model.

Both figures land where §the plan predicted at step 250,000 ("MBPP in the
low teens, HumanEval in low single digits"), and below the original plan's
10-25% on HumanEval, for the reason given there: 2.87B tokens is about a
third of compute-optimal for 398M parameters, and the phi-1-style exercise
data that justified the higher target is 7% of this corpus rather than most
of it. For scale, CodeParrot-110M needs 25B tokens to reach ~4% on
HumanEval; this reaches 4.9% on 2.87B.

#### The 0.0% was a prompting artifact, and finding it changed the number

`eval_code.py` chose `question` mode for any checkpoint carrying
`qa_templates` and `continue` for any that did not, with no override. That
is right for MBPP, whose items are prose task descriptions, and wrong for
HumanEval, whose native form *is* a continuation: a signature and docstring
to complete. Asked as a question, the tuned model writes a fresh function
instead of continuing the given one, and scores 0.0%. Asked to continue,
the same weights score 3.0%.

`--mode {continue,question}` now forces it. Two things follow.

- **Report which mode produced a number.** A 0.0% that is really 3.0% is
  the kind of error that survives into a paper.
- **Instruction tuning genuinely cost a little raw continuation ability**:
  4.9% base against 3.0% tuned, both in `continue` mode, a fair comparison.
  The tune bought 0 -> 12.5% on MBPP and paid ~2 points of HumanEval for
  it. That is a real specialisation trade, not an artifact, and at this
  scale it is clearly worth it.

### Phase 3: steps 250,000 to 700,000, one unattended run (2026-09-12 to 09-14)

The three planned phases were collapsed into one `--stop-at 700000` after
the probe: the scheduled task makes phase boundaries pure manual overhead,
`--steps 700000` is passed either way so the cosine is identical, and
`--stop-at` only decides when the process exits. 450,000 steps, 47.8 h of
GPU, finished 2026-09-14 18:38.

| step | 250k | 300k | 350k | 400k | 450k | 500k | 550k | 600k | 650k | **700k** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | 3.276 | 3.217 | 3.161 | 3.098 | 3.049 | 2.961 | 2.869 | 2.796 | 2.734 | **2.723** |

**−0.553 over the phase**, and the shape is the interesting part. The
decline ran at a near-constant 0.055 per 50,000 steps from 250k to 450k,
*accelerated* to 0.092 as the cosine began to bite (450k→500k), then eased
to 0.062 and finally flattened to 0.011 over the last 50,000 as the
learning rate reached its 6e-5 floor. Best val 2.7222 at step 685,000;
the run ended at 2.7234, a difference well inside the noise floor (§ the
review above), so read it as flat rather than as slight overfitting.

One pass, 2.87B tokens, epoch 1.00. The model has now seen each token
exactly once.

**Two failures during this phase, both fixed in code.** A kill while
writing the 4.8 GB `.last` left a truncated zip that `torch.load` refuses,
and the scheduled task then restarted training every 30 minutes, died in
11 seconds each time, and looked healthy doing it -- for ~3 h. Checkpoint
writes are now atomic (`atomic_save`, write-then-`os.replace`), and
`--resume` falls back to `<out>` with a loud warning rather than dying.
Separately, `coder_curve.csv` -- the CSV mirror of this very table, added
so the curve does not live in one log file -- sat at 103 points for 18
hours while the run reached 700,000: on Windows `cmd`'s `>>` takes an
*exclusive* handle, so while the trainer's wrapper was appending, no other
process could open the log to read it, and the read error was being
swallowed. The refresh now also takes points from the checkpoint (always
readable) and reports a locked log instead of passing over it.

### A review of the training loop, and what it changes about the readings above

Prompted by a corrupted resume point (below), `train.py` was read end to
end on 2026-09-12 rather than patched further. Two findings, one of which
revises earlier conclusions in this section.

**1. The val-loss estimate is much noisier than the deltas being read off
it.** `evaluate()` averages `iters=20` batches of `batch_size` windows.
On the coder run that is 160 windows of 512 tokens: 82k tokens out of a
**278M-token val split, 0.03% of it**. Measured directly on
`ckpt_coder.pt` at step 265,000, six different window sets of that size
give:

| window set | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| val loss | 3.2617 | 3.1139 | 3.2109 | 3.2203 | 3.4761 | 3.3695 |

Spread 0.36, standard deviation 0.125. With more windows: 3.3050 +/-
0.039 at iters=100, 3.3133 +/- 0.019 at iters=400.

The fixed seed does real work here -- successive evals see the *same*
windows, so the comparison between two steps is paired and the curve's
large moves are trustworthy. Phase 2's fall of 0.160 is far outside the
noise and stands. **But the small features are not interpretable.** The
"plateau" at the end of phase 1 (3.436 -> 3.451, four evals) and the
second at 195k-225k were each about 0.015 on a statistic whose window-set
standard error is 0.125; they say something about 160 particular windows
and nothing dependable about the model. The §1 analysis of whether the
learning rate was too high was, in hindsight, reading tea leaves, and the
step-150,000 "decision point" was answered by a 0.068 move that is only
half a standard error. Nothing was decided wrongly -- the conclusion "do
not change the learning rate" was right for other reasons, and the run
has improved steadily since -- but the evidence was weaker than it was
presented as.

`--eval-iters` now exposes this; 200 costs ~30 s per eval, under 2% of a
33-minute interval, and cuts the error ~3x. It is deliberately **not**
changed mid-run: adding windows shifts the mean and would break the
current curve's comparability with its own earlier points. A related
consequence worth stating: `<out>` is selected by this statistic, so the
"best" checkpoint is picking between numbers separated by less than their
own sampling error, and is better thought of as "a good checkpoint near
the end" than as the genuine optimum.

None of this touches §1-24. Those numbers come from `eval_bench.py`,
`eval_golden.py`, `eval_qa.py`, `eval_translate.py` and `eval_code.py`,
which score *entire* held-out files or benchmark sets with no sampling.

**2. Checkpoint writes were not atomic, and a kill destroyed the resume
point.** `torch.save` writes in place. The coder run was killed while
writing the 4.8 GB `ckpt_coder.pt.last` at step 265,000, leaving a
truncated zip that `torch.load` rejects with "failed finding central
directory". Worse than the loss itself: the scheduled task then restarted
training every 30 minutes, hit the unreadable file, died in 11 seconds,
and repeated -- self-healing machinery faithfully repeating a fatal error
looks exactly like self-healing machinery working, and it went unnoticed
for about three hours.

Both fixed. `atomic_save()` writes beside the target and `os.replace`s it,
which is atomic within a volume, so a kill can no longer destroy the
previous checkpoint; `train.py` and `finetune.py` both use it for every
checkpoint write. And `--resume` now falls back: if the resume point is
unreadable it loads `<out>` instead, warns that it is continuing without
optimizer moments or sampler position, and carries on. Starting from step
zero, or looping on a fatal error, are both worse than a dent in the
curve.

### Running it without a terminal

Three operational findings, all paid for in wall clock, and the third is
the one worth carrying to any long run on Windows.

The `bash.exe` on PATH is the WSL stub, not Git Bash.

A long run needs an owner that outlives the terminal. Training is now a
Windows scheduled task firing every 30 minutes, whose wrapper exits
immediately if a `train.py` process is already alive: a firing during
healthy training is a no-op, a firing after a crash restarts from
`ckpt_coder.pt.last`, and the worst case after any interruption is 30
minutes idle plus at most 33 minutes of unsaved steps.

**A task registered with `/it` still dies to Ctrl+C in the interactive
console.** An interactive token means it shares that console, so a shell
exiting or a tool call being interrupted delivers Ctrl+C to the trainer as
well. It reads as `Last Result: -1073741510` on the task
(`STATUS_CONTROL_C_EXIT`) and a bare `^C` at the end of the stderr log,
and it killed the run twice — phase 1 at step 10,000, phase 2 at step
105,000, 2 h 51 min of idle GPU between them. The wrapper now launches the
trainer through `start`, which gives it a console of its own; nothing in
the interactive console can signal it. `docs/history/TASKS.md` holds the commands.

---

## 26. Reading the val loss: what the number's own error is

Every section above quotes a val loss to four decimals. This one asks what
those decimals are worth, because §25 had already found the answer
uncomfortable: six different window sets of the default size, on the same
`ckpt_coder.pt` at step 265,000, gave 3.11, 3.22, 3.26, 3.32, 3.37, 3.48 --
a spread of 0.36, standard deviation 0.125. The curve was internally
consistent, because the seed is fixed and every eval sees the same windows,
so its large moves are real. But a 0.01-0.03 difference read off it says
nothing about the model, and best-checkpoint selection was choosing between
numbers that differ by less than the error of the estimate.

Two changes, neither of which moves an existing number.

**The log now prints the error beside the number.** `evaluate()` returns the
mean and the standard error of that mean across batches, and the training log
reads `val loss 1.8597 +/- 0.0058`. Nothing about the estimate changed; it
just stopped hiding how precise it is.

**`--eval-windows N` evaluates on N windows spread evenly over the split**
instead of `--eval-iters` random batches. The random set has two faults
beyond its variance: draws clump, so a set can land disproportionately in one
register of a mixed corpus, and it is drawn `batch_size` at a time, so
changing `--batch-size` silently changes which windows the number is measured
on and two runs stop being comparable. A strided set is N windows whatever the
batch size, and needs no cache: the same corpus and the same N give the same
windows on any machine.

Measured on tinyshakespeare with the 200-step `tiny_gqa` (val split 111,540
bytes; ground truth is the mean over **all 435** non-overlapping windows,
1.8661):

| windows | random, 25 seeds | strided |
| --- | --- | --- |
| 320 | mean 1.8647, sd 0.0081, worst error **0.0197** | 1.8611, error **0.0049** |
| 960 | mean 1.8646, sd 0.0051, worst error **0.0105** | 1.8669, error **0.0009** |

Four times closer at 320 windows, eleven times at 960. Read that as a floor
rather than a headline: tinyshakespeare is one author in one register, which
is the case where covering the split and sampling it differ least. The
corpus where the random estimator was worst -- sd 0.125 -- is the coder's
13.7 GB of interleaved Python, English and Hindi, and that is exactly the
shape stratification is for. That measurement was not repeated here because
the corpus is rebuilt from public sources rather than kept (`docs/DATASETS.md`),
and the run it belonged to is finished.

**What was deliberately left alone.** `eval_windows` returns the same indices
it always has, and the default is still `--eval-iters 20`, because every val
loss in this file was read through it; a "better" default would silently
restate every number in the log. New runs should pass `--eval-windows 400`.
Each checkpoint now records how its number was measured (`eval_spec`), and a
`--resume` that changes the method says so, because a curve measured one way
cannot be continued by a curve measured another.

---

## 27. The released 400M past its training length, zero-shot

§3 asked whether YaRN earns its place, and answered it at 17M and 47M
parameters on tinyshakespeare. The released checkpoints are 398M, trained at
512 tokens on three languages, and carry two things the nano presets did not:
`rope_theta = 1,000,000` and a 256-token sliding window on layers 0-9. Both
change the question. This is the same experiment on `AnuLM-Base-400M`, with
no retraining of any kind.

```bash
python -m anulm fetch_hindi --mb 300 --keep-prob 0.3 --out data/hindi_ctx.txt
python -m anulm eval_context --ckpt release/AnuLM-Base-400M --data data/hindi_ctx.txt \
                       --device cuda --batches 24 --multipliers 1 2 4
```

Held-out Hindi, 1.98M tokens through the model's own `multi32k` tokenizer,
24 windows per setting:

| context | naive | YaRN | delta |
| --- | --- | --- | --- |
| 512 *(trained)* | 3.9212 | — | — |
| 1024 | 4.0180 | 4.0090 | −0.0091 |
| 2048 | 4.0507 | **4.0232** | **−0.0275** |

**The headline is how little it degrades.** Walking out to 4x the training
length costs 0.13 naively. The `tiny_mla` preset in §3 — θ=1e4, no window —
went 1.54 to 3.03 over the same extension, a collapse. This model barely
notices, and that is the θ=1e6 choice plus the sliding window doing exactly
what §15 predicted: half the layers never meet a phase they were not trained
on, because they cannot see further than 256 tokens.

Loss by position inside a 2048-token window says where YaRN's 0.028 comes
from:

| positions | naive | YaRN |
| --- | --- | --- |
| 0–512 *(in-distribution)* | **4.0113** | 4.0424 |
| 512–1024 | **3.9406** | 3.9436 |
| 1024–1536 | 4.1315 | **4.0850** |
| 1536–2048 | 4.1194 | **4.0217** |

The same trade as §3, at 20x the scale: YaRN is **worse** on the range the
model was trained for (+0.031) and better beyond it, by more the further out
it goes (−0.098 in the last quarter). Nothing here is free; the band blend
buys the tail by spending in-distribution accuracy.

**What this does and does not settle.** It settles the zero-shot case: at 400M
the architecture extends to 4x without retraining, gently, and YaRN helps at
the far end. It says nothing about whether *training* at 2,048 with YaRN
produces a model that is genuinely good there, which is the other half of the
question and needs GPU time rather than an evaluation. That run is in flight —
`docs/history/TASKS.md`, "In flight: long context at 2,048" — continuing this same
checkpoint on 46M tokens of the same three-language mix.

Two caveats worth stating rather than burying. The evaluation corpus is Hindi
only, while the model was trained on Hindi, English and Python, so the
absolute losses sit above the 4.4410 the checkpoint reports on its own mixed
split; only the comparisons within the table are meaningful. And 24 windows
per setting is a small sample — the §26 machinery would put an error bar on
each of these, which `eval_context.py` does not yet do.

### A number that fell out on the way

Getting this far required `eval_context.py` to accept an exported folder,
which it — and four other evaluation scripts — did not, despite
`docs/TUTORIAL.md` §11 promising exactly that. With that fixed, the released
base can be scored on the golden set of §19 for the first time:

| checkpoint | EM% | MC% |
| --- | --- | --- |
| `ckpt_hindi_mixed36k` (Hindi only, §21) | 11.2 | **85.8** |
| `AnuLM-Base-400M` (three languages, §22) | **13.2** | 80.7 |

The multilingual model reproduces the exact missing word more often and picks
it out of four choices less often. That is not a contradiction: exact match
rewards having seen the phrasing, and the three-language corpus is 2.1 GB
against 1.3 GB, while multiple choice rewards discriminating between plausible
Hindi words, and this model spent a third of its budget on English and Python.
The same trade §22 measured in bits/byte, showing up in accuracy.

---

## 28. Training at 2,048: what it actually bought

§27 extended the released base past its training length without retraining.
This trains it there. `AnuLM-Base-400M`, continued for **10,000 steps at
block 2,048 with YaRN** (`yarn_original_context=512`, factor 4) on 46M tokens
of the base's own three-language proportions — 82M tokens seen, which is 55%
on top of the 148M the base was trained with. Five hours on one RTX 5070 Ti,
unattended; `docs/history/TASKS.md` has the recipe and the scheduled-task setup.

### First, a result that was wrong

The first evaluation showed a uniform −0.72 at every length, which is the
shape of a mistake rather than a finding. It was: `mix_corpus.py` had been
given the whole of `data/hindi_ctx.txt`, and `eval_context.py` evaluates on
the last 10% of the file it is given — so the evaluation text was in the
training corpus. Nine probe passages out of nine from that tail appear
verbatim in the mix. Everything below is on `data/bench_hindi.txt`, the slice
`mix_corpus.py` holds out, where the same nine probes appear **zero** times.

This is the second time this project has been caught by the same class of
error; §9 records the first, and `make_bench.py` exists because of it. The
lesson that generalises: a held-out split of a *file* is not held out if the
file went into the mix whole.

### Loss by position, which is the context question

Within a 2,048-token window, on held-out Hindi neither model has seen:

| | 0–512 | 512–1024 | 1024–1536 | 1536–2048 | last − first |
| --- | --- | --- | --- | --- | --- |
| base, naive | **4.0400** | 4.0872 | 4.0330 | 4.1128 | **+0.0728** |
| base, YaRN | 4.0743 | 4.0873 | 4.0007 | 4.0065 | **−0.0678** |
| trained at 2,048 | 3.6693 | 3.6555 | 3.5956 | **3.5839** | **−0.0854** |

Read the last column. The base with plain RoPE gets *worse* the further into
the window it goes — it is being asked about positions it never saw. YaRN
zero-shot inverts that sign, for the price of +0.034 at the positions it was
trained on. Training at 2,048 inverts it slightly further, to −0.085.

**Which is the deflationary finding.** Five GPU-hours of continued
pretraining moved the slope from −0.068 to −0.085. Zero-shot YaRN, which
costs nothing, had already done most of the work. If what you want is for a
400M model of this shape to behave sensibly at 4× its training length, the
rotary fix is the part that matters; the training is buying something else.

### What the training did buy: everything, uniformly

bits/byte on the three held-out benches `mix_corpus.py` set aside:

| | Hindi | English | Python |
| --- | --- | --- | --- |
| `AnuLM-Base-400M` | 0.6001 | 1.5208 | 1.0433 |
| continued at 2,048 | **0.5323** | **1.3897** | **0.8102** |
| delta | −0.068 | −0.131 | −0.233 |

Nothing regressed, in any language, at any length — the fear with a
continuation is that it adapts to one register and loses the others, and at
matched proportions it did not. But that is a *compute* result, not a context
one: 55% more tokens on a model that had seen 148M of them. Python gains most
because the base saw the least of it. The level differences in the position
table above are this effect, not the extension; only the slope is about
context.

One caveat on fairness: the benches are held out of this run's corpus and
drawn from the same public sources the base used (hiwiki, C4,
codeparrot-clean), but they are a fresh fetch, so they are a held-out slice
of *this* corpus and an out-of-sample draw for the base. That flatters the
continuation somewhat. The position-slope comparison does not depend on it.

### Reproducing

```bash
python -m anulm fetch_hindi --mb 300 --keep-prob 0.3 --out data/hindi_ctx.txt
python -m anulm fetch_web  --mb 200 --out data/en_ctx.txt
python -m anulm fetch_code --mb 120 --out data/py_ctx.txt
python -m anulm mix_corpus --source hindi data/hindi_ctx.txt 190 \
                     --source english data/en_ctx.txt 75 \
                     --source python data/py_ctx.txt 36 --out data/ctx_mix.txt
python -m anulm bpe encode --tokenizer data/multi32k.json --data data/ctx_mix.txt \
                     --out data/ctx_mix.multi32k.bin
# then run_ctx_phase.cmd 10000, or the train.py line inside _ctx_run.cmd
python -m anulm eval_bench release/AnuLM-Base-400M ckpt_ctx2k.pt \
                     --bench data/bench_hindi.txt --device cuda
```

The curve is `ctx2k_curve.csv`: val 4.3031 at step 250 to 4.0501 at 10,000,
measured at 2,048 on the mixed split and so not comparable with the base's
4.4410, which was measured at 512 on a different one.

---

## 29. LoRA against a full fine-tune at 398M

LoRA exists because a 70B model will not fit on your card. This model is
398M, so the premise does not hold and the question has to be asked rather
than assumed: on a checkpoint this size, is training 0.4% of the parameters
a good trade?

Same data for every row -- 17,143 Hindi question/answer pairs built by
`make_qa.py` from held-out Wikipedia text, 349 pairs held out again for the
loss, 2,183 packed rows of 512. Same base, `AnuLM-Base-400M`, whose held-out
answer loss before any tuning is **3.9028**. One RTX 5070 Ti.

| | held-out loss | improvement | of full | wall clock | what you keep |
| --- | --- | --- | --- | --- | --- |
| LoRA r=16, attention, 1 epoch | 3.6430 | −0.260 | 51% | **67 s** | **5.7 MB** |
| LoRA r=16, + all experts, 1 epoch | 3.5934 | −0.309 | 60% | 349 s | 108.7 MB |
| LoRA r=64, attention, 3 epochs | 3.5693 | −0.334 | 65% | 189 s | 22.5 MB |
| **full fine-tune, 1 epoch** | **3.3912** | **−0.512** | 100% | 131 s | 1,517.6 MB |

**The full fine-tune wins on quality and on time.** It reaches twice the
improvement of the best LoRA row in two thirds of that row's wall clock. At
398M, "fine-tune the whole thing" is the right default, and the honest
summary of LoRA here is that it buys **artefact size and memory, not quality
or speed**: 5.7 MB against 1.5 GB is a factor of 266, and gradients plus
AdamW moments fall from ~4.8 GB to ~18 MB, which is the difference between
needing `--grad-ckpt` on an 8 GB card and not.

So the rule this measurement suggests: full fine-tune when you want one good
model; LoRA when you want *many* -- ten domain adapters cost 57 MB and ten
full fine-tunes cost 15 GB -- or when the card cannot hold the optimizer.

**Adapting the experts is not the way to close the gap.** They are 269M of
the 398M, so it looks like the obvious lever, and it is the worst row in the
table per unit of time: +0.049 over attention-only for 5x the wall clock.
Two reasons. Each of the 24 experts per layer sees only the tokens the
router sends it, so 1,411 adapters each train on a fraction of the batch.
And the grouped-GEMM path stacks expert weights directly, so adapters force
`--moe-impl sparse` and give up the 1.48x that path is worth (§9). Raising
the rank on attention is cheaper and better. `apply_lora` now refuses
expert targets under `--moe-impl grouped` with that explanation rather than
an AttributeError from inside the kernel.

**What LoRA does keep.** B is initialised to zero, so step 0 is the base
model to float noise and a fine-tune cannot start worse than the checkpoint
it began from -- visible in the table as every row improving monotonically
from 3.9028. And LoRA wants a higher learning rate: 2e-4 to 3e-4 against the
5e-5 that suits a full fine-tune, because far fewer parameters have to move.

```bash
python -m anulm make_qa --data data/hindi_ctx.txt --out data/qa_lora.jsonl \
                  --heldout data/qa_lora_heldout.jsonl
python -m anulm finetune --ckpt release/AnuLM-Base-400M --qa data/qa_lora.jsonl \
    --heldout data/qa_lora_heldout.jsonl --out ckpt_lora.pt --lora --lr 2e-4
python -m anulm lora merge ckpt_lora.pt ckpt_lora.full.pt
```

One caveat on reading these numbers: a single epoch on 17k pairs is a small
fine-tune, and the gap between LoRA and a full pass may narrow with more
data -- §20 and §23 tuned on 56k and 37.5k pairs respectively. What the
table settles is the shape of the trade at this scale, not its limit.

---

## 30. Four thousand prompts through the serving path

Every section above scores a model on a metric. This one asks what the
*serving code* does when it is used a lot, because a benchmark harness and
the thing behind the demo page are different programs, and only one of them
had ever been run four thousand times.

`tools/sweep.py` drives `serve.Engine` -- the same object `serve.py` and
`app.py` use, with the same templates, stop rules and decoding -- over every
prompt in three real sets, and records every reply:

| | prompts | source |
| --- | --- | --- |
| code | 1,138 | MBPP full (974) + HumanEval (164), asked as prose or continued |
| translate | 2,024 | FLORES-200 devtest, both directions |
| continue | 969 | the opening line of each held-out document, three languages |

Greedy, temperature 0.2, 96 tokens, on one RTX 5070 Ti. Two hours.

| | errors | empty | stopped at EOS | repeated 4-grams | degenerate | ms/reply |
| --- | --- | --- | --- | --- | --- | --- |
| code | **0** | **0** | 85.6% | 4.7% | 2.9% | 1,942 |
| translate | **0** | **0** | 98.5% | 1.8% | 1.2% | 1,108 |
| continue | **0** | **0** | 3.0% | 66.9% | **81.2%** | 2,966 |

"Degenerate" is a reply whose 4-grams are more than half repeats.

**Nothing crashed and nothing came back empty**, across 4,131 generations,
three tokenizers, three checkpoints and both scripts. That is the result
worth having from a sweep: an empty reply and a wrong reply score the same
on pass@1, and neither shows up in a bits/byte number at all.

### The serving path gives the same answer as the evaluation path

Scoring the 2,024 translations with the same chrF the benchmark uses:

| | this sweep, via `serve.Engine` | §24, via `eval_translate.py` |
| --- | --- | --- |
| English → Hindi | 41.7 | 41.5 |
| Hindi → English | 43.7 | 43.4 |

Within 0.3 chrF of the published numbers, on all 1,012 sentences per
direction. The two paths differ in real ways -- the server picks the
direction from the script, caps the temperature and cuts at the end of the
first sentence -- so agreeing this closely says the number a visitor gets
from the demo is the number in this file. Nothing had checked that before.

### The base model degenerates on four continuations in five

81.2% is a large number and it deserves the caveat that goes with it: it is
**greedy decoding with no repetition penalty**, which is the worst case, and
it is the setting the sweep used because it is what the benchmark numbers in
§24 and §25 were measured with. Re-running the same 250 prompts the way the
demo actually suggests:

| decoding | stopped on its own | repeated 4-grams | degenerate |
| --- | --- | --- | --- |
| greedy, no penalty | 2.8% | 67.2% | **80.8%** |
| temperature 0.8, penalty 1.3 | 18.8% | 16.3% | **12.4%** |

Six and a half times less degeneration for two settings. So the honest
statement is not "the base model loops" but "**greedy free continuation at
398M loops, and sampling with a repetition penalty mostly fixes it**" --
which is why `app.py` carries a repetition-penalty slider and says so on the
page, and why `serve.py` has always applied 1.3 in question mode.

The instruction-tuned models barely have the problem at all: the coder
degenerates on 2.9% of replies and the translator on 1.2%, because both were
tuned to produce an answer and stop. Fine-tuning does not just teach the
task, it teaches termination -- 85.6% and 98.5% of their replies end on EOS
against the base's 3.0%.

### The replies are kept

`sweep/<segment>.jsonl` holds every prompt and reply. `tools/samples.py`
selects from them for `docs/SAMPLES.md` and the demo page, choosing the
replies **nearest the median repetition** among those that stopped on their
own -- typical output rather than the best in the file -- and the aggregate
numbers above travel with the samples so a reader can see what was filtered
out. The first sample it picked for the coder is clean, commented Python
that does not sort the matrix it claims to sort, which is a fair portrait of
a 398M model and would never have survived hand-picking.

```bash
python -m tools.sweep --device cuda            # resumable; run_sweep.cmd for a long one
python -m tools.samples                        # -> docs/samples.json, docs/SAMPLES.md
```

## 32. The lab: what learns faster on one consumer GPU

Every section above spends GPU days on one recipe. This one asks which
*recipe* to spend them on. The constraint that shapes it: on the RTX 5070 Ti a
174M-active model trains at ~14,600 tokens/s, about 1.26B tokens a day, so
quality is bought in tokens and anything that makes a token teach more is worth
more than any size change. `experiments/lab.py` is a harness for asking that
cheaply: a proxy of the same architecture (8 layers, width 512, 16 experts
top-2 + shared, the `multi32k` vocabulary; 88M parameters) trained on 25M
tokens of `data/ctx_mix.multi32k.bin` in ~6 minutes, all runs with the same
data order per seed, the same WSD schedule and the same held-out windows. 35
runs.

### First, the measurement was wrong

The first sweep split held-out data the way `train.py` does, as the last 10%
of the file. The file is ordered by source. Sampling 60 windows from each part:

| part of `ctx_mix.multi32k.bin` | Hindi | English | code |
| --- | --- | --- | --- |
| first 30% | 43 | 9 | 8 |
| 30–60% | 29 | 21 | 10 |
| 60–90% | 21 | 33 | 6 |
| **last 10% (the val split)** | **0** | **57** | **3** |

So every val loss read through the tail split on this file is an English
number, and the ideas aimed at Hindi could not show. The lab now holds out
every 10th 256k-token chunk (160 Hindi / 153 English / 71 code windows of
384) and reports each language and their mean. `train.py --val-interleave`
does the same; it is off by default only so older curves stay comparable, and
every new run should use it.

### The ideas, one at a time (AdamW, 25M tokens)

Mean held-out loss over the three languages; lower is better. Seed-to-seed
noise on the baseline is 0.066 (4.946 vs 5.012), so only a change several
times that, or one that repeats on the second seed, is counted.

| idea | loss | vs baseline | tokens/s | verdict |
| --- | --- | --- | --- | --- |
| baseline | 4.946 | | 78k | |
| **Muon, batched** (below) | **4.575** | **−0.371** | 61k | keep |
| bigram teacher, weight 1 → 0 by 50% (new) | 4.728 | −0.218 (seed 1: −0.216) | 67k | keep |
| **tied embeddings** | **4.739** | **−0.207** | 78k | keep, free |
| merge-tree embeddings, input (new) | 4.759 | −0.187 (seed 1: −0.185) | 70k | keep |
| merge-tree, output head (new) | 4.752 | −0.194 | 74k | keep |
| grow depth: half the tokens at half depth | 4.838 | −0.108 | **92k** | faster *and* better |
| no weight decay on embeddings | 4.919 | −0.027 | 76k | within noise |
| hashed bigram/trigram input memory (+67M params) | ≈ baseline* | 0 | 75k | drop |
| in-window token cache added to the logits | 5.031 | +0.085 | 76k | drop |
| loop layers 2–5 twice (shared weights) | 5.116 | +0.170 | 57k | drop |
| backprop only the hardest 70% of tokens | 5.554 | +0.608 | 78k | drop |
| **bigram log-probs ADDED to the logits** | **5.473** | **+0.527** | 70k | drop |

(* measured before the split fix, on English-only held-out data: 5.357 against the baseline's 5.361; not re-run.)

The two new ideas:

- **Merge-tree embeddings** (`merge_tree` in `AnuLMConfig`). A BPE token is
  a merge of two earlier tokens, so row *t* of the table is trained as
  `W[t] + (E[a] + E[b]) / 2`, recursively down the merge tree. A rare token
  like a long Hindi word starts from the vectors of its common pieces, and
  every gradient on a common piece improves its descendants. Unrolled it is
  a fixed sparse matrix, `E = P @ W`, with 393,657 nonzeros for `multi32k`
  (12 per token), so it costs ~0.4 GFLOP per step. It is a
  reparameterisation, not new capacity: `bake_merge_tree()` writes `P @ W`
  back as a plain table and the served model is an ordinary one.
- **A bigram teacher** (`bigram_teacher.py`, `train.py --bigram-teacher`).
  One count pass over the training split gives, for every previous token,
  the distribution of the next; a KL term pulls the model toward it early
  and fades to zero by half-way. It is distillation with no teacher model.
  The last row of the table is the control that makes it interesting: the
  *same* statistics added permanently to the logits are the worst idea
  tested. Soft targets carry information about every vocabulary entry at
  every position and then get out of the way; a fixed prior has to be
  un-learned everywhere it is wrong. Keeping the teacher on to 80% of the run
  was worse (4.760) than fading it by 50%; weight 2 beat weight 1 (4.692).

**Batched Muon.** `muon.py` orthogonalised each 2D update separately. An MoE
has hundreds of same-shaped expert matrices (336 in the proxy), so each
Newton-Schulz iteration was hundreds of tiny kernels and Muon ran at 26k
tokens/s, a third of AdamW. `zeropower_batched` stacks same-shaped updates
and runs one batched matmul per iteration. The updates are bit-identical to
the per-matrix ones (a test holds it); the speed went to 61k tokens/s, and
with it Muon went from not worth it to the largest single gain here.

### Together

| recipe (25M tokens) | seed 0 | seed 1 | time |
| --- | --- | --- | --- |
| baseline | 4.946 | 5.012 | 320 s |
| merge-tree + teacher | 4.571 | 4.623 | 404 s |
| merge-tree in + out + teacher | 4.484 | | 422 s |
| Muon + tied | 4.443 | | 413 s |
| Muon + tied + merge-tree out | 4.445 | | 430 s |
| Muon + tied + teacher 2 | 4.429 | | 492 s |
| Muon + tied + grow | 4.473 | | **342 s** |
| **everything** (Muon, tied, merge-tree in + out, teacher 2, grow) | **4.400** | **4.395** | 442 s |

Under AdamW the two new ideas add up exactly (−0.19 and −0.22 → −0.38, on
both seeds). On top of Muon and tied embeddings they add only ~0.04 more:
all four mostly fix the same thing, rare vocabulary rows that learn slowly,
and Muon plus a shared input/output table already fix most of it. That is a
real negative result about the new ideas and it is reported as one. Their
place is where Muon is not used, which today includes every fine-tuning
script in this repository.

### What it is worth, in tokens and in time

The baseline was also trained to 50M and 100M tokens, each with its own
full schedule:

| baseline tokens | 25M | 50M | 100M |
| --- | --- | --- | --- |
| held-out loss | 4.946 | 4.466 | 4.219 |

Interpolating in log-tokens, the full recipe at 25M (4.400 / 4.395) sits
where the baseline would be at **~60M tokens: about 2.4x the learning per
token**. By the clock, the full recipe given 299 s (17.5M tokens) reached
4.577, which the baseline reaches at ~43M tokens, ~545 s: **about 1.8x faster
to the same loss**. Two cautions. The training split is 41M tokens, so the
100M baseline repeats its data 2.4 times, which flatters the multiplier a
little. And this is an 88M proxy at 25M tokens; gains measured this early in
training can shrink at 400M parameters and billions of tokens. Muon's is the
one with outside evidence of surviving scale.

### What changed in the code

- `muon.py`: batched Newton-Schulz across same-shaped matrices (default on).
- `model.py`: `merge_tree` config field, `bake_merge_tree()`;
  `decode_from_embeds()`, a KV-cached decoder for audio/image prompts
  (captioning and transcription no longer re-run the whole prefix each
  token); `enable_chunked_loss()`; a `NATIVE_GQA` switch. The last two are
  written and tested but **not yet measured on the GPU**, so both stay off.
- `train.py`: `--val-interleave`, `--bigram-teacher`, `--schedule wsd`,
  `--ce-chunk`, `--native-gqa`, and a warning when the first step reserves
  more than 92% of the card (on Windows that spills silently to system RAM:
  batch 16 without checkpointing asked for 19.3 GB and ran 4x slower).
- `export_hf.py` bakes a merge-tree checkpoint before export.
- Seven new tests; 62 pass.

### At 400M the gain does not hold

Before spending days on it, the recipe was run at the real size: the
`350m` preset (420M parameters, 218M active), 10,000 steps of batch 8 x 512
on the same corpus -- one pass over its 41M training tokens -- against a
plain-AdamW baseline with the same schedule (WSD), data order and held-out
split (`--val-interleave --eval-windows 400`).

| 400M, 41M tokens | held-out loss | tokens/s |
| --- | --- | --- |
| baseline, AdamW | 4.6015 +/- 0.039 | 15,448 |
| Muon + tied + merge-tree both + bigram teacher 2 | **4.5574** +/- 0.043 | 8,834 |

At step 1,000 the recipe was far ahead (6.37 against 6.80), exactly as in
the lab. By the end the baseline had caught up to within about one standard
error, and the recipe had cost 43% more time per token -- so at equal GPU
hours it is **worse**. What the lab measured is real but it is an
*early-training* effect: all four ideas speed up learning the vocabulary,
which is most of what a model does in its first 25M tokens and a shrinking
part of it after. The proxy, with a 512-wide model and a 32k vocabulary, is
also far more embedding-dominated than the 1024-wide model, which is where
these ideas act. So the 2.4x above stands for what it measured and does not
transfer.

The verdict for the next pretraining run is therefore the boring one:
**plain AdamW, without gradient checkpointing** (the +30% measured on the
16 GB card), `--schedule wsd --val-interleave --eval-windows 400`. Muon,
with its learning rate tuned at 400M rather than taken from the proxy, is
the one idea worth a second look; tuning it is a few more 45-minute runs.

The 400M check also caught a bug in this section's own code, and it is
worth recording because it looked like the recipe diverging. The merge-tree
model caches its composed tables in eval mode, keyed on the weight's
version counter. The fused AdamW step updates weights without bumping that
counter, so every evaluation after the first scored the current network
against step 999's embeddings: held-out loss "rose" from 6.37 to 10.66 while
the training loss fell to 4.43. The cache is now dropped whenever the model
returns to training, a test holds it, and the final weights re-scored
correctly give the 4.5574 above.

Reproduce any row: `python experiments/lab.py NAME [flags]`, e.g.
`python experiments/lab.py full --muon --tie --merge-tree 1.0 --merge-out --teacher 2.0 --grow 0.5`.
Growing depth is lab-only for now; it is not in `train.py`.

## 33. Looking facts up: retrieval plus a reader

The demo's weak point is answering: asked "What is the capital of India?",
the question-answering model says the capital is "the Roman Empire". A model
that has read ~230M tokens stores few facts, so the idea here is to stop
asking it to remember and let it read: retrieve a passage, then extract the
answer from it.

### The retriever (`rag.py`)

BM25 over 932,648 passages of ~100 words, cut from Simple English Wikipedia
(241,787 articles) and Hindi Wikipedia (163,093), `wikimedia/wikipedia`
20231101, CC BY-SA. It is written in numpy from scratch, because the usual
packages import scipy and Smart App Control blocks scipy on this machine.
Words are hashed rather than looked up, so 12 processes tokenise with nothing
to merge; the index builds in 28 s; a query takes 8-40 ms.

Recall (the answer string appears in the top-k passages):

| | R@1 | R@3 | R@10 |
| --- | --- | --- | --- |
| Hindi MLQA dev, 300 questions | 24.7% | 35.0% | 46.3% |
| English SQuAD dev, 300 | 8.7% | 15.3% | 20.7% |
| 20 demo-style questions (`data/rag_demo_questions.jsonl`) | 13/20 | 15/20 | |

English SQuAD's answers come from full English Wikipedia, much of which is
not in Simple Wikipedia, so that row is a coverage limit more than a ranking
one. Two tweaks from first principles both lost on all three sets and are off:
scoring the article title as its own field (−4 to −6 points of R@1) and a
bonus for an article's lead paragraph (worse again).

### The reader: generation failed, pointing half-worked

`make_rc.py` builds 59,400 examples from SQuAD (English) and MLQA's
machine-translated SQuAD (Hindi). Each example has the right passage plus
two hard negatives, which are what the retriever itself returns for the
question minus anything containing the answer. In 15% of examples the right
passage is left out and the target is "not found in the passages". The
held-out tests are never trained on: SQuAD dev, MLQA hi.hi test (native
Hindi questions), XQuAD hi and IndicQA hi. Each test gives the right passage
plus two hard negatives.

| reader (F1, 300 each) | SQuAD en | MLQA hi | XQuAD hi | IndicQA hi | demo, end to end |
| --- | --- | --- | --- | --- | --- |
| untuned QA model, same prompt | 3.4 | 2.6 | 1.9 | 0.6 | 0/20 |
| generative reader (`finetune.py`, 1 epoch) | 4.9 | 1.5 | 2.7 | 1.7 | 0/20 |
| **pointer reader** (`rc_pointer.py`, 1 epoch) | **37.4** (EM 21.0) | 7.1 | 10.3 | 4.9 | 0/20 |

The generative reader learned the format and learned to abstain; it says
"not found" on 21–79% of questions instead of looping. It did not learn to
read: it answered "not found" to "Who wrote Hamlet?" while holding two Hamlet
passages. Two things were wrong for a model this size. First, the question
came after the passages, so in a left-to-right model every passage token was
encoded without knowing what to look for. Second, only 1% of positions
carried loss, and the answer had to be generated.

`rc_pointer.py` fixes both. The question comes first, and a 2-way linear
head on the backbone scores every position as the answer's start and end,
with a reserved position 0 for "no answer". The target is dense and exact,
and the reader can only return text that is in the passages. English
reading rose from F1 4.9 to 37.4. Hindi barely moved, because its training
data is machine-translated English and its tests are native Hindi.

End to end it still gets 0 of 20. Both halves fail. The retriever hands
"capital of India" passages about Vaishali, and most Hindi questions
unrelated articles. The reader, even holding the right article, answers
"Who wrote Hamlet?" with "Thomas Wyatt" and "Who discovered penicillin?"
with "Paul Ehrlich". For scale, BERT-base reaches ~88 F1 on SQuAD, and 37
is what a backbone that has read 230M tokens can do with one epoch of this
data. The method is sound and each stage moved by a measured amount; the
backbone is the limit, as it was in section 32.

### The same reader on a better-read backbone: Qwen3-0.6B

To separate the method from the backbone, the identical pointer reader
(same data, one epoch, same learning rate) was trained on **Qwen3-0.6B-Base**
(Apache 2.0, 36T tokens) instead of this project's 400M base. This is a
comparison, not a from-scratch result: anything built on it must be labelled
as built on Qwen3. `tools/qwen.py` loads Qwen3's dense checkpoints into
`model.py` unchanged in function: against transformers' `Qwen3ForCausalLM`,
maximum logit difference 0.00 and 100% next-token agreement on English, Hindi
and code. `hf_tok.py` puts its tokenizer behind `bpe.BPE`'s interface.

| pointer reader (F1, 300 each) | SQuAD en | MLQA hi | XQuAD hi | IndicQA hi | demo |
| --- | --- | --- | --- | --- | --- |
| AnuLM 400M backbone | 37.4 | 7.1 | 10.3 | 4.9 | 0/20 |
| **Qwen3-0.6B backbone**, 1 epoch | **79.9** (EM 71.3) | 5.2 | 8.2 | 3.0 | **4/20** |
| Qwen3-0.6B, 2 epochs | 78.7 | 4.3 | 8.5 | 2.4 | 4/20 |

English reading more than doubles with only the backbone changed, which
confirms the diagnosis above: the method was sound and the 230M-token base
was the limit. Hindi does not move on either backbone. The training data is
machine-translated English, the tests are native Hindi, and Qwen's tokenizer
needs ~1.55x `multi32k`'s tokens for Hindi, so the model says "no answer" on
half of them. End to end, every correct demo answer ("William Shakespeare",
"Tokyo", "Au", "…दिल्ली") came when retrieval handed over the right article, and
most misses came when it did not. The bottleneck has moved to retrieval and to
Hindi reading data. A second epoch changed nothing.

### What does not fit a 16 GB card

Training all of Qwen3-0.6B inside the speech or vision stack (625M
parameters with the 180,613-id multimodal vocabulary, AdamW, plus Whisper or
SigLIP) needs ~26 GB. On Windows that does not fail: WDDM pages the excess to
system RAM (measured: 15.6 GB dedicated + 10.4 GB shared) and the run slows
18x. One such run ran the machine low enough on RAM that the session stopped
it. `fit_memory()` (gradient checkpointing and a chunked loss above 500M
parameters or a 100k vocabulary) is exact and helps, but it is not enough
here. Adapters (`lora.py`) are the route for multimodal work on this backbone.
The partial Qwen VQA checkpoint that did get trained (1,000 of 4,179 steps)
scores 37.4% on A-OKVQA, against 40.9% for the AnuLM model after 3 full
epochs, which is not a comparison either way.

### Our own speech models have plateaued

Another round on each, scored on the same clips: Hindi, 3 more epochs on the
FLEURS + IndicTTS mix, 48.4% → **51.8%** WER; English, a fourth LibriSpeech
epoch, 8.2% → **8.9%**. Held-out loss improved in both (1.341 → 1.295, 0.736 →
0.696) while the error rate got worse, which is the cross-entropy-versus-output
pattern `docs/SPEECH.md` records. The demo keeps `ckpt_asr_ls100_e3.pt` and
`ckpt_asr_hi_mix2.pt`. More speech quality now needs more data, not epochs.

### Retrieval by meaning: dense beats keywords, and our own reader starts answering

Two retrieval fixes were tested against the diagnosis that retrieval, not
reading, now gates the demo. One failed. Reading each of the top-k passages
alone and keeping the most confident answer (reader-based reranking) cut
Qwen's demo score from 4/20 to 2/20: a reader trained on three passages at a
time is not calibrated across single passages.

The other worked. A borrowed embedding model, `intfloat/multilingual-e5-small`
(MIT, 118M parameters, the same kind of component as Whisper and SigLIP
here), embeds all 932,648 passages in 5 minutes and finds them by meaning;
it also matches across scripts (a Hindi question scores the English passage
that answers it at 0.862, the Vaishali passage at 0.735).

| retriever | demo R@1/3/10 | MLQA hi R@1/3/10 | SQuAD en R@1/3/10 |
| --- | --- | --- | --- |
| BM25 | 65 / 75 / 90% | 25 / 35 / 46% | 9 / 15 / 21% |
| **dense (e5)** | **90 / 100 / 100%** | 32 / 43 / 56% | 10 / 18 / 25% |
| hybrid (reciprocal-rank fusion) | 75 / 90 / 100% | 30 / 45 / 59% | 11 / 16 / 25% |

| end to end, demo questions | BM25 | dense | hybrid |
| --- | --- | --- | --- |
| Qwen3-0.6B reader (not from scratch) | 4/20 | **7/20** | 2/20 |
| **AnuLM 400M reader (ours)** | 0/20 | **5/20** | 2/20 |

Our own from-scratch reader now answers "What is the capital of India?" with
"New Delhi" in both English and Hindi, and names जवाहरलाल नेहरू as the first
Prime Minister. Its 5 includes one false positive from the substring check
("Hamnet Shakespeare" is Shakespeare's son), so strictly it is 4. Hybrid
retrieval scores well on recall and badly end to end, because BM25's
near-misses confuse the reader, so `rag.py` now defaults to dense. The
open-domain F1s stay low (under 6) for two reasons that are not about
ranking: SQuAD's answers are mostly not in Simple Wikipedia, and native Hindi
reading is still weak.

## 34. AnuLM-Decide: typed, calibrated decisions in one pass

TypeSafe's Jev (September 2026) is a "System One" model: it returns choices
with calibrated probabilities instead of text, and it is fast because it
never generates token by token. Its weights and architecture are closed.
`decide.py` builds the same kind of model on this project's own backbone,
for one use case: routing banking support messages (BANKING77, CC BY 4.0;
77 intents, 10,003 training and 3,080 test queries).

The message and all 77 intent names go through the model once. A linear head
scores the hidden state at the last token of each intent's name, and a
softmax gives a probability for every intent. Options are shuffled in
training, so it reads names, not positions. It is trained with cross-entropy
on the demo base below, then calibrated with one temperature fitted on 1,000
held-out training queries.

| BANKING77 test (3,080 queries) | accuracy |
| --- | --- |
| Jev, zero-shot (independent benchmark) | 80.1% |
| **AnuLM-Decide** (trained on this task, 861 s) | **89.2%** |
| fine-tuned BERT (Casanueva et al.) | 93.6% |

The comparison with Jev is not like for like. Jev was never trained on this
task; ours was. A small model trained for a fixed task beating a general one
is the expected result, and the independent benchmark says so too.

| calibration | ECE | Brier | mean confidence |
| --- | --- | --- | --- |
| raw | 7.58% | 0.177 | 96.8% |
| temperature 2.70 | **2.38%** | 0.159 | 88.6% |

Raw, it was overconfident, as the independent test also found Jev to be (88%
confidence at ~80% accuracy). One temperature removed two-thirds of the
calibration error without changing a single prediction. With calibrated
confidence it can choose when to answer:

| answer only when confidence >= | answers | accuracy on those | handed to a human |
| --- | --- | --- | --- |
| 0.5 | 91.4% | 93.5% | 8.6% |
| 0.7 | 84.4% | 96.3% | 15.6% |
| 0.9 | 73.9% | 97.7% | 26.1% |

Latency: 53 ms per query on the RTX 5070 Ti (one pass over ~400 tokens),
about 330 ms on CPU. The chat model takes 1-2 s to write an answer, so that
is 30-45x, not the 100x first guessed. Caching the intent names, which never
change, would cut the per-query input from ~400 tokens to ~25. That is the
obvious next speed-up, and its accuracy cost is still to be measured.

## 35. A demo base in a day: decaying a copy of the run

The main base-v2 run keeps its learning rate at the peak until step 2.2M
(~6 Oct). With a warmup-stable-decay schedule, most of what the final decay
buys can be had early by decaying a **copy**. `experiments/archive/demo_branch.py`
paused the run at step 700k and trained the copy 700k -> 800k with the
learning rate falling linearly to its floor. The main run was not touched:
it resumed from the same resume point the same day.

| | held-out loss | bits per byte |
| --- | --- | --- |
| main run at 700k | 3.989 | 0.900 |
| **demo base after the 100k-step decay** | **3.393** | **0.765** |

On that base:

* **Chat** (`ckpt_chat_v2.pt`, 12.5 minutes on 23,022 human-written pairs,
  22% Hindi; `make_chat.py`). The old QA model rambled or looped on every
  question in `experiments/chat_samples.py`. The new one answers in the form
  and language asked: lists for "tips", Hindi for Hindi. It also gives true
  identity answers, though those were in the training data. Facts from memory
  are still wrong: the Taj Mahal is placed near Lucknow, and the list-vs-tuple
  answer is wrong.
* **Reader** (`ckpt_rc_pointer_v2.pt`):

| reader (F1, 300 each) | SQuAD en | MLQA hi | XQuAD hi | IndicQA hi | demo end to end |
| --- | --- | --- | --- | --- | --- |
| old base | 37.4 | 7.1 | 10.3 | 4.9 | 4/20 |
| **demo base** | **57.2** | **11.3** | **18.5** | **8.4** | **6/20** |

The new demo answers are "Who built the Taj Mahal?" -> Shah Jahan and "Which
river flows through Varanasi?" -> Ganga. The penicillin answer counts but is
a whole sentence containing "Fleming".

`app_omni.py` now uses the chat model, the new reader, and a Decide tab. The
Chat tab lets you choose between looking an answer up in Wikipedia and the
chat model's own words, so a request like "give me three tips" is not forced
through retrieval. Tested end to end through the running app on CPU: every
tab answered correctly on its samples. One environmental break came up.
Smart App Control began blocking Piper's DLL on 2026-10-01, so `voice.TTS`
falls back to Windows' own speech engine. That engine has English voices
only on this machine, so Hindi replies are text until a Hindi voice is
installed.

### The general version, zero-shot: well behind Jev, but well calibrated

`decide.py train-general` trains the same architecture on six label sets
that contain nothing about banking. Those are CLINC150's 119 non-banking
intents, MASSIVE intents and scenarios in English and Hindi, and DBpedia
topics: 48,644 examples, each with a random 5-77 of its task's labels,
shuffled. All of BANKING77 is held out, along with every banking,
credit-card, exchange-rate and currency intent in the other sets. The
temperature is fitted on held-out data from the training tasks only.
Training took 21 minutes on the demo base; held-out accuracy on the training
tasks reached 92.7%.

| BANKING77 test, 3,080 queries | accuracy | ECE |
| --- | --- | --- |
| Jev, zero-shot (independent benchmark) | **80.1%** | not published |
| **AnuLM-Decide general, zero-shot** | **43.2%** | 3.67% (17.25% raw) |
| AnuLM-Decide trained on BANKING77 | 89.2% | 2.38% |

Zero-shot it is 33x chance (1.3%) and nearly 37 points behind Jev. What it
does keep is calibration: at confidence >= 0.7 it answers 17.5% of queries
at 86.3% accuracy, and at >= 0.9 it answers 7.3% at 94.2%. On tasks it never
saw, `experiments/decide_samples.py` got clear topics and sentiment right
with high confidence ("Add the onions and fry until golden" -> cooking,
0.998). It also produced one dangerous confident error: "Someone is using
my card right now, block it!" -> not urgent, 0.78. Zero-shot decisions
from this model are not safe for anything that matters.

The likely gaps are scale (a 174M-active base that has read 2.5B tokens) and
breadth (6 label sets where a general decision model needs hundreds). Fine
distinctions between near-synonymous intents are among the hardest zero-shot
cases. For a fixed task with labelled data, the trained model (89.2%) is the
right tool. The general version is a measured baseline, not a replacement
for Jev.

## 36. Decide: speed, and decoder vs encoder backbones

**Speed** (`experiments/decide_speed.py`, trained BANKING77 model; results in
`docs/results/decide_speed/`). On the RTX 5070 Ti, one query takes about 44 ms
whatever the number of options: 44.8 ms with 2 options, 44.2 ms with 77,
42.7 ms with 150 (632 tokens). At batch 1 the GPU is bound by per-layer
overhead, not by tokens; the message alone (10 tokens) still takes 39 ms.
So caching the option names would gain at most 1.1x on the GPU, against
up to 4.7x on the CPU, where 150 options cost 494 ms against 106 ms for 2.
Batching is what pays: 23 queries/s at batch 1, 138 at batch 8, 157 at
batch 32-64 (3.7 GB peak). Loading the model takes 3.4 s.

**Backbones.** The decide head first ran on AnuLM as trained, a causal
decoder: each option sees the message and the options before it, never
those after. Two encoders were tried in its place, with the same head,
data, recipe and seeds:

* **AnuLM as an encoder** (`bidirectional.py`, the LLM2Vec recipe):
  attention made bidirectional, then 2,000 steps (10 minutes) of masked
  next-token prediction on the base-v2 corpus, 20% of tokens hidden.
  Masked-token loss went from 8.97 (the decoder simply switched to
  bidirectional) to about 3.9. Still this project's own weights.
* **ModernBERT-base** (Answer.AI, Apache 2.0, 149M parameters): an open
  pretrained encoder, as a reference point. **Not from scratch**.

| BANKING77 test, 3,080 queries | trained | ECE (cal.) | zero-shot | ECE (cal.) | ms/query |
| --- | --- | --- | --- | --- | --- |
| AnuLM decoder (sections 34-35) | 89.2% | 2.38% | 43.2% | 3.67% | 53 |
| AnuLM as encoder (bidirectional) | 89.5% | 2.02% | 41.6% | 4.59% | 50 |
| ModernBERT-base (borrowed) | **90.8%** | **1.75%** | **55.0%** | 18.12% | **12** |
| Jev, zero-shot (independent) | - | - | 80.1% | n/p | - |
| fine-tuned BERT (Casanueva et al.) | 93.6% | - | - | - | - |

(ms/query is the eval loop's timing, one query at a time, 77 options, the
same loop for all three.)

Answering only when calibrated confidence >= 0.7:

| | trained: answers / accuracy | zero-shot: answers / accuracy |
| --- | --- | --- |
| AnuLM decoder | 84.4% / 96.3% | 17.5% / 86.3% |
| AnuLM as encoder | 85.2% / 95.8% | 16.0% / 82.0% |
| ModernBERT-base | 88.5% / 95.9% | 61.4% / 72.3% |

What it shows:

* **Making AnuLM bidirectional did not help.** Trained, +0.3 points and
  slightly better calibration, within noise; zero-shot, 1.6 points worse.
  Ten minutes of adaptation left its masked-token loss (3.9) above the
  decoder's own next-token loss (3.4); a longer adaptation might change
  that, but on this evidence the attention direction is not what limits
  the model.
* **ModernBERT is better and 4x faster**, and the gap is largest
  zero-shot (+12 points). It is dense and was pretrained on about 2
  trillion tokens; the AnuLM demo base has read about 2.5 billion. The
  speed gap is mostly the MoE: AnuLM routes every token through 4 of 24
  experts in each of its layers, which costs time at batch 1.
* **ModernBERT's zero-shot confidence cannot be trusted.** After
  temperature scaling its calibration error is still 18%: confident
  (72.8% mean) where it is right 55% of the time, and at >= 0.9 only 80.5%
  accurate. A temperature fitted on the training tasks does not transfer
  to a new one. AnuLM's zero-shot models are weaker but honest about it.
* Trained on the task, all three land within 1.6 points of each other and
  close to fine-tuned BERT (93.6%). For a fixed task with labelled data the
  backbone matters little; for zero-shot, pretraining scale does.

## 37. One model that chats and decides

The chat model (section 35) writes text; the Decide models (sections 34, 36)
were full fine-tunes, so their weights no longer match the chat model and
two copies were needed. `decide.py train --mode` now offers two ways to keep
the chat model's weights fixed and add decisions on top:

* `--mode head`: train only the decision head, a linear layer (1,025
  parameters) on the chat model's hidden states.
* `--mode lora`: low-rank adapters (rank 16, 1.66M parameters, 0.4% of the
  model) on the attention, shared-expert and layer-0 linears, attached as
  forward hooks that are on only while making a decision.

All three trained on the chat model (`ckpt_chat_v2.pt`) with the same data,
recipe and seed; BANKING77 test, 3,080 queries:

| on the chat model | trains | accuracy | ECE (cal.) | conf >= 0.7: answers / accuracy | ms/query | still chats |
| --- | --- | --- | --- | --- | --- | --- |
| head only | 1,025 | 37.9% | 5.74% | 14.3% / 78.0% | 51 | yes |
| **LoRA** | 1.66M | **86.4%** | **1.96%** | 79.8% / 94.7% | 57 | **yes** |
| full fine-tune | 398M | 89.9% | 1.62% | 85.5% / 96.5% | 47 | no |
| (section 34: full, on the demo base) | 398M | 89.2% | 2.38% | 84.4% / 96.3% | 53 | no |

For head and LoRA, the saved backbone was checked to be bit-identical to the
chat model, and greedy generation through it identical token for token.

* **LoRA is the one to use**: 3.5 points below a full fine-tune, equally
  well calibrated, and the same file still chats. The cost is 1.66M extra
  parameters (6.6 MB) per decision task instead of a second 398M model.
* **Head only does not work** (37.9%). The chat model's hidden state at
  the end of an option's name does not, by itself, say whether the option
  fits; the model has to learn to look. Without any trainable backbone
  weights it cannot.
* LoRA adds about 10 ms per query (57 vs 47), from the adapters' extra
  matrix products; merging them into the weights would remove that but
  would change the chat model, which is the point to avoid.

## 38. Decide in Hindi: AnuLM against ModernBERT

ModernBERT-base (section 36) is an English and code encoder. Its tokenizer
splits Devanagari into byte fragments: a MASSIVE Hindi message is 30.3
tokens for it against 9.1 for AnuLM's multi32k (English: 7.0 against 7.5).
To measure what that costs, both were trained on MASSIVE (Amazon, CC BY 4.0)
intent detection, 60 intents, in Hindi and, as a control, in English.
`decide.py train --task massive-hi | massive-en`; 10,514 training messages,
1,000 held out from train for model selection and temperature. MASSIVE's
test split is not on disk, so its validation split (2,033 messages, never
used in training) is the test set. Option names are the English intent
names in both languages. One seed per run.

| MASSIVE intents, 60 | Hindi | ECE (cal.) | conf >= 0.7: answers / accuracy | English | ms/query |
| --- | --- | --- | --- | --- | --- |
| ModernBERT-base, full fine-tune (borrowed) | 67.5% | 2.92% | 52.0% / 92.2% | **88.1%** | 14 |
| **AnuLM chat model + LoRA** (the app's) | **82.6%** | 2.36% | 74.3% / 94.5% | 85.1% | 56 |
| AnuLM demo base, full fine-tune | **84.0%** | 3.50% | 79.4% / 93.9% | - | 48 |

* **In Hindi AnuLM wins by 15-16 points**, with the same method as
  ModernBERT (full fine-tune: 84.0% against 67.5%) and with the app's
  adapter alone (82.6%). Calibrated, it handles three in four Hindi
  messages automatically at 94.5% accuracy; ModernBERT, about half.
* **In English ModernBERT wins by 3 points** (88.1% against 85.1%), as on
  BANKING77 (section 36). The swing between the two languages, about 18
  points, is the Hindi pretraining and tokenizer.
* AnuLM drops 2.5 points from English to Hindi; ModernBERT drops 20.6.
* ModernBERT stays about 4x faster in both languages.

This is the case for a model of one's own: on the language it was built
for, a 174M-active from-scratch model trained on one consumer GPU beats a
mature open English encoder by a wide margin.

## 39. Post-training on base v2: speech, vision, chat and Decide

Base v2 (`ckpt_base_v2.pt`, 1.9M steps, held-out loss 3.3523 against the
demo base's 3.393) replaced the demo base under every post-trained model
(`experiments/archive/post_v2.py`, `experiments/omni_v3.py`; logs under `logs/`).
Each new model was scored beside the one it replaced on the same held-out
set before the swap. One seed throughout.

| model | measure | before | after |
| --- | --- | --- | --- |
| speech to text, English | WER, 100 held-out LibriSpeech clips | 8.4% | **7.1%** |
| speech to text, Hindi | WER, the first 50 FLEURS dev clips | 51.0% | **35.0%** (36.5% on all 657 dev + test) |
| captions | held-out loss, 20 Flickr30k val images | 2.704 | **2.617** |
| image questions | A-OKVQA val, 4-way multiple choice (1,145) | 40.9% | **43.5%** |
| chat | held-out answer loss (300 prompts) | 3.2000 | **3.1445** |
| Decide, BANKING77 | test accuracy (3,080), recipe F below | 86.4% | **89.0%** |
| Decide, MASSIVE Hindi | test accuracy (2,033), recipe F | 82.6% | **84.5%** |

* The speech and vision decoders read the same frozen encoders as before
  (Whisper-small, SigLIP); only the language model under them changed, grown
  with the audio and image vocabulary by `speech_vocab.py`. Uncontended they
  train at 0.29 s/step (ASR) and 0.26 s/step (vision, batch 8); the 2.4 h per
  ASR epoch recorded earlier was measured while sharing the GPU.
* Captions: on 10 distinct val images the new captioner was better on about
  8 and worse on 1, which fell into a greedy loop ("white and white ...").
  `caption()` now applies a repetition penalty of 1.2: on 20 distinct images
  it changed 9 captions, none for the worse, and ended loops such as
  "curling curling curling". A no-repeat bigram block also dropped articles
  ("a man in white shirt") and is not used.

**The LoRA comparison** (BANKING77 on `ckpt_chat_v3.pt`, lr 2e-4 unless
given; rank 16 unless given):

| run | adapter | params | accuracy | ms/query |
| --- | --- | --- | --- | --- |
| A | Q and V only | 0.74M | 83.34% | |
| B | attention | 1.47M | 87.01% | |
| C | dense (every linear but lm_head and routed experts) | 1.66M | 88.02% | |
| D | all, routed experts included | 28.3M | 90.23% | 255 |
| E | dense, rank 32 | 3.3M | 88.70% | |
| **F** | **dense, rank 64** (shipped) | **6.6M** | **89.03%** | **56** |
| G | D at lr 1e-4 | 28.3M | 88.77% | |
| H | D at lr 4e-4 | 28.3M | 90.65% | |
| ref | full fine-tune, lr 3e-5 | 398M | 90.29% | 52 |

* Adapting the routed experts (D, H) matches a full fine-tune, but the
  adapter switches the MoE to its sparse path, about 5x slower to serve.
  F is 1.2 points under D at a fifth of the latency, and is what the app
  serves. In Hindi F scores 84.46% against D's 84.65%.
* Adding K and the output projection to Q+V is worth 3.7 points; rank past
  16 is worth about one more.

The API benchmark (`examples/api_demo/benchmark.py`, 1,480 timed requests on
held-out data) records the served models end to end: Decide ~58 ms a query,
ASR ~0.11 x real time, chat ~30 tokens/s.

## 40. More Indian data, one night: it did not help

`experiments/indic_v4.py` tried the two cheapest sources of more Hindi:

| change | measure | v3 | v4 |
| --- | --- | --- | --- |
| Hindi ASR: + the second IndicTTS speaker (7,971 -> 13,679 clips), same recipe | WER, 657 FLEURS clips | **36.5%** | 38.2% |
| chat: + 28.5k Hindi pairs from ai4bharat/indic-instruct (22% -> 65% Hindi) | held-out answer loss | **3.1445** | 3.5662 |
| Decide F on that chat model | BANKING77 / MASSIVE-hi | **89.03% / 84.46%** | 88.31% / 84.16% |

* **More of one studio voice made real speakers worse.** IndicTTS is a
  single speaker per gender reading clearly; FLEURS is many real speakers.
  The ASR's own held-out loss fell (it holds out IndicTTS clips too) while
  the FLEURS WER rose. What Hindi ASR needs is many speakers (Kathbath:
  150 h, 121 speakers, gated).
* **Mostly-synthetic chat data diluted the model.** The added pairs are
  machine-translated (Dolly, OASST) or answered by Llama-2-70B (Anudesh).
  Hindi replies became more fluent but longer and repetitive, with stock
  openers ("नमस्ते! मुझे आपकी सहायता करने में खुशी हो रही है"), and English
  replies got worse ("Stay in the car" among health tips). A smaller share,
  10-20%, is the next thing to try.
* **Two data traps.** indic-instruct's Dolly has instruction / context /
  response columns where the other subsets have a messages list, and a
  reader written for one silently dropped it (13,605 pairs). And
  indic-align's Anudesh is mostly Marathi: Devanagari is shared by Marathi,
  Nepali and Sanskrit, so a script test is not a language test; Hindi
  against Marathi function words is.
* **Measure on enough clips.** Hindi WER on 50 FLEURS dev clips moved by
  several points between runs; this section uses dev + test, 657 clips.

Nothing from v4 was shipped. The second download batch (`data/extra_hi/`,
283k rows) waits for the smaller-share chat run.


## v17 vs v16 (18 Dec 2026, validation sets only)

| measure | v16 | v17 |
|---|---|---|
| tool choice, v16 validation (346) | 87.0% | **93.6%** |
| - English / Hindi / Hinglish | 93.1 / 100 / 71.6% | 93.1 / 100 / **88.8%** |
| - timers | 83.3% | 99.2% |
| - answer (study questions) | 73.8% | 77.5% |
| tool choice, v17 validation (221, new held-out wordings) | 51.6% | **66.5%** |
| reasoning with calculator steps (calc_v12 val_all) | 98.9% | **99.1%** |

v17 kept. Still wrong: study questions sent to `unsupported` (13 of 80) and held-out Hinglish timer wordings
("... minute ka countdown") taken as reminders or alarms. Logs: logs/agent_multistep/v17_val.log,
logs/toolchoice/v17*.log, logs/dpo/val_v17_checks.log.


## v19 vs v18 (19 Dec 2026, validation sets only)

v19 = v18's mix + `wordproblems_v2` (13,034 rows), 3,600 steps, 7.3 hours.

| measure | v17 | v18 | v19 |
|---|---|---|---|
| word problems, wordgate_v1/dev (135) | 44.4% | 40.0% | **77.8%** |
| - English / Hindi / Hinglish | | | 67 / 87 / 80% |
| reasoning with calculator steps (645) | 99.1% | 98.9% | 98.9% |
| tool choice, v16 set (346) | 93.6% | 94.2% | 93.6% |
| tool choice, v17 set (221) | 66.5% | 77.8% | 81.4% |
| tool choice, v18 set (192) | - | 75.0% | 76.6% |

v19 by story type: some left 93%, more came 67%, times 93%, shared equally 87%, how many at first 93%, groups then some lost 67%,
**some left then more came 13%** (2 of 15). The pass mark is 90%, so the gate test was not run and v19 was not uploaded.
Next run: v20 (`REVIEW_wordproblems_v3.md`, `REVIEW_toolchoice_v20.md`). Logs: logs/overnight/v19_scores.log.


## v20 vs v19 (19 Dec 2026): dev passes, the gate test fails

v20 = v19's mix + `wordproblems_v3` (18,000 stories built from events) + `toolchoice_v20`, 4,000 steps, 3.5 hours.

| measure | v19 | v20 |
|---|---|---|
| word problems, wordgate_v1/dev (135) | 77.8% | **91.1%** |
| - English / Hindi / Hinglish | 67 / 87 / 80% | 76 / 100 / 98% |
| word problems, wordgate_v1/gate_test (288) | not run | **81.9%: fails** (77 / 93 / 76%) |
| word problems with verbs never trained on, wordproblems_v3/validation (300) | - | 79.0% (70 / 82 / 84%) |
| reasoning with calculator steps (645) | 98.9% | 98.9% |
| tool choice, v16 set (346) | 93.6% | **90.5%** |
| tool choice, v17 set (221) | 81.4% | 88.7% |
| tool choice, v18 set (192) | 76.6% | 93.2% |
| tool choice, v20 set (240) | - | 99.2% |

The pass mark is 90%, so v20 was not uploaded and v17 stays the phone model. `wordproblems_v3` was written after reading dev's mistakes, so dev
flatters v20. On new verbs most misses have the wrong sign (won 213 -> minus): it learnt the list of verbs, not the idea. On dev, 9 of the
12 misses are English stories with two actions under one subject ("had 34 rupees and spent 21"), a form v3 does not have. On the v16 tool
set, "X samajh nahi aaya, help karo" now often goes to `unsupported` (20 of 33 misses). The gate stories were not read; only the scores by
kind and language were seen. Logs: logs/overnight/v20_scores.log, logs/reasoning/v20_v3val.jsonl.


## Two answer styles for word problems (20 Dec 2026, short checks)

Same 51,034 rows (v2 + v3 + v4), 1,200 steps each from the phone base. `wp4_all` gives the sum; `wp4_why` first says what changed
("17 less, 32 more."). Validation sets only; the gate test was not run. Neither is a release: v20 had 4,000 steps.

| measure | wp4_all | wp4_why | right only in all / only in why | v20 |
|---|---|---|---|---|
| dev (135) | 77.0% | 77.0% | 20 / 20 | 91.1% |
| v3 validation, verbs never trained on (300) | 57.3% | 62.7% | 38 / 54 (p 0.12) | 79.0% |
| v4 validation, new verbs and sentences (300) | 49.0% | 54.0% | 35 / 50 (p 0.13) | - |
| reasoning with calculator steps (645) | 89.8% | 93.2% | 23 / 45 (p 0.01) | 98.9% |

A small lead for saying the changes first, not certain on any one word-problem set. v21 uses it, starts from v20's adapter
(`omni_train.py --lora-from`, same phone base, so it still exports) and takes tool choice v21. The gate test runs only if v21 reaches 90% on
dev and 85% on new verbs. Logs: logs/overnight/wp4_scores.log, logs/overnight/v21_scores.log.


## v21 vs v20 (20 Dec 2026): reasoning and tools pass, new verbs do not

v21 = v20's adapter trained on for 4,000 steps (3.3 hours; step 2,600 kept) with `wordproblems_v4_why` and `toolchoice_v21`.

| measure | v20 | v21 |
|---|---|---|
| word problems, wordgate_v1/dev (135) | 91.1% | 91.1% (84 / 98 / 91% en / hi / Hinglish) |
| verbs never trained on, wordproblems_v3/validation (300) | 79.0% | **76.7%** |
| new verbs and sentences, wordproblems_v4/validation (300) | - | 70.3% |
| its own training stories, 300 drawn from wordproblems_v4 | - | 97.0% |
| reasoning with calculator steps (645) | 98.9% | **99.4%** |
| tool choice, v16 / v17 / v18 / v20 sets | 90.5 / 88.7 / 93.2 / 99.2% | **96.8 / 95.0 / 96.4 / 99.6%** |
| tool choice, v21 set (352) | - | 90.9% |

The gate test was not run (new verbs below 85%) and v21 was not uploaded. It knows the stories it trained on and does not carry them over to
new verbs; 43 more verbs changed nothing there. The rows are many, the sentences few: they come from a few dozen patterns. Next: `wordproblems_v5`,
168 stories that each have their own wording (the local qwen3 was tried for this and its stories were not usable). Logs:
logs/overnight/v21_scores.log, logs/reasoning/v21_v4train.jsonl.


## Book search: near passages are often accepted (20 Dec 2026)

`edtech/packs/vectors/near_miss_bench.py`, 120 own questions on two Class 6 packs. Half are answered by a passage of the pack; half are on the
same subject but not answered there ("why do plants need sunlight"). The rule was chosen on science; social science is only reported.

| accept rule | science: covered questions accepted / near misses accepted | social science |
|---|---|---|
| today: half the words (at least two), or cosine 0.40 | 27 / **18** of 30 | 24 / **13** of 30 |
| cosine 0.55, or the word rule with cosine 0.45 | 21 / **2** of 30 | 18 / **4** of 30 |

The earlier check (0 of 22 off-topic questions accepted) used questions from other subjects, which are much easier to refuse. The default is not
changed: the stricter rule also refuses 6 more covered questions in each subject. "Accepted" means any of the three hits passed, not that it was the
right passage. One author, small sets. Next: let the stricter rule decide only whether the answer is marked "Not sure", or have the model check
that the passage answers the question, and compare on the same sets.


## Short check wp5: stories with their own wording carry over (20 Dec 2026)

1,200 steps from v21's adapter with `wordproblems_v5` added (mode `wp5`). Same questions for both; p from a paired sign test.

| validation set | v21 | wp5 | fixed / broken | p |
|---|---|---|---|---|
| held-out v5 stories (333) | 52.3% | **67.3%** | 81 / 31 | < 0.001 |
| verbs never trained on, v3 (300) | 76.7% | 81.0% | 26 / 13 | 0.05 |
| v4 (300) | 70.3% | 71.3% | 23 / 20 | 0.76 |
| wordgate_v1/dev (135) | 91.1% | 88.9% | 4 / 7 | 0.55 |
| reasoning (645) | 99.4% | 98.6% | 2 / 7 | 0.18 |

The stories come nine rows to a story, so the rows are not independent and the p values are too small.

- **The scored checkpoint is step 400, not 1,200.** The trainer kept the lowest mean of all tasks' held-out losses relative to the start. Tool choice
  starts near zero (0.03) when a run begins from a trained adapter, so its noise decided, while the word-problem losses went on falling. New options:
  `--best-on TASK` chooses by named tasks, `--save-final` also keeps the last step. v21 may have been cut short the same way (step 2,600 of 4,000).
- Worse: two losses in a row (40.0% to 14.3% on the v5 stories). `wordproblems_v6` adds 12 such stories among 99.
- The run stopped once at about step 200 with the GPU out of memory, nine minutes after a game was opened on the PC, and was resumed from its last save.

v22 is the full run with v5 and v6. The one of its two checkpoints with the better mean of dev and new verbs is taken; the gate test runs only at
90% on dev and 85% on new verbs.


## v22: word-problem gate passed, timers broken (20 Dec 2026)

v22 = v21's adapter trained on for 4,000 steps (3.4 hours, no stop) with `wordproblems_v5` and `v6` added. The chosen checkpoint is the last step. Same
questions for both; p from a paired sign test (the v3-v6 rows share stories, so their p values are too small).

| measure | v21 | v22 | fixed / broken | p |
|---|---|---|---|---|
| word problems, wordgate_v1/dev (135) | 91.1% | **96.3%** (93 / 98 / 98% en / hi / Hinglish) | 12 / 5 | 0.14 |
| verbs never trained on, v3 (300) | 76.7% | **85.0%** (87 / 81 / 87%) | 34 / 9 | < 0.001 |
| new verbs and sentences, v4 (300) | 70.3% | **79.3%** | 38 / 11 | < 0.001 |
| held-out v5 stories (333) | 52.3% | **72.4%** | 100 / 33 | < 0.001 |
| held-out v6 stories (135) | 31.9% | **65.9%** | | |
| reasoning (645) | 99.4% | 99.2% | 2 / 3 | 1 |
| **gate test, wordgate_v1 (288)** | not run | **91.7%** (88 / 99 / 89%) | | |
| tool choice, v16 / v18 / v20 / v21 sets | 96.8 / 96.4 / 99.6 / 90.9% | 95.4 / **85.4** / 98.8 / 93.8% | | |
| tool choice, v17 set (221) | 95.0% | **70.6%** (44 / 48 / 95%) | 2 / 56 | < 0.001 |

- The word-problem gate (90%) is passed for the first time; v20 had 81.9%. English (88%) and Hinglish (89%) are each still below 90%.
- **Phase 1 is not passed and v22 is not uploaded:** tool choice is below 90% on two sets. All 56 lost v17 rows and all 21 lost v18 rows are timers:
  "set a countdown 3 minutes" goes to a reminder or an alarm. Likely cause: word problems grew from 0.50 to 0.65 of the mix against 0.10 for tool choice, and
  the checkpoint was chosen without looking at tool choice. v23 is a short repair run (1,200 steps, half the learning rate, tool choice 0.30).
- Two faults were ours, not the model's, and are fixed in `calc_steps.py` and the app's `CalcSteps.kt`: an answer typed as "1 15" became "115 15", and a number
  that is not in the question ("131 - 77 + 163" for 68) is now put back when exactly one question number is unused. No change on 84,077 correct training
  steps. On v22's saved replies: dev 96.3 to 97.0%, v3 85.3%, v4 81.3%, v6 66.7%, nothing broken (estimate, not a new run). The table above is without the fix.

Logs: logs/overnight/v22_scores.log, v22_rest_scores.log.


## v23: timers only partly repaired (20 Dec 2026)

v23 = v22's adapter trained on for 1,200 steps (78 minutes) at half the learning rate, tool choice 0.30 of the mix instead of 0.10. Scored with the
calculator fixes above.

| measure | v22 | v23, chosen (step 1,100) | v23, last step |
|---|---|---|---|
| tool choice, v16 / v18 / v20 / v21 sets | 95.4 / 85.4 / 98.8 / 93.8% | 97.4 / 95.3 / 100 / 94.6% | 97.4 / 94.3 / 99.6% / not run |
| tool choice, v17 set (221) | 70.6% | **80.5%** (58 / 67 / 98% en / hi / Hinglish) | **79.2%** |
| word problems dev / new verbs v3 / v4 / v5 / v6 | 96.3 / 85.0 / 79.3 / 72.4 / 65.9% | 95.6 / 85.3 / 81.0 / 72.4 / 63.7% | not run |
| reasoning (645) | 99.2% | 99.5% | not run |

**Not passed (every tool-choice set must reach 90%), gate test not run, not uploaded.** The last step's other scores were stopped: it had already failed the
v17 set. 40 of the 43 rows still missed there come from two held-out sentences, "set a countdown: ..." and "उल्टी गिनती ... की". Plain countdowns are rare in
the training rows (48 English, 48 Hindi, 96 Hinglish). `toolchoice_v22` adds 834 own rows where countdowns, alarms and reminders are asked for with the
same verbs; those two sentences stay held out. v24 = v23 + 1,200 steps with it. Logs: logs/overnight/v23_scores.log.


## The phone model v17 against v22 and v23 (20 Dec 2026)

| measure | v17 (on the phone) | v22 | v23 |
|---|---|---|---|
| word-problem gate test (288) | 38.9% | 91.7% | **91.3%** (89 / 99 / 86% en / hi / Hinglish) |
| word problems, dev (135) | 44.4% | 96.3% | 95.6% |
| verbs never trained on, v3 (300) | 6.0% | 85.0% | 85.3% |
| reasoning (645) | 99.1% | 99.2% | 99.5% |
| tool choice, v16 / v17 / v18 sets | 93.6 / 66.5 / 49.0% | 95.4 / 70.6 / 85.4% | 97.4 / **80.5** / 95.3% |
| tool choice, v20 / v21 sets | 49.2 / 61.4% | 98.8 / 93.8% | 100 / 94.6% |
| tool choice, all five together (1,351) | 66.5% | 90.1% | **94.1%** |
| private school tests without the book, Class 6 (80) / Classes 9-10 (50) | 10.0 / 4.0% | not run | 8.8 / 4.0% |

- v23's gate test was run because Pawan asked whether v23 can go to testers (20 Dec). v23 is better than v17 on every phone and maths measure. It misses our own
  mark on one set (v17 set, 80.5%: countdown timers taken as reminders).
- **Neither model knows school subjects by itself:** 8.8% and 4.0% on the school tests, answers often repeat themselves. In the app, answers come from the
  book packs; the model alone must not be trusted for them. `docs/SCHOOL_DATA_PLAN.md` is the plan for tests and data from kindergarten to Class 10.
- The school tests finished with Class 12 included (190 questions): v17 12 right (6.3%), v23 13 right (6.8%).
- v23's phone file is built (`mobile/out/anulm_omni_onefile_v23.pte`, 508,447,872 bytes); the parity check passes (exported graph = PC graph, 100%). Not
  uploaded at first; released for testers on 20 Dec (HF `toonist/AnuLM-Omni-400M`, `v23/`, commit 6ec85e8). Not run for v23: a
  test on the OPPO.
- Multi-step commands, the first 200 of multistep_reworded_test, as the app runs them (phone rules, else the model's loop): v17 93.5%, v23 **97.5%** (en 99, hi 96).
- v17's word-problem scores and all v22 scores are from before the calculator fixes. v23 and v17 were scored on the CPU where the GPU was training.
- Found on the way: a step like "5(3)" crashed the PC calculator (the app already caught it). Fixed; 345,262 correct training steps give the same result.

Logs: logs/reasoning/v23_gate_test.jsonl, v17_v3val.jsonl, logs/tutor/v17_school.json, v23_school.json, logs/overnight/rel_d.log (parity).


## v24: every mark passed, released (20 Dec 2026)

v24 = v23's adapter trained on for 1,200 steps (96 minutes) with `toolchoice_v22`. Chosen checkpoint: step 400. Scored by the training queue.

| measure | v22 | v23 | v24 |
|---|---|---|---|
| tool choice, v16 / v17 / v18 sets | 95.4 / 70.6 / 85.4% | 97.4 / 80.5 / 95.3% | 97.7 / **96.8** / 93.8% |
| tool choice, v20 / v21 / v22 sets | 98.8 / 93.8% / - | 100 / 94.6% / - | 100 / 94.6 / 99.3% |
| tool choice, first five together (1,351) | 90.1% | 94.1% | **96.6%** |
| word problems dev / v3 / v4 / v5 / v6 | 96.3 / 85.0 / 79.3 / 72.4 / 65.9% | 95.6 / 85.3 / 81.0 / 72.4 / 63.7% | 96.3 / 85.3 / 82.0 / 72.7 / 62.2% |
| reasoning (645) | 99.2% | 99.5% | 99.1% |
| word-problem gate test (288) | 91.7% | 91.3% | **92.0%** |

- Passed: every tool-choice set at least 90%, dev at least 90%, new verbs at least 85% (85.3%, close), reasoning at least 90%, gate test at least 90%.
- The timer fault is repaired (v17 set 80.5 to 96.8%). Word problems and reasoning move by a few questions either way: no real change.
- Phone file 508,447,872 bytes, exported graph = PC graph (100%). Uploaded to HF `toonist/AnuLM-Omni-400M`, `v24/`, commit fa19120.
- Not run: the OPPO, multi-step commands, and the last step (saved). The training launcher was edited during the run and stopped with an error after training
  had finished; the checkpoints are whole and the queue did the scoring.

Logs: logs/queue/v24.scores.txt, v24.export.txt, logs/agent_multistep/v24_r1.log.


## Sums with the numbers written as words (20 Dec 2026)

Found on the phone by the Mac side: "मेरे पास बारह आम थे, मैंने पाँच खा लिए, कितने बचे?" was answered "दस". Two causes: `CalcSteps.isWordProblem` counts digits
only, so the calculator steps never ran; and none of the 25,389 Hindi rows in the four word-problem and reasoning training sets has two number words and no digits.

Fix, without training: number words become digits before both (`anulm/inference/num_words.py`, app `NumWords.kt`, used in `Assistant.kt`; shared cases in
`tests/num_words.jsonl`). Only "how many / how much" questions with fewer than two digit numbers are changed.

| 14 phone-style questions (`mobile/eval/number_words.jsonl`, 7 with words, 7 the same with digits) | v17 | v23 | v24 |
|---|---|---|---|
| right before | not run | 9 | 8 |
| right after | 6 | **14** | 12 |

- 761 of 764 held-out sums, rewritten in words, come back exactly; the other 3 differ only in "10 बजे" for "दस बजे".
- v24 takes "maine 5 kha liye" (Hinglish) as 5 times 12, in both spellings; v23 does not. One question, but worth Hinglish "eaten / spent" rows in the next set.
- The phone's "यह मुझे नहीं पता" for the digit version was not reproduced on the PC: v23 and v24 get it right here, v17 multiplies.
- App unit tests: 325, none failed. Not tried on the OPPO. The school benchmark's scorer does not use the converter yet (it was in use).


## School maths, kindergarten to Class 5: the baseline (20 Dec 2026)

schoolbench_v1, development half, 450 questions, half English and half Hindi, without any book. Per cent right.

| | v17 | v23 | v24 |
|---|---|---|---|
| all (450) | 14.2 | 24.0 | 23.8 |
| questions that offer the answers to choose from (60) | 51.7 | 60.0 | 60.0 |
| the other questions (390) | 8.5 | 18.5 | 18.2 |
| kindergarten / Class 1 / Class 2 | 24.2 / 16.7 / 21.2 | 28.8 / 37.2 / 40.9 | 31.8 / 38.5 / 37.9 |
| Class 3 / Class 4 / Class 5 | 12.8 / 8.3 / 5.1 | 25.6 / 7.1 / 9.0 | 24.4 / 7.1 / 7.7 |

v23 and v24 are the same here: v24 had no new school material. v24 on the older tests: Class 6 (80) 7.5%, Classes 9-10 (50) 4.0%. v25 is the first version
with the reviewed school sets, so this is the line it has to beat. Logs: logs/tutor/v17_schoolbench.json, v23_, v24_.

## Book search and book answers (RAG), measured and fixed (20 Dec 2026)

160 questions over our five Class 6 packs (108 passages, own text, no NCERT), English, Hindi and Hinglish; 80 the books answer, 80 they do not.
Rules were chosen on the 60 "dev" questions only. Code: `edtech/packs/rag_eval/`. The app code gives the same passages (BookSearchTest).

| 80 questions the books answer | before | after |
|---|---|---|
| right passage first (recall@1) | 55 (69%) | **76 (95%)** |
| right passage in the first three (recall@3) | 69 (86%) | 78 (98%) |
| MRR, dev / test / final | 0.72 / 0.78 / 0.91 | 0.95 / 0.98 / 0.96 |
| the fact asked for is in the answer shown | 49 (61%) | **74 (93%)** |
| of those, told plainly and not as "nearest" | 49 | 68 |
| wrong text told plainly | 22 | 3 |

| 73 questions the books do not answer (7 more are answered by the answer bank, left out) | before | after |
|---|---|---|
| marked "not a direct answer", or nothing shown | 30 (41%) | **58 (79%)** |

Answer found, before -> after: dev 19 -> 27 of 30, test 17 -> 28 of 30, final 13 -> 19 of 20.

What changed in the app: Hinglish questions are turned into Devanagari before the search (`Hinglish.kt`); all books are ranked together, not one by
one; three sentences instead of two; a bank answer met by meaning needs cosine 0.80, not 0.70; a weaker passage is introduced with "I could not find
a direct answer in the book. The nearest thing it says is:" (cosine 0.50, or the word rule with 0.35, counts as a direct answer).

**The model's reader does not work on these books.** With two passages, as the app asked it, the base model said "not found" for 79 of 80 questions the
passages answer; with one passage 69 of 80; v24 with one passage 71 of 80. Forbidding "not found" gives mostly wrong text. On 40 questions each of its
older tests: English (SQuAD) base 20% exact, F1 29%; v24 22%, F1 35%; Hindi (MLQA) base 10%, F1 21%; v24 8%, F1 13%. The app's book path now shows the book's own sentences and does not call the reader.
So faithfulness is by construction: the words are the book's or our answer bank's.

Limits: the answer check looks for the fact (a pattern per question, written and read by Claude, not a second judge or a teacher); the questions are
our own and few; the books are small; some Hinglish marker words were added after seeing missed questions; nothing here was run on a phone.
15 of the 73 uncovered questions are still answered as if the book said it ("how deep is the Pacific Ocean").
