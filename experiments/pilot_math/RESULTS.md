# 400M math pilot, 2026-12-14

`run_pilot.sh`: `ckpt_base_v2.pt` re-warmed for 73,000 steps (0.3B tokens, 9.0 h on the RTX 5070 Ti)
on the `data/pilot_math` mix (28% math: FineMath-4+, GSM8K train ×3, worked steps; 72% general
re-encoded from data/v2) with the digit tokenizer `data/multi32k_digits.json`. Then `after_pilot.sh`:
the same chat SFT (`chat_train_v6`, 2 epochs) on the pilot and on `ckpt_base_v2.pt` as the control,
the 144-item reasoning test and the free-form GSM8K test on both. Only the pilot differs.

## Pretraining

| step | val loss | bits/byte |
|---|---|---|
| 5,000 | 3.586 | 0.973 |
| 25,000 | 3.430 | 0.931 |
| 40,000 | 3.326 | 0.902 |
| 55,000 | 3.213 | 0.872 |
| 73,000 | 3.084 | 0.837 |

Loss on the math-heavy held-out set fell at every eval. Chat-SFT answer losses (pilot 3.229 → 3.093,
control 3.458 → 3.257) are not comparable: the digit tokenizer changes the token count of every number.

## Results (`logs/reasoning/after_pilot.log`, `after_pilot_resume2.log`)

| | control: base v2 + chat SFT | pilot + chat SFT |
|---|---|---|
| reasoning test, script | 9.7% | 9.0% |
| reasoning test, judge qwen3:30b-a3b | 9.7% | **13.9%** |
| multiply (24) | 0% | **17%** |
| compare (24), judge | 42% | 46% |
| money, clock (48) | 0–4% | 0–4% |
| GSM8K test, 1,319 | 1.2% (16) | **2.4% (31)** |
| GSM8K replies with an arithmetic expression | 31 | **300** |
| GSM8K replies with "=" | 7 | 309 |
| reasoning replies with a 12+ digit run | 0 | 2 |
| reasoning replies drifting into film/Wikipedia text | 1 | 9 |

Reference: agent v3 (the phone line) scores 7.6% on the reasoning test.

## Reading

- The pilot learned to **set up** arithmetic: "5 x 12 mangoes = 60", "350 - 105 - 40 = 175" (wrong
  result, right setup), and an expression in 300 of 1,319 GSM8K replies against 31. The control
  restates the question or invents a number.
- It does not yet **compute** reliably: multi-step money and clock questions stay at 0–4%, GSM8K
  doubles from a very low base. 0.3B tokens with 28% math is a pilot's dose; the 1B decay would see
  several times more.
- Two new failure modes from the pilot mix: a 2,000-digit run of zeros (the digit tokenizer makes
  long numbers cheap to continue; a repetition penalty on digit tokens or a cap in decoding would
  stop it) and drift into Wikipedia-style film text on 9 items (the general slice is 72% of the mix,
  and FineMath pages carry boilerplate). Both are decoding or mix fixes, not reasons to drop the idea.
- The judge and the script disagree most on the pilot's compare and weekday items, where the pilot
  writes the right word inside a longer sentence that the script's final-answer rule misses.

## Decision for the 1B recipe

Worth carrying into the 1B decay phase: the digit tokenizer and a math slice of this kind, with (1)
a smaller general share or a cleaner one, (2) worked-solution data that ends with a final answer
line so the model learns to stop, and (3) GSM8K-Hi or another Hindi set once licensed data is
chosen (see `data/pilot_math/raw/DOWNLOADS.md`). Not worth shipping the 400M pilot to the phone on
its own: 13.9% is not a usable calculator, and the rule-based calculator in the agent already covers
"what is 15% of 200".
