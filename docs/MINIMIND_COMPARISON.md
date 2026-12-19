# MiniMind compared with AnuLM

19 Dec 2026. Review only: nothing in our plan or code was changed because of it. Read: MiniMind commit `6c774d8` (Apache-2.0),
its model file, dataset classes, pretraining script and English README. Not run: none of its models or training.

## Side by side

| | MiniMind | AnuLM |
|---|---|---|
| Purpose | teach how a small language model is built, in about 2 hours on one RTX 3090 (their figure) | an offline tutor and phone assistant in Hindi, English and Hinglish |
| Size | 64M dense; 198M mixture of experts with 64M active | 400M mixture of experts |
| Vocabulary | 6,400 | 32,768 (Hindi and English), 61,445 with speech and images |
| Pretraining data | 1.2 GB or 10 GB of JSONL text, Chinese first | 11.6 billion tokens of English, Hindi and Python |
| Attention | grouped queries, QK-norm, YaRN | the same, plus a latent-attention option and a sliding window |
| Expert balancing | an extra loss term | bias balancing, with no extra loss term |
| Experts on the GPU | one loop over the experts | the same loop, a dense path and a grouped path |
| Inputs | text (speech and vision are separate projects) | text, speech and images in one model |
| Training after pretraining | chat, LoRA, DPO, PPO, GRPO, distillation, tool use by reinforcement learning | chat, LoRA task mix, DPO trial, calculator steps, distilled tool use |
| Data format | JSONL: `text`, or `conversations` | JSONL: `text`, or `messages`, with source, licence, language, class, subject and split on every row |
| Several GPUs | yes | no, one GPU |
| Runs on a phone | not in this repository | yes, ExecuTorch |
| Code | about 4,100 lines of scripts | far larger: app, speech, vision, tests |

## What they do better

1. **Easy to start.** One short script per stage, all with the same shape. A newcomer can read it in a day.
2. **The chat template lives in the tokenizer**, so any Hugging Face tool formats a conversation the same way. Ours is in Python code.
3. **Spare special tokens** were reserved in the vocabulary, so tool and thinking marks can be added later without growing the model.
4. **Multi-turn rows with tools** in the same format as ordinary chat. Our trainers read one question and one answer per row.
5. **Several GPUs**, and converters for llama.cpp, vLLM and Ollama.
6. **They state the error bars** of their benchmark table and say which differences are too small to mean anything.

## What we do better

1. **Data record.** Source and licence on every row, duplicates removed, training rows that are in a test removed, one command to rebuild.
2. **Checks.** More than 500 tests, including that cached and uncached decoding give the same tokens. Their repository has no test folder.
3. **Expert routing.** Choices are made in full precision and balancing does not disturb the language loss.
4. **No lost text.** They cut each pretraining document at a fixed length and pad the rest; we pack everything end to end.
5. **Safe loading.** A downloaded checkpoint cannot run code.
6. Hindi, speech, images and a phone app.

Their small-model scores are not comparable with ours: the benchmarks, languages and sizes differ.

## What I suggest, for Pawan to decide

| | Why | Work |
|---|---|---|
| Put our chat template in the released tokenizer | others can use the model without our code | small |
| Let the trainers read multi-turn `messages` | the tutor needs follow-up questions; the new data format already allows it | medium, before the combined training run |
| Reserve spare special tokens | only possible at the next pretraining from scratch | small, then |
| Add several-GPU training | needed only if we rent a machine with more than one GPU | medium, only then |
| Not now: PPO and GRPO | our present maths fault is missing wordings in the data, which is cheaper to fix with data | large |

No MiniMind code or data has been copied. If any is used later, its Apache-2.0 notice goes into `NOTICE`.
