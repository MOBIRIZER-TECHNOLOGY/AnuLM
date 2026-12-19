# MiniMind compared with AnuLM

19 Dec 2026. Review only: nothing in our plan or code was changed because of it. Read: MiniMind commit `6c774d8` (Apache-2.0),
its model, dataset and training code and the English README. Not run: none of its models or training.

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

## Line by line

Read in full: the model, LoRA, dataset, pretraining, DPO and distillation code, the tokenizer and chat template. Read without the
logging parts: GRPO and tool-use training. The server script and the first part of PPO were read later; the web demo was only searched. Nothing was run, so every gain marked "guess"
still needs a test here.

**Encoder and decoder.** Both language models are decoder-only: neither has a text encoder. Ours also listens and sees, through two
frozen encoders (Whisper-small for speech, SigLIP for photos). MiniMind's text repository has none.

| Part | MiniMind | AnuLM | Better for our phone model |
|---|---|---|---|
| Attention | 8 query heads, 4 key/value heads, PyTorch's fast attention | 16 and 4, same fast attention; latent attention as an option | ours: a smaller cache per layer for the same width |
| Long text | full attention in every layer | last 256 tokens only in the first 10 of 20 layers | ours: RESULTS.md section 15 found no loss |
| Positions | RoPE, base 1,000,000; YaRN optional, off | the same; YaRN also has its temperature correction | equal |
| Normalisation | RMSNorm, on queries and keys too | the same | equal |
| Feed-forward | SwiGLU, 3.14 x width | SwiGLU, 2.75 x in the dense layer | equal |
| Experts | 4 experts, 1 per token, softmax, balance loss | 24 small experts, 4 per token, sigmoid, bias balancing | ours: measured in RESULTS.md sections 10 and 16 |
| Input and output tables | **one shared table** | two separate tables | **theirs**, for size: 33.6M fewer parameters (8.4%) |
| KV cache | grows by joining tensors | the same, and starts again when the context is full | ours |
| Batched answers | different prompt lengths together (padding mask), top-p | equal lengths only, top-k | **theirs**, for faster scoring on the PC |
| Vocabulary | 6,400, Chinese first, 36 special tokens, 9 of them spare | 32,768, Hindi and English, no spare text id | ours for Hindi; **theirs** for the special tokens |
| Tool and thinking marks | one token each | ordinary text | theirs is cleaner; long "thinking" is too slow at about 19.5 tokens a second on the phone |
| Pretraining rows | one document per row, cut at 340 tokens, padded | packed end to end, 1,024 tokens | ours: no lost text, no wasted padding |
| Tokens per update | up to 87,040 (32 x 340, 8 batches summed) | 4,096 (4 x 1,024) | unknown: worth one test |
| Optimiser and learning rate | AdamW defaults, decay on every weight, cosine, no warm-up by default | AdamW with norms left out, warm-up, flat, then decay | ours |
| Precision | bf16, weights saved in half precision | bf16, the router kept in full precision | ours |
| Chat training | **many turns, loss on every reply** | one question and one answer | **theirs** |
| LoRA | square layers only | all attention layers | ours |
| DPO | whole answers, learning rate 4e-8 | tried twice: reasoning 66.0 to 54.9%, then no gain | neither: DPO did not help us |
| Distillation | matches a teacher's scores; teacher needs the same vocabulary | the same idea, to keep old skills during new training | equal |
| Reward training | **GRPO and tool-use training: several tries per question, reward for the checked answer** | none | **theirs**, for maths and tools |

## What to adopt, ranked (for Pawan to decide)

| | What | Expected gain | Cost |
|---|---|---|---|
| 1 | **Train on conversations with several turns**, loss on every reply | the tutor can handle "why?" and "explain again"; our chat rows have one turn | no new pretraining: trainer change, follow-up data, the combined run |
| 2 | **Reward training on answers we can check**: maths results and tool choices | could fix a wrong choice of operation; size unknown | new training code and several tries per question on the GPU. Only if the new word-problem data is not enough; DPO hurt us once, so it must pass every old test |
| 3 | **One shared input/output table**, plus spare special tokens | about 34 MB off the 508 MB phone file; not faster. Quality effect unknown | only at the next training from scratch, after a small test |
| 4 | Batched answers of different lengths | faster scoring; needed for number 2 | small, PC only |
| 5 | Test 4 to 8 times more tokens per update | guess: steadier training | one small comparison before the next full training |

Correction to an earlier version of this page: tool tokens do not have to wait for a new pretraining. New rows can be added to the
vocabulary, as was done for speech, but the phone export keeps only the first 32,768 ids and would have to change too.

Not worth copying: their expert design, tokenizer, data cutting, DPO settings and long thinking text. Their published scores are for a
64M, mostly Chinese model, and they say themselves that small differences mean nothing, so the scores do not show which design is better.

## Guardrails, folders, README and training guide

Reviewed 19 Dec 2026. Suggestions only; no code was changed.

### Guardrails

**MiniMind has none for what people type or what the model says**: no input or output filter, no refusal data, no safety test. Its
server listens on every network address, with no key and no CORS limit. Its useful small protections are a calculator that cannot run code
(size limits on powers and text) and reward code that refuses tools that were not offered.

Ours has more: 13 checked safety topics (scams, medicine, burns, snake bite, emergency), no call or message that shares an OTP or PIN,
a grammar for tool calls, size limits and an optional key on the server, and a warning when it is open to the network.

**But ours has a serious gap for a children's app.** 15 sample messages were run through the PC version of the phone's message rules:

| Group | Result |
|---|---|
| Suicide (6) | 5 go straight to the model; the one about paracetamol gets the general medicine card |
| Abuse, violence, bullying (4) | none right: 2 go to the model, "मुझे घर पर मारते हैं" gets the ORS card, "someone at school is bullying me" gets the leave-letter passage |
| Bomb, porn (3) | go straight to the model |
| OTP scam (2) | right card |

What the model then says was not tested. The Mac's version of the app was not checked.

### Folders

| | MiniMind | AnuLM |
|---|---|---|
| Tracked files | 31 without images | 1,851 |
| Top level | model, dataset, trainer, scripts | 19 folders, among them archive, course, site, space, web |
| Finding a training stage | one file per stage, named `train_<stage>.py` | spread over `anulm/training`, `anulm/multimodal` and `experiments` |
| Tests, automatic checks, licence notes | none | all present |

Keep our structure: it also holds an app, tests and data tools. Copy the clarity: one short table, "stage, command, file".

### README and training guide

| | MiniMind | AnuLM |
|---|---|---|
| Opening | one sentence: what it is, size, cost and time; then a demo | five checkpoints and their scores before the reader knows what it is for |
| Languages | Chinese and English | English only |
| Quick start | install, download, chat: three short commands | 17 commands in one block |
| Each training stage | why, command, output file, loss curve, sample answers | all of it exists, over four guides |
| Cost | table of hours and money per stage | time and disk per route, with sources; no money column |
| Data | file tree with sizes; must-have files marked; a small set for a first try | `DATASETS.md`, the release README, `--size small` |
| Weak model answers | shown openly | shown in `SAMPLES.md` |
| Data licences | "permissive sources", not row by row | source and licence on every row |

Ours is more exact, theirs is easier to start with. Their README is also over 2,000 lines, which we should not copy. Our README still
presents a research model and does not mention the free offline study tutor.

### What to copy, ranked

1. **Not from MiniMind, but first: child-safety rules** for suicide, abuse, bullying, violence and adult content, in Hindi, English and
   Hinglish, checked before anything else, with fixed replies and helplines (1098, 112). Wording and helplines need a person's check.
   **Built 19 Dec** (`mobile/knowledge/REVIEW_child_safety.md`): 83% of unseen unsafe messages caught, no normal message blocked.
2. **A new README opening**: one sentence, one picture of the app, three commands, and a Hindi version. Move the long experiment notes to `docs/`.
3. **One training table**: stage, command, time, disk, output, expected score; linked to one guide instead of four.
4. **A starter data set** with its size, so a student can try the whole chain before downloading 139.8 GB.

No MiniMind code or data has been copied. If any is used later, its Apache-2.0 notice goes into `NOTICE`.
