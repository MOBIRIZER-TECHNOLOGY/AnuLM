# AnuLM

> **Resume training on the training PC (after a restart, or any time):**
> 1. Double-click **`RESUME_TRAINING.bat`** (on the Desktop, also in this folder).
> 2. Leave its window open. It shows what is done and goes on from the last saved point.
>
> No AI assistant is needed. A version that passes every check is published on Hugging Face by itself; the others stay on the PC. Status, stopping and adding a job: [docs/UNATTENDED_TRAINING.md](docs/UNATTENDED_TRAINING.md). Continuing the work: [docs/HANDOVER.md](docs/HANDOVER.md).

**AnuLM (अणु, "atom") is a small AI model for Hindi and English, trained from scratch on one home graphics card, and the free study tutor built on it that runs on an Android phone without internet.**

[हिन्दी में पढ़ें](README.hi.md) · [Train it yourself](docs/TRAINING.md) · [The app](https://github.com/MOBIRIZER-TECHNOLOGY/AnuLMMobile) · [Models](https://huggingface.co/toonist) · [Data](https://huggingface.co/datasets/toonist/AnuLM-data) · [![tests](https://github.com/MOBIRIZER-TECHNOLOGY/AnuLM/actions/workflows/tests.yml/badge.svg)](https://github.com/MOBIRIZER-TECHNOLOGY/AnuLM/actions/workflows/tests.yml)

| Home | Learn in small steps | Check a written page | Watch how it works |
|---|---|---|---|
| ![Home screen of the study app in Hindi, Class 6](docs/media/app_home.png) | ![A lesson step on angles with a question and a star](docs/media/app_learn.png) | ![A handwritten answer sheet marked 5 out of 7](docs/media/app_check.png) | ![An animation of two magnets attracting](docs/media/app_animation.png) |

## Try it

```bash
git clone https://github.com/MOBIRIZER-TECHNOLOGY/AnuLM && cd AnuLM
pip install -r requirements.txt huggingface_hub tokenizers
python -m anulm serve --ckpt toonist/AnuLM-Omni-400M
```

The last command downloads the model (about 1 GB, once); then open http://127.0.0.1:8000. It also runs without a graphics card.
With an NVIDIA card, install the CUDA build of torch first ([how](docs/TRAINING.md#1-set-up)).
If something is missing, `python -m anulm quickstart` checks the machine and prints the fix.

Nothing to install: [run the demo in Colab](https://colab.research.google.com/github/MOBIRIZER-TECHNOLOGY/AnuLM/blob/main/demo_colab.ipynb).

## What it can do

- **Chat and answer from a passage** in Hindi and English.
- **Listen** to English and Hindi, and **look** at a photo, through two borrowed encoders (Whisper-small and SigLIP).
- **Use tools on the phone:** alarms, reminders, notes, a calculator.
- **Teach, in the app:** lessons, practice, page checking and read-aloud for Class 6 today; Classes 1 to 10 are being written.

### What it gets wrong

It is a small model: 456 million parameters, 232 million of them at work on each word. It writes fluently and is often wrong. These are real answers from this model (question mode, temperature 0):

| Question | Answer | |
|---|---|---|
| What is the capital of India? | The capital of India is New Delhi. | right |
| What is photosynthesis? | Photosynthesis is the process by which plants use sunlight to produce energy and carbon dioxide (CO2) from their own sources. | half wrong: plants take in carbon dioxide |
| Why do we see lightning before we hear thunder? | The lightning is a natural phenomenon that occurs when light from the sun travels through the atmosphere. … | wrong |

So the app answers from checked lessons first and marks the model's own words as a guess. Open problems, with numbers:

- **Word problems:** the current phone model picks the right sum for only 44% of our test stories. The pass mark is 90%.
- **Child safety:** the fixed help cards catch 83% of new unsafe messages (suicide, abuse, bullying). An expert has not yet checked their wording.

## Train it yourself

One guide, [docs/TRAINING.md](docs/TRAINING.md), takes you from an empty PC to the phone file. Measured on one RTX 5070 Ti (16 GB):

| Stage | Time | Score to expect |
|---|---|---|
| Toy model: `python -m anulm quickstart --train` | 30 seconds | validation loss about 1.85 |
| 1. Pretrain on 7.8 billion tokens (pieces of words) | 7.1 days | validation loss 3.35 |
| 2. Chat | 13 minutes | held-out loss 3.44 → 3.14 |
| 3. Speech, photos, reading, intents | 7.2 hours | English word errors 7.9%, Hindi 41.6% |
| 4. Phone tools | 4.7 hours | right tool 80.8% |
| 5. Tool choice, reasoning, tutoring | 4.2 hours | tool choice 93.6%, calculator steps 99.1% |

Already have a base model? Download ours and start at stage 2: about 16 hours instead of 8 days.

## Models

| Model | Licence |
|---|---|
| **[AnuLM-Omni-400M](https://huggingface.co/toonist/AnuLM-Omni-400M)**: chat, reading, speech, photos; the phone files are in its `v17/` folder | CC BY-SA 4.0 |
| [AnuLM-Base-v2-400M](https://huggingface.co/toonist/AnuLM-Base-v2-400M): the pretrained base to build on | CC BY-SA 4.0 |
| [AnuLM-Base-400M](https://huggingface.co/toonist/AnuLM-Base-400M), [AnuLM-Base-2K-400M](https://huggingface.co/toonist/AnuLM-Base-2K-400M): earlier bases | CC BY-SA 4.0 |
| [AnuLM-Hindi-QA-400M](https://huggingface.co/toonist/AnuLM-Hindi-QA-400M): short answers in Hindi and English | CC BY-SA 4.0 |
| [AnuLM-Coder-400M](https://huggingface.co/toonist/AnuLM-Coder-400M): small Python functions (MBPP 12.5%) | CC BY-NC-SA 4.0, not for commercial use |
| [AnuLM-Translate-400M](https://huggingface.co/toonist/AnuLM-Translate-400M): English ↔ Hindi (chrF 41.5 / 43.4) | CC BY-NC 4.0, not for commercial use |

To load one with `transformers`, see [Research notes](docs/RESEARCH_NOTES.md). Keep it in float32: 16-bit breaks its output there.

## Find your way

| I want to | Read |
|---|---|
| train or rebuild the model | [docs/TRAINING.md](docs/TRAINING.md) |
| work on the phone app | [AnuLMMobile](https://github.com/MOBIRIZER-TECHNOLOGY/AnuLMMobile), [mobile/README.md](mobile/README.md) |
| understand the model | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) |
| see every experiment and number | [docs/RESULTS.md](docs/RESULTS.md), [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) |
| read unedited model answers | [docs/SAMPLES.md](docs/SAMPLES.md) |
| know where the data comes from | [docs/DATASETS.md](docs/DATASETS.md), [datasets/registry.json](datasets/registry.json) |
| call it from my own program | [docs/API.md](docs/API.md) |
| know how speech works | [docs/SPEECH.md](docs/SPEECH.md) |
| check that the code works | [docs/VERIFICATION.md](docs/VERIFICATION.md), [docs/DEVELOPING.md](docs/DEVELOPING.md) |
| help | [docs/TODO.md](docs/TODO.md), [CONTRIBUTING.md](CONTRIBUTING.md) |

## Licence

The code is MIT. Each model carries the licence of its training data, listed above and in [NOTICE](NOTICE); read that file before commercial use.
The text of NCERT and state board books is not in the data, the app or this repository.
To cite the project, use [CITATION.cff](CITATION.cff). Independent project, not affiliated with any company or government body.
