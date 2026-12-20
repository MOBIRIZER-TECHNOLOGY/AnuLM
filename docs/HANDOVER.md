# Handover: model, SDK and data (20 Dec 2026, 5 pm)

For a person or another AI assistant who continues this work on the training PC. The app's screens and the APK are the Mac side (AnuLMMobile repo, `MAC_TODO.md`).

- **Work folder:** `C:\workspace\AnuLM-clean`. **Branch pushed to:** `backup/edtech-2026-12-15` of MOBIRIZER-TECHNOLOGY/AnuLM (public).
- **Read first:** `CLAUDE.md` (rules, commands, map), `docs/UNATTENDED_TRAINING.md` (the queue), `docs/RESULTS.md` (every score), `docs/TODO.md` (everything open).

## Rules that must not be broken

1. Never train on, or choose a model by, the test sets: the list is in `CLAUDE.md`. `python -m anulm.data.licences check <file.jsonl>` refuses private test questions and unlicensed sources.
2. NCERT, Bihar Board and UP Board text is never trained on, shown, or uploaded. It is for checking facts only.
3. Push only to the `backup/` branch (and `pc/sdk-model` in AnuLMMobile), never main. Both are public: look for keys and personal data first.
4. No paid services. Nothing in `data/` and no checkpoint is deleted or put in git. One GPU job at a time.
5. Uploads: a model goes to Hugging Face `toonist/AnuLM-Omni-400M`, in its own `v<N>/` folder, only if it reaches every pass mark and no tool-choice set is lower than in the newest public version. The queue does this by itself (`experiments/queue/release.py`, approved by Pawan on 20 December 2026). It sends only the phone model, its settings and a card of scores: never a checkpoint, data, or anything trained on NCERT text, and it runs no git push. Anything else needs Pawan's yes.

## State of each version

| version | state | in short |
|---|---|---|
| v17 | the app downloads this one | word problems 38.9%, tool choice 66.5% |
| v23 | on Hugging Face, for testers | word problems 91.3%, tool choice 94.1%; takes timers as reminders |
| **v24** | **on Hugging Face, every mark reached; use this** | word problems 92.0%, tool choice 96.6%; not yet tried on the OPPO |
| v25 | training | v24 + 13,812 reviewed school rows, 8,000 steps |
| v26 | in the queue | v25 + 8,000 slower steps with more hard stories |
| v27 | in the queue | one clean run from the base model on the same data, 32,000 steps |
| v28 | in the queue | v27 + 16,000 slower steps with more hard stories |

## What the GPU does until 22 December

Estimates from v25's first 2,275 steps (3.5 seconds a step, checks included). Using the PC for other heavy work can double them.

| about | job |
|---|---|
| until about 21 Dec 2 am | v25: train, then score, export and school tests 1.5 h, then publish if it passes |
| until about 21 Dec 11 am | v26: the same (train about 8 h) |
| until about 22 Dec 8 pm | v27: train about 31 h, then 1.5 h of tests |
| until about 23 Dec 1 pm | v28: train about 16 h, then 1.5 h of tests |

- **Start or resume:** double-click `RESUME_TRAINING.bat` (Desktop). **It does not start by itself after a Windows restart.**
- **Check:** `python -X utf8 tools/train_queue.py status`. **All scores in one table:** `logs/queue/SUMMARY.md`, renewed after each round.
- **Stop:** close its window, or `python -X utf8 tools/train_queue.py stop`.
- **Run the tests by hand:** `bash experiments/queue/score.sh v25`, then the school-test lines in `experiments/queue/jobs.json`.
- Files per round: `ckpt_agent_multistep_v25.pt` (best), `_final.pt` (last step), `.last` (to resume), phone file `mobile/out/anulm_omni_onefile_v25.pte`.
- About 6 GB of disk per round; the queue waits below 12 GB free. There were 56 GB on 20 December.

## Where the data is

| folder | what |
|---|---|
| `data/` | everything used for training and testing (not in git) |
| `data/edtech/eval_private/` | private school tests: never publish, never train on |
| `C:\workspace\AnuLM-data` | the clean public sets, one format (HF dataset `toonist/AnuLM-data`) |
| `C:\workspace\AnuLM-raw\school` | 18 open school sets, raw, **not cleaned or reviewed** (`edtech/raw_school_manifest.json`) |
| `datasets/registry.json`, `edtech/licences.json` | every set and source with its licence |
| `C:\workspace\AnuLM\data\models\asr_compare` | speech models compared on 20 December |

## Next, in this order

1. Read `logs/queue/uploads.log` (what was published, what was kept and why) and `logs/queue/SUMMARY.md`. For each published version add a row to `MODEL_VERSIONS.md`. Publishing does not mean better at school questions: choose the version for the app from the school tests. To stop automatic uploads, create the file `logs/queue/NO_UPLOAD`.
2. App: take `NumWords.kt` and the change in `Assistant.kt` (sums with numbers as words), and the calculator fixes of commit e4c3fdd. Then try v24 on the OPPO.
3. Speech: IndicConformer Hindi makes 13.3% word errors against 21.4% for today's model. Measure its speed and memory on the OPPO before switching (`docs/SPEECH_IMAGE_OPTIONS.md`).
4. Clean and review the raw school sets. TaleemSquare (27,094 maths questions with worked answers, CC BY) comes first; check where the ROPES passages come from before using them. Steps: skill `.claude/skills/build-dataset`, then a `REVIEW_*.md`.
5. Add Hinglish "ate / spent / gave away" sums to training: v24 reads "maine 5 kha liye" as 5 times 12.
6. v29: the cleaned school sets on top of the best version. Add it as `docs/UNATTENDED_TRAINING.md` says.
7. Test sets: Hindi half of the Class 6 to 10 maths test to be read through; then science, social science, English and Hindi.

## Known problems

- Without the book packs the model does not know school subjects: v24 has 7.5% on Class 6 and 4.0% on Classes 9-10. In maths for kindergarten to Class 5, v17 has 14.2%, v23 24.0% and v24 23.8%.
- The hardest word-problem stories are at 62 to 73%.
- The school-test scorer does not use the number-word converter yet. If it is added, score all versions again.
- AksharSTT cannot start on Windows: its engine file is missing on its maker's site.
- Windows Application Control sometimes refuses the speech library `sherpa_onnx`, and later allows it.
- A PC restart in the middle of training has only been tested by killing the programs, not with a real restart.

## Waiting for Pawan

What is already approved, and what is not, is in the Approvals section at the top of `docs/TODO.md` (AnuLM repo). Look there before asking.

Multi-turn chat training data; starting the training by itself at Windows login; teacher checks of the Hindi, English and school tests; the child-safety cards. The full list is in `docs/TODO.md`.
