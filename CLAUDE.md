# AnuLM — notes for Claude Code

AnuLM-Omni is a ~400M sparse mixture-of-experts model trained from scratch on one GPU, with speech
(Whisper-small encoder) and vision (SigLIP) inputs, shipped as an offline Android app. The current
direction: an **offline, free, multimodal study tutor for CBSE and Bihar Board class 9-10 maths and
science**, built on the OPPO phone first.

Reply to the owner in plain English. Start reports with what ran and the numbers, then the rest.

## Hard rules

- **Push only to the backup branch** (`backup/*`, now `backup/edtech-2026-12-15` on origin), never
  main or master. The GitHub repo is **public**: scan for keys, tokens and .env files before every
  push. Commit often, locally.
- **Spend no money.** No paid API, no cloud runs, no cloud models: local models only. No big
  downloads (model files, datasets) without asking first.
- `data/` and checkpoints (`*.pt`, `*.pte`) never go in git and are never deleted by an agent.
- **Never train or select on an eval or test set**: `data/omni/multistep_test.jsonl`,
  `multistep_reworded_test.jsonl`, `multistep_reworded_fresh_s41.jsonl`, `multiquery_eval_*.jsonl`,
  `*_test.jsonl`, `experiments/reasoning/reasoning_set.jsonl`, `data/edtech/eval_private/`,
  `mobile/eval/*.jsonl`, `golden/`. Validation / held-out files are for `--held` only.
- No GPU eval while a training run holds the GPU (`logs/agent_multistep/TRAINING.lock`,
  `mobile/agent/distill/gpu_guard.py`). Never stop or touch another session's training.
- `site/` is local only; never deploy it. Memory-feature data stays on the phone.
- On the OPPO: never tap Allow, never enter a PIN or password, never press call/SMS/email/alarm
  hand-off buttons.

`.claude/hooks/guard.py` enforces the push, delete, secret and eval-set rules on every Bash /
PowerShell command (dry run: `python -X utf8 .claude/hooks/guard.py --selftest`).

## Licences (study tutor)

- NCERT, Bihar Board and UP Board books are **all rights reserved**: do not train on their text or
  show it in the app until there is a licence.
- Allowed: DIKSHA CC BY items, CBSE sample papers (with credit), IIT Bombay Hindi maths (CC0), GSM8K,
  Aya, Hindi Wikipedia, and board-style questions we write ourselves.
- Every source is in `edtech/licences.json` (train / show / eval_only flags, plus an avoid list).
  Every tutor training row carries `src`. Check rows with
  `python -m anulm.data.licences check <file.jsonl>`; it also refuses private-eval questions
  (hashes in `edtech/eval_private_keys.txt`; the eval itself is in `data/edtech/eval_private/`, not in git).

## Clean, retrainable datasets

Every dataset is built by a script in the repo from sources listed in the manifest, so the model can
be retrained from scratch. Before using a new set: review it yourself (sample rows, wrong answers,
duplicates, language mix), check it against every eval set (exact and near duplicates, shared
8-word runs), write a short `REVIEW_*.md` next to the builder, commit the builder and the review.
The data itself stays in `data/`.

## Repo map

| Path | What |
|---|---|
| `anulm/` | the package: `model.py`, `training/`, `multimodal/omni_train.py` (task-mix trainer), `inference/` (api, `calc_steps.py`), `data/` (fetchers, `licences.py`), `eval/` |
| `mobile/agent/` | phone planner `agent.py` (must match `Agent.kt`), command sets, `distill/` (trace builders, `eval_multistep.py`, `eval_multiquery.py`, `compare_to_baseline.py`, `gpu_guard.py`) |
| `mobile/android/` | the app (Kotlin, `app/src/main/java/ai/anulm/mobile/`): Assistant, Agent, Vad/LiveVoice, Ocr/PageText, CopyCheck, ReadAloud, Anim; JVM tests in `app/src/test` |
| `mobile/speech/export_omni.py` | export a checkpoint (+ adapter) to the phone's `.pte` |
| `mobile/eval/check_all.py` | every PC + phone check in one report |
| `experiments/` | training launchers (`run_agent_multistep.sh <mode>`), `reasoning/` (calculator-step data and eval) |
| `edtech/` | licence manifest, private-eval hashes |
| `tests/` | Python tests (pytest) |
| `docs/` | `PROJECT_MAP.md`, `ARCHITECTURE.md`, `DATASETS.md`, `RESULTS.md`, `OVERNIGHT_LOG.md` (work log) |
| `data/` (ignored) | corpora and built sets; `data/omni` links to `C:/workspace/AnuLM/data/omni` |
| `ckpt_*.pt` (ignored) | checkpoints; base `ckpt_omni_tools.pt`, adapters `ckpt_agent_multistep_vN.pt` |

## Commands (Windows; Git Bash unless noted)

Python: `P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe` (run with `-X utf8`).

- **Train an adapter**: `bash experiments/run_agent_multistep.sh <mode>` (modes v3…v11 inside; add a
  new mode for a new run, never edit an old one). Writes `ckpt_agent_multistep_<mode>.pt` and holds
  `TRAINING.lock`. Long: run it in the background and log to `logs/agent_multistep/<mode>.log`.
- **Score an adapter** (after training, GPU free):
  - multi-step: `$P -X utf8 mobile/agent/distill/eval_multistep.py --ckpt <ckpt> [--test data/omni/multistep_reworded_fresh_s41.jsonl] --out <json>`
  - multi-query: `$P -X utf8 -P mobile/agent/distill/eval_multiquery.py --ckpt <ckpt> --cache <json> [--sets data/omni/multiquery_eval_fresh_1215.jsonl] --out <prefix>`
  - reasoning: `$P -X utf8 experiments/reasoning/run_eval.py answer --model anulm:<ckpt> --calc --out <jsonl>`, then `run_eval.py report <jsonl>`
  - against the baseline: `mobile/agent/distill/compare_to_baseline.py`
- **Python tests**: `C:/Users/mobirizer/.venvs/train/Scripts/python.exe -m pytest -q tests`
- **Planner golden plans**: `$P -X utf8 mobile/agent/agent.py` (regenerates), then
  `$P -X utf8 mobile/eval/check_all.py --only plans`
- **Android tests** (PowerShell, in `mobile\android`):
  `$env:JAVA_HOME='C:\Users\mobirizer\Android\jdk17'`;
  `$env:JAVA_TOOL_OPTIONS='-Djdk.net.unixdomain.tmpdir=C:\Users\mobirizer\Android\tmp -Djava.io.tmpdir=C:\Users\mobirizer\Android\tmp'`;
  `cmd /c ".\gradlew.bat assembleDebug testDebugUnitTest --console=plain -q 2>&1"`.
  Results: `app\build\test-results\testDebugUnitTest\*.xml`.
- **Export for the phone**: `ANULM_EXPORT_SRC=ckpt_omni_tools.pt <et151 venv python> mobile/speech/export_omni.py --adapter <ckpt> --out mobile/out/anulm_omni_onefile_<v>.pte`, then the same with `--parity`.
- **Phone**: adb is `C:/Users/mobirizer/Android/Sdk/platform-tools/adb.exe`; set `MSYS_NO_PATHCONV=1`.
  OPPO `ANDROID_SERIAL=TSUKZTW8MR6LOV7P`, emulator `emulator-5554`. Model files live in
  `/sdcard/Android/data/ai.anulm.mobile/files/` (`anulm.pte` + `anulm.json`; keep the previous one as
  `anulm.v<N>.pte`). Phone checks: `$P -X utf8 mobile/eval/check_all.py --only plans,agent,answers,model_tools,speech,photos`.

Subagents: `.claude/agents/` (eval-runner, data-reviewer, android-tester, anulm-tester).
Skills: `.claude/skills/` (build-dataset, run-eval, phone-install, anulm-test).
