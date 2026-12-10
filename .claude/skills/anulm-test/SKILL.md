---
name: anulm-test
description: Test AnuLM-Omni and the Android app end to end - planner golden sets, JVM unit tests, the phone's agent replay, smoke questions, speech (WER, silence), photos (incl. 50 MP), and the OpenAI-compatible API with tool calls. Use when asked to check, test or verify the model, the app or the API, after changing mobile/ or anulm/inference/, or before a commit or demo.
---

# Testing AnuLM (model, app, API)

Everything runs through one script, `mobile/eval/check_all.py`, which prints a table and writes a report
to `mobile/eval/out/check_<time>.md` (+ `.json`). Exit code 1 means a suite failed.

## Run

Use the Python that has pyarrow/torch for the PC side (Windows: `python -X utf8`; `-I` breaks UTF-8 output).

| Goal | Command | Time |
|---|---|---|
| Quick, after a small change | `python -X utf8 mobile/eval/check_all.py --only unit,answers` | ~1 min |
| After changing the planner (agent.py / Agent.kt / Spoken.kt) | `--only plans,unit,agent` | ~10 min |
| After changing speech or photo code | `--install --only speech,photos` | ~5 min |
| Before a commit or a demo | `--install` (all phone + PC suites) | ~20 min |
| The API | start it (below), then `--only api --api http://127.0.0.1:8000` | ~2 min |

`--install` builds the debug app and installs it on the phone first. Without it the suites test what
is already installed.

Suites: `plans` (PC planner on the 5 golden sets, and drift from the app's golden file), `unit`
(gradle JVM tests), `agent` (phone replays the golden plans with its own model), `answers`
(`mobile/eval/smoke.jsonl` through the same routing as the chat screen), `speech` (50 demo clips:
WER limits; silence and hiss must give no text), `photos` (22 demo photos + a 50 MP photo: no errors,
time limit), `api` (health, models, chat, tool call).

API: `python -m anulm api --port 8000` from the repo root (loads the models; see docs/API.md).

## Phone prerequisites

- The phone is on USB (`adb devices` shows it), **unlocked with the screen on** (a locked phone runs
  ~3x slower and the system may kill the app), and the debug build plus the model are installed.
- OPPO/ColorOS kills the app if another app comes to the front during a run: leave the phone alone.
- A suite that cannot run is reported `SKIP` with the reason. A SKIP is not a pass: say so.

## Reading results

- `PASS`/`FAIL` per suite, then details: `XX` lines are failures, `known` lines are listed gaps
  (rows with a `"known"` reason in smoke.jsonl) that do not fail the suite. A `fixed?` line means a
  known gap now passes: remove its `"known"` field.
- Limits (`LIMITS` in check_all.py) are measured values plus a margin, so worse-but-working fails too.
  Never loosen a limit or edit an expected answer just to make a check pass; change one only when the
  model changed on purpose, and write why next to it.

## Rules while testing

- Never tap Allow on permission prompts, never enter the phone PIN or any password, and never press
  hand-off buttons (call, SMS, email, alarm) or the torch/volume on the phone: they act for real.
- Testing never commits or pushes.
- Report failures with the report path, the failing lines, and the likely cause if you checked it.

## Adding a check

- A question: add a line to `mobile/eval/smoke.jsonl`:
  `{"id", "q", "mode": "card|read|calc|free|act", "has": [any of these words], "not": [...], "max_ms", "nonempty", "known"}`.
- A phone command with expected arguments: add it to `mobile/agent/*.jsonl` and rerun `agent.py`
  (that rewrites the app's golden file), then `--only plans,unit,agent`.
