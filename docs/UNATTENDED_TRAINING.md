# Training that runs on its own

The queue trains, scores and exports one model after another, from the data on this PC. It needs no AI assistant. After each round's tests, a script publishes the version on Hugging Face if it passes every check (`experiments/queue/release.py`); a version that fails stays on this PC. Only that step needs the internet: without it, training goes on and the upload is tried again after the next round. Results: `logs/queue/uploads.log`. To switch uploads off, create the file `logs/queue/NO_UPLOAD`.

## Use it

| To | Do |
|---|---|
| start, or resume after a restart or crash | double-click `RESUME_TRAINING.bat` and leave the window open |
| stop | close the window, or `python -X utf8 tools/train_queue.py stop` |
| see where it is | `python -X utf8 tools/train_queue.py status` |

It does not start by itself when Windows starts: double-click the file after a restart.

Training saves its full state at every evaluation (every 100 steps for v24, every 200 for v25). A stop loses only the steps since then.

## What it does by itself

- Runs the jobs in `experiments/queue/jobs.json` in order and skips everything already finished.
- Tries a failed step three times, then goes on to the next job that does not need it.
- Waits while another training or scoring run is going, or while less than 12 GB of disk is free.
- Stops its step when the graphics card stays at 88 C or more for about four minutes, and goes on 10 minutes later.
- Keeps the PC awake. Closing the window ends its training process too.

Scores are in `logs/queue/<job>.scores.txt`, phone files in `mobile/out/`, the history in `logs/queue/runner.log`, and the state of the last minute in
`logs/queue/status.json`. A model is released only after someone has read its scores.

## The queue now

| Job | What | Length |
|---|---|---|
| v24 | countdown timers against reminders | 1,200 steps |
| bench | school tests for v17, v23 and v24: kindergarten to Class 5 maths | scoring only |
| v25 | v24 plus all reviewed school data that no model has been trained on (13,812 rows) | 8,000 steps |
| bench25 | the same school tests for v25, Class 6 to 10 maths for v24 and v25, and the score table | scoring only |
| v26, bench26 | v25 trained on at half the learning rate, with more of the hard stories | 8,000 steps |
| v27, bench27 | one clean run from the base model on all of v25's data | 32,000 steps |
| v28, bench28 | v27 trained on at half the learning rate, with more of the hard stories | 16,000 steps |

Together about two days. `logs/queue/SUMMARY.md` has all scores in one table and is renewed after each round. Background and next steps: [HANDOVER.md](HANDOVER.md).

## Add a job

1. Add a mode for the training run to `experiments/run_agent_multistep.sh` (copy the last one; never change an old one). Keep `--resume` and `--save-final`.
2. Copy the last job in `experiments/queue/jobs.json` and change the version in every line. `needs` names the jobs that must be finished first.
3. `python -X utf8 tools/train_queue.py status` should list it. A running queue reads the file again after each step.
