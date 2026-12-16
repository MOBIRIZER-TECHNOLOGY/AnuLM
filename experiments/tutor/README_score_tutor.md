# Scoring the study tutor (`score_tutor.py`)

Scores a checkpoint on the private tutor evals in `data/edtech/eval_private/` (not in git, never trained
on; their question hashes are in `edtech/eval_private_keys.txt`, so `python -m anulm.data.licences check`
refuses them in a training file):

- `tutor_eval_v1.jsonl`: Class 9-10, 50 items (maths, science).
- `tutor_eval_c6_v1.jsonl`: Class 6, 80 items (maths 20, science 18, social 16, English 13, Hindi 13;
  half Hindi, half English questions; a few Cambridge Stage 7 style). Built by `make_eval_c6_v1.py` in the same folder.

## Run

```
P=C:/Users/mobirizer/.venvs/train/Scripts/python.exe
$P -X utf8 experiments/tutor/score_tutor.py --ckpt ckpt_agent_multistep_v14.pt --out logs/tutor/v14.json
$P -X utf8 experiments/tutor/score_tutor.py --ckpt ckpt_agent_multistep_v14.pt --calc --out logs/tutor/v14_calc.json
$P -X utf8 experiments/tutor/score_tutor.py --report logs/tutor/v13.json logs/tutor/v14.json logs/tutor/v14_calc.json
```

Options: `--sets <jsonl ...>` (default: both sets), `--device cpu|cuda` (cuda is refused while a training
run holds `logs/agent_multistep/TRAINING.lock`; CPU works and takes about 3 s per item),
`--max-new 200`, `--limit N` (first N items of each set, for a smoke test), `--calc` (calculator steps
`<<expr=value>>`, as `experiments/reasoning/run_eval.py --calc`).

The checkpoint loads as `eval_multistep.py` loads it. An adapter checkpoint from
`run_agent_multistep.sh` already holds its LoRA merged into `ckpt_omni_tools.pt`'s weights, so you pass it alone.
Each question gets the prompt the tutor data was trained with (`make_qa.PROMPTS` by language) and greedy decoding.

## What the numbers mean

| measure | meaning |
|---|---|
| must-match acc | every `must` group of the item has one alternative in the answer (numbers compared as numbers: 1/2 = 0.5, 5,736 = 5736, Devanagari digits read; words must start a word, one- or two-letter words must be whole words; nukta and chandrabindu ignored) |
| marks-weighted | the same, weighted by the item's marks |
| groups matched | share of must groups found (partial credit) |
| answer language ok | Hindi question answered mostly in Devanagari, English question mostly in Latin letters; numbers and units count as no language; items marked `script: any` (an English-grammar question asked in Hindi) are skipped |
| says not sure | the answer hedges in the first person ("I'm not sure", "मुझे नहीं पता") |
| avg words / chars | answer length |

Per set, subject, language, level and board too. The `--out` json keeps every item's question, reference,
model answer and verdicts for review. `--report` prints one column per result file, with items gained and lost
against the first file.

Must-matching is a script check: an answer that repeats a number from the question can match by chance, and a
right answer worded differently can miss. Read the misses in the json before trusting a small difference.

Tests: `$P -m pytest -q tests/test_score_tutor.py` (fake model, no checkpoint).
