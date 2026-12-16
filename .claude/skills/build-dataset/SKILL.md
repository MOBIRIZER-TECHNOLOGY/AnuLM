---
name: build-dataset
description: Build a clean, retrainable training dataset for AnuLM - from licensed sources or our own generated questions, with eval sets kept out, reviewed and logged. Use when making or changing any training set (agent traces, reasoning with calculator steps, study-tutor questions).
---

# Building a dataset

A dataset is only usable if it can be rebuilt from scratch and has never seen an eval set.

## Steps

1. **Sources.** Use only sources in `edtech/licences.json` marked for training, or questions we write
   ourselves in code. NCERT / Bihar Board / UP Board book text: never. A new source: add it to the
   manifest first (id, licence, url, train/show/eval_only) and say so in the report.
2. **Builder script in the repo** (next to similar ones: `experiments/reasoning/build_calc_train.py`,
   `mobile/agent/distill/compose_*.py`). Fixed seed. Answers are computed by code, not written by a
   model. Every row: the trainer's fields plus `src` (manifest id) and `kind` / `lang` where they apply.
   Output goes to `data/...` (never in git).
3. **Keep evals out, in the builder itself.** Drop any row that matches an eval/test item: exact after
   folding case, spacing and punctuation; any shared 8-word run; the same template with the same
   numbers. Eval sets: `data/omni/*test*.jsonl`, `multistep_reworded_fresh_s41.jsonl`,
   `multiquery_eval_*.jsonl`, `experiments/reasoning/reasoning_set.jsonl`, `data/edtech/eval_private/`,
   `mobile/eval/*.jsonl`, `golden/`. Do not use an eval set's own templates or wordings. Print how many
   rows each check dropped.
4. **Validation split** from the same builder (different seed or held-out templates), for `--held`.
5. **Check**: `python -X utf8 -m anulm.data.licences check <file>` for tutor data; for calculator
   steps, `check_steps()` from `anulm/inference/calc_steps.py` on every row.
6. **Review it yourself** (or with the data-reviewer agent): read 50+ rows across kinds and languages,
   recompute answers, look for duplicates and odd wording. Fix the builder, rebuild, re-check.
7. **Write `REVIEW_<name>.md`** next to the builder: sources, counts per kind/language, what was
   dropped and why, what was checked, known limits.
8. **Commit** the builder, the review and any test (not the data). Short summary to the owner.

Never train on a set that skipped steps 3, 5 or 6.
