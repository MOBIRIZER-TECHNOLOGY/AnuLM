---
name: run-eval
description: Score an AnuLM adapter or checkpoint on the fixed eval sets - multi-step (test, fresh), multi-query (main, fresh), reasoning with calculator steps - and compare with the previous version. Use after training, before exporting a model to the phone, or when asked for a model's scores.
---

# Running the evals

`P=C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/python.exe`, from the repo root in Git Bash.
`<v>` is the version, `<ckpt>` e.g. `ckpt_agent_multistep_v11.pt`.

**First**: no training may hold the GPU (`logs/agent_multistep/TRAINING.lock`, `nvidia-smi`). If one
does, wait for it; never run beside it (two evals beside v9 crashed it), never stop it.

| Eval | Command | Score to read |
|---|---|---|
| multi-step test | `$P -X utf8 mobile/agent/distill/eval_multistep.py --ckpt <ckpt> --out logs/agent_distill/test_<v>.json` | `mixed_loop_full` |
| multi-step fresh | same + `--test data/omni/multistep_reworded_fresh_s41.jsonl --out logs/agent_distill/fresh_s41_<v>.json` | `mixed_loop_full` |
| multi-query main (591) | `$P -X utf8 -P mobile/agent/distill/eval_multiquery.py --ckpt <ckpt> --cache logs/agent_distill/mq_cache_<v>.json --out logs/agent_distill/multiquery_<v>` | `all` row, last 4 columns = model split/parts/tools/full |
| multi-query fresh (72) | same + `--sets data/omni/multiquery_eval_fresh_1215.jsonl --out logs/agent_distill/multiquery_fresh1215_<v>` | model tools |
| reasoning (144) | `$P -X utf8 experiments/reasoning/run_eval.py answer --model anulm:<ckpt> --calc --out experiments/reasoning/out/anulm_<v>_calc.jsonl`, then `run_eval.py report <that file>` | `all: script`, per kind and language |
| vs baseline | `$P -X utf8 mobile/agent/distill/compare_to_baseline.py` (see its --help) | FAIL lines |

A chained script runs them all after training: see `logs/agent_multistep/runcopy/z/chain_v11.sh`.

## Reporting

Numbers first: a table of new vs previous version and the difference. Then every drop with the items
that changed. A new model replaces the old one only if no command score drops (multi-step,
multi-query) - say clearly if one does. Log the result in `docs/OVERNIGHT_LOG.md`.

Never edit an eval set, an expected answer or a threshold to make a number better.
