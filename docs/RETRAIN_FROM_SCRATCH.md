# Rebuild AnuLM from scratch

> New here? Start with [TRAINING.md](TRAINING.md): every stage with its command, time, disk and expected score. This page is the detail behind it.

For anyone who wants to make the model again without our checkpoints. One data folder, one command.

```
python -X utf8 tools/build_data_root.py --root <data folder>      # on a PC that has the built datasets
python -X utf8 tools/reproduce.py --data <data folder> --out runs/small --size small    # minutes: proves every stage runs
python -X utf8 tools/reproduce.py --data <data folder> --out runs/full  --size full     # days on one GPU; rerun to resume
```

## The data folder

`tools/build_data_root.py` reads `datasets/registry.json` and writes cleaned copies (no duplicates, no rows that are also
in a test) to `1_tokenizer`, `2_pretrain`, `3_finetune`, `4_posttrain`, `5_speech_image`, `6_tests` and `media`.
Every set is JSON lines in one row format (`anulm/data/standard.py`), with source, licence, language, class, subject and split on each
row. Pretraining text is in `2_pretrain/<set>/text/*.jsonl.zst`, decoded exactly from the tokens; `corpus_v3/tokens/` is the same text
ready for training. The trainers read this format directly, so nothing is converted again.
`DATASETS.json` holds each set's source, licence, rows, tokens, sha256 and builder script; `README.md` is the same as a table.
Large token files and media are hard links, so the folder takes little extra space on this PC and becomes a full copy when
copied to another disk. A new dataset is registered first, then this command is run again.

Not in the folder, on purpose: NCERT books (`data/edtech/private_ncert`, private reference, fetched by
`experiments/tutor/fetch_ncert_private.py`), the private tutor tests, and older versions that a newer set contains (listed in
`DATASETS.json` under `left_out`).

## The starter folder

`tools/build_starter.py` makes `AnuLM-starter` from the data folder: about 680 MB, a slice of every dataset that `tools/reproduce.py` or a
trainer reads, with 20 million pretraining tokens, 2,000 recordings and photos, and the test sets the training and scoring need, complete. Same layout, same row
format, without the gated Kathbath rows and without photos that have no author credit. It is public, as `starter/` in [toonist/AnuLM-data](https://huggingface.co/datasets/toonist/AnuLM-data).

## The stages (`tools/reproduce.py`)

| stage | makes | full settings from |
|---|---|---|
| 1 check | file sizes match `DATASETS.json`; git commit and data date go in the card | |
| 2 slices | the corpus description; a text sample for the tokenizer | |
| 3 tokenizer | `tokenizer_rebuilt.json`: shows the tokenizer code works | `experiments/build_multi.sh` |
| 4 pretrain | `base.pt`, 1.9M steps x 4 x 1,024 | `experiments/v2_train.sh` |
| 5 chat | `chat.pt`, then speech tokens added | `datasets/PROVENANCE.md` step 2-3 |
| 6 omni | `omni.pt`: chat, reading, intents, speech, photos | `experiments/omni_one.py` |
| 7 tools | `tools.pt`: phone tool calls | `experiments/run_omni_tools.sh` |
| 8 adapter | `adapter.pt`: multi-step, reasoning, tool choice, tutor | `experiments/run_agent_multistep.sh v18` |
| 9 eval | reasoning test and word-problem gate | `experiments/reasoning/run_eval.py` |

Seeds are fixed in the commands. `card.json` in the output folder is the training card: every command, its time, the git commit
and the data version. GPU arithmetic is not bit-exact, so a rebuild gives a close model, not the same file.

## What is not the same as the released model

- Pretraining uses `corpus_v3` (permissively licensed code). The released line was trained on `corpus_v2`.
- Training uses the tokens made with `tok_multi32k`; the rebuilt tokenizer only proves the code. For a new tokenizer, encode the
  text shards again: no download is needed.
- The speech projector starts fresh; the released one was warmed up by a separate speech run (PROVENANCE, run 2).

## Time

Measured on the RTX 5070 Ti (`docs/RETRAIN_TIME.md`): pretraining about 7.1 days, everything after it about 16 hours.
