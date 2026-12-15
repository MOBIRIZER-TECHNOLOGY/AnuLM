# Provenance of the shipped phone model

Written 2026-12-14 from the logs under `logs/` (git-ignored, present on the build PC), the run scripts in
`experiments/`, the Hugging Face download metadata kept beside the raw files, and `git show`. The model on the
phone is `mobile/out/anulm_omni_tools.pte`, exported from `ckpt_omni_tools.pt`. Its ancestry, newest first:

| step | checkpoint | made by | data |
|---|---|---|---|
| 5 | `ckpt_omni_tools.pt` (2026-12-11 00:50) -> `mobile/out/anulm_omni_tools.pte` (497 MB, exported 2026-12-11 00:51, `logs/omni_tools/export.log`) | `experiments/run_omni_tools.sh` (copy in `logs/omni_tools/run.sh`), 1,500 steps x 8 batches, 4.7 h | run 2's seven tasks + `toolcall` (round-1 data, section 2) |
| 4 | `ckpt_omni.pt` (2026-11-06 17:02), **Omni run 2** | `experiments/omni_one.py --data v2` (section 1) | chat_v6, reading_v2, intent, asr_en_ls460, asr_hi, caption_v2, vqa_v2 |
| 3 | `ckpt_chat_mm.pt` (2026-11-03) | `python -m anulm.multimodal.speech_vocab --ckpt ckpt_chat_v3.pt --out ckpt_chat_mm.pt` (speech tokens added) | none |
| 2 | `ckpt_chat_v3.pt` (2026-10-17) | `anulm.training.finetune --ckpt release/AnuLM-Base-v2-400M --qa data/chat_train.jsonl --heldout data/chat_heldout.jsonl --epochs 2 --batch-size 4 --lr 5e-5` (as `omni_one.py` step 2_chat) | chat_v1 |
| 1 | `ckpt_base_v2.pt` (AnuLM-Base-v2-400M, 2026-10-17) | `experiments/v2_train.sh`, 1.9M steps x 4 x 1,024 | corpus_v2 (`experiments/build_v2.py`) |
| 0 | `data/multi32k.json` | `experiments/build_multi.sh` step 3 | 550 MB tokenizer sample (registry `tok_multi32k`) |

The audio projector in run 2 was warm-started from `ckpt_asr_en_v3.pt` (2026-10-18, LibriSpeech train-clean-100
on base v2); the vision projector started fresh. `ckpt_omni_tools.pt` took both projectors from `ckpt_omni.pt`.

## 1. Omni run 2: the command line

Run 2 was launched on 2026-11-06 09:20 by `experiments/run_omni_one.cmd`, i.e. `python -u experiments/omni_one.py --data v2`
(`logs/omni_one/pipeline.log`: "training recipe 31d3565d488c: changed ... archived"; its step `6_train` ran 09:20 to
17:02, 25,428 s, best score 0.3836 at step 3,125). The code was that of commit `3599335` (2026-11-06 08:37, "Omni run 1:
human-written chat pairs; run 2 data"); `3c5e2a8` (2026-11-07, "AnuLM-Omni-400M released") has the same `TASKS`,
`LR`, `STEPS`, `ACCUM` and `MAX_RATIO`, and so does HEAD. `omni_one.py` built this training command from them
(`--data v2` swaps in `DATA_V2`; the task lines below are what `logs/run2_keep/6_train.log` lines 480-781 report):

```
python -m anulm.multimodal.omni_train --ckpt ckpt_chat_mm.pt --out ckpt_omni.pt \
  --steps 3125 --accum 8 --warmup 62 --lr 2.5e-5 --eval-every 625 --eval-n 200 --log-every 125 \
  --resume --grad-ckpt --max-ratio chat=1.049 --audio-proj-from ckpt_asr_en_v3.pt \
  --task chat=text:data/chat_train_v6.jsonl:0.25:8 \
  --task read=text:data/rc_train_v2.jsonl:0.14:4 \
  --task intent=text:data/omni/intent_train.jsonl:0.18:8 \
  --task asr_en=asr:data/speech_ls460:0.12:4 \
  --task asr_hi=asr:data/omni/hindi_train:0.26:4 \
  --task caption=image:data/omni/caption_train_v2.jsonl:0.13:8 \
  --task vqa=image:data/omni/vqa_train_v2.jsonl:0.12:8 \
  --held chat=data/chat_heldout.jsonl --held read=data/rc_heldout.jsonl
```

What the trainer saw (`logs/run2_keep/6_train.log`, identical to `logs/omni_one/6_train.log`):

| task | train rows | held out | source file |
|---|---|---|---|
| chat | 35,767 | 298 | `data/chat_train_v6.jsonl` |
| read | 112,062 | 599 | `data/rc_train_v2.jsonl` (1 held-out row dropped: also in training) |
| intent | 21,077 | 440 | `data/omni/intent_train.jsonl` |
| asr_en | 129,885 | 2,650 | `data/speech_ls460` |
| asr_hi | 143,419 | 2,926 | `data/omni/hindi_train` (5 of 146,350 clips over 30 s dropped) |
| caption | 107,158 | 2,186 | `data/omni/caption_train_v2.jsonl` (features cached to `caption_train_v2.feats.f16`, 109,344 images) |
| vqa | 46,339 | 1,198 | `data/omni/vqa_train_v2.jsonl` (34,888 images) |

Result (`logs/run2_keep/REPORT.md`, `results.json`): chat held-out 3.2538, SQuAD F1 34.8, MLQA hi 12.7, BANKING77 86.0,
MASSIVE hi 80.0, WER en 8.6, FLEURS 41.5, Kathbath 31.5, MUCS 54.3, VQA 10.8, caption loss 3.1844; every gate passed.
Exported to `release/AnuLM-Omni-400M/` (`logs/omni_one/9_export.log`: "step 3125", 481.6M params).

The run-2 data files were built on 2026-11-04/05 by the scripts now in `datasets/builders/next/` and merged by
`experiments/make_omni_v2_data.py` and `experiments/make_chat_v6.py` (registry entries `chat_v6`, `reading_v2`,
`asr_en_ls460`, `caption_v2`, `vqa_v2`).

**Settled 2026-12-14 (read-only check of the Hub and the files):** the published `toonist/AnuLM-Omni-400M` is **run 1**
(chat 3.2555), as `docs/OMNI.md` says. One weight upload, commit `718bb44a` (2026-11-07 12:53 IST), from
`release/AnuLM-Omni-400M-run1/`: its `model.safetensors` sha256 `b9f82255…60130` equals the Hub's LFS object, and all
1,551 tensors equal the archived run-1 checkpoint `logs/omni_one/archive/d70673dd…/ckpt_omni.pt` (0 differ). Commit
`99b6836d` (refs/main) changed only the card and config wording. **On disk, `release/AnuLM-Omni-400M/` and the root
`ckpt_omni.pt` are run 2** (sha256 `1df32b6f…75be`, 1,532 of 1,551 tensors differ from the Hub), never published. So
`ckpt_omni_tools.pt`, every agent checkpoint and the phone export descend from the unpublished run 2 (baseline chat
3.2538), not from the Hub model. Open: either note in `release/AnuLM-Omni-400M/README.md` that the folder is run 2, or
restore the run-1 export there.

## 2. Round-1 tool-call data: commit `fda3a89`

`fda3a89c234f14851ce79f70916edc7852996ced`, 2026-12-11 04:44 +0530, "Omni writes its own tool calls; test runner,
skill and agent; LangGraph" (58 files, +4,410 / -98). It added `mobile/agent/toolcall_data.py` (the builder),
`anulm/inference/toolcall_decode.py` and `tool_calls.py`, `experiments/run_omni_tools.sh` and `omni_tools_gates.py`,
`mobile/eval/OMNI_TOOLS.md`, `OMNI_TOOLS_GATES.md`, `check_all.py`, `model_tools.jsonl`, `smoke.jsonl`, the stress
sets, and `tests/test_tool_calls.py`. Its message gives the data as 13.7k rows.

`ckpt_omni_tools.pt` was trained 2026-12-10 20:00 to 2026-12-11 00:50 (`logs/omni_tools/train.log`: 13,699 train rows
and 4,307 validation rows for `toolcall`, "done in 16789s", score 0.8777 at step 1,500; chat held-out 3.353 in the
trainer's eval, 3.2915 by the gate's metric) with:

```
python -X utf8 -m anulm.multimodal.omni_train --ckpt ckpt_omni.pt --out ckpt_omni_tools.pt \
  --steps 1500 --accum 8 --warmup 30 --lr 2e-5 --proj-lr 2e-5 --eval-every 300 --eval-n 200 --log-every 50 \
  --resume --grad-ckpt --max-ratio chat=1.03 --max-ratio intent=1.15 \
  --audio-proj-from ckpt_omni.pt --vision-proj-from ckpt_omni.pt \
  --task chat=text:data/chat_train_v6.jsonl:0.22:8 \
  --task read=text:data/rc_train_v2.jsonl:0.12:4 \
  --task intent=text:data/omni/intent_train.jsonl:0.12:8 \
  --task asr_en=asr:data/speech_ls460:0.10:4 \
  --task asr_hi=asr:data/omni/hindi_train:0.22:4 \
  --task caption=image:data/omni/caption_train_v2.jsonl:0.06:8 \
  --task vqa=image:data/omni/vqa_train_v2.jsonl:0.06:8 \
  --task toolcall=text:data/omni/toolcall_train.jsonl:0.20:8 \
  --held chat=data/chat_heldout.jsonl --held read=data/rc_heldout.jsonl \
  --held toolcall=data/omni/toolcall_validation.jsonl
```

The `data/omni/toolcall_*.jsonl` files on disk now are the **rebuilt** set of 2026-12-11 04:53 (train 15,992,
validation 4,307, test 6,322; commit `7aaf9e4` added count-down and Hinglish train templates, the test split
unchanged). The 13,699-row round-1 training file is not kept separately; the builder is seeded
(`random.Random(seed)`, `Random(7)`, `Random(0)`, `Random(5)` in `toolcall_data.py`), so
`git show fda3a89:mobile/agent/toolcall_data.py > /tmp/toolcall_data_r1.py` and running it against the same MASSIVE
files (below) should reproduce it; this has not been re-run. Rounds 2 and 3 (`ckpt_omni_tools2.pt`, `ckpt_omni_tools3.pt`,
`experiments/run_omni_tools2.sh`, `run_omni_tools3.sh`) trained on the rebuilt data and were **not kept**
(`mobile/eval/OMNI_TOOLS.md`); `ckpt_omni_tools_v1.pt` is a copy of the round-1 file (same size, 1,926,925,543 bytes).

## 3. Hugging Face dataset revisions

Where a download went through `hf_hub_download(..., local_dir=...)` the library left a `.cache/huggingface/download/*.metadata`
file beside it whose first line is the repo commit; those are listed here. `~/.cache/huggingface/hub/` has only two
dataset repos (`refs/main`, no snapshots kept). `anulm/data/fetch_hf.py` downloads `resolve/main` with plain urllib and
records nothing, so its repos are unpinned.

| dataset repo | commit | files | fetched by, into | used in |
|---|---|---|---|---|
| OpenAssistant/oasst2 | `179dd21fc55192153d94adb0e0ce8f69e222bf75` | `2023-11-05_oasst2_ready.trees.jsonl.gz` | `make_chat.py` -> `data/raw/oasst2/` (same commit on both checkouts) | chat_v1, chat_v6 |
| CohereForAI/aya_dataset | `f9ea04583f02a8f86404ff6c58bf75fe637df8a2` | `data/train-00000-of-00001.parquet` | `make_chat.py` -> `data/raw/aya/` | chat_v1; chat_v6's Aya English rows came from `data/raw/CohereLabs__aya_dataset/` (`fetch_hf.py`, unpinned: unknown) |
| databricks/databricks-dolly-15k | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | `databricks-dolly-15k.jsonl` | `omni_data.py chat()` -> `C:/workspace/AnuLM/data/dolly/` | dolly, chat_v1 |
| rajpurkar/squad | `7b6d24c440a36b6815f21b70d25016731768db1f` | `plain_text/{train,validation}-00000-of-00001.parquet` | `omni_data.py read()` -> `data/rc/rajpurkar__squad/` | reading_v2, reading_eval_squad_en |
| facebook/mlqa | `0d43d0f635e3d5768fcc252c97bf59cff847859e` (branch `refs/convert/parquet`) | `mlqa-translate-train.hi/{train,validation}/0000.parquet`, `mlqa.hi.hi/{test,validation}/0000.parquet` | `omni_data.py read()`, `prep_rc_hi_extra.py` -> `data/rc/facebook__mlqa/` | reading_v2, reading_eval_mlqa_hi |
| google/xquad | `51adfef1c1287aab1d2d91b5bead9bcfb9c68583` | `xquad.hi/validation-00000-of-00001.parquet` | `omni_data.py read()` -> `data/rc/google__xquad/` | reading eval (XQuAD hi) |
| ai4bharat/IndicQA | `2ae91669875c82c2e1b3e2e3000e97600603690c` (`refs/convert/parquet`) | `indicqa.hi/test/0000.parquet` | `omni_data.py read()` -> `data/rc/ai4bharat__IndicQA/` | reading eval (IndicQA hi) |
| wikimedia/wikipedia | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.hi/train-0000{0,1}-of-00002.parquet`, `20231101.simple/train-00000-of-00001.parquet` | `omni_data.py read()` -> `data/rag/wiki/` | corpus_v2 (hindi_wiki), rag.py index, reading hard negatives |
| google/fleurs | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | `data/hi_in/{train,dev,test}.tsv`, `data/hi_in/audio/{train,dev,test}.tar.gz` | `omni_data.py fleurs_hi()` -> `data/fleurs/`; also `refs/main` in the Hub cache | asr_hi, Hindi WER |
| AmazonScience/massive | `ed58ac423a2f4121720918bf5301577edce4ffd3` (`refs/convert/parquet`) | `{hi-IN,en-US}/{train,validation,test}/0000.parquet` | `mobile/agent/toolcall_data.py` -> `data/raw/massive/` | toolcall |
| AmazonScience/massive (jsonl copies) | `2ac5adc7f4337f456e536ff8c2a6801e0d2c1cae` (hi-IN), `f7672a018e8ceb37fc0184dcfbb7e665155ffea6` (en-US) | `train.jsonl`, `validation.jsonl` | `decide.py` / `omni_data.py massive_hi()` -> `data/decide_general/massive_{hi-IN,en-US}/` | intent, intent_test |
| openslr/librispeech_asr | `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1` (Hub cache `refs/main`) | dev-clean parquet (the TTS probe) | `snapshot_download` | not in the phone model's data; its LibriSpeech came from openslr.org tarballs |
| HuggingFaceTB/finemath | `e92b25a616738fe95dc186b64dfb19f9c8525594` | `finemath-4plus/train-0000{0,1,2,3}-of-00064.parquet` (shard 0 used) | `experiments/pilot_math/build_mix.py` -> `data/pilot_math/raw/` | corpus_pilot_math (not the phone model) |
| openai/gsm8k | `740312add88f781978c0658806c59bc2815b9866` | `{main,socratic}/{train,test}-00000-of-00001.parquet` | as above; `build_worked_v2.py` (main + socratic train; both test files are decontamination lists) | corpus_pilot_math, math_worked_v2_clean, gsm8k_main_test, gsm8k_socratic_test |
| therajasekhar/gsm8k-indic | `be794a259ede56754c29085c6459b44d76f1799a` | `data/hi/{train,test}.parquet`, `LICENSE` | `build_hindi_math.py` (train); test = decontamination list | math_hindi_clean, gsm8k_indic_hi_therajasekhar(_test) |
| bingbangboom/gsm8k-hindi | `8805157eee90759c42b215da87538c28381819e6` | `data/{train,test}_{main,socratic}-00000-of-00001.parquet` | `build_hindi_math.py` (train_main only); both test files = decontamination lists | math_hindi_clean, gsm8k_hindi_bingbangboom(_test_main, _test_socratic) |
| GenVRadmin/Aryabhatta-Orca-Maths-Hindi | `5e81c5af43bde5c647ccf070031bd5a9688c57c3` | `data/train-00000-of-00001.parquet` | `build_hindi_math.py` (GSM8K-gold-checked rows only) | math_hindi_clean |
| microsoft/orca-math-word-problems-200k | `29255d1770cc4eac66e5e7fa378cba542c026350` | `data/train-00000-of-00001.parquet` | `build_orca_en.py`; also the answer key of the Orca-Hindi rows | math_orca_en_clean, math_hindi_clean |
| nvidia/GSM8K-Hi | `f221a2ae94dc7fd7e653f893b571e3e345822fc4` | `test.jsonl`, `README.md`, `EVAL.md` | eval and decontamination list only (CC-BY 4.0) | gsm8k_hi_nvidia_test |
| ai4bharat/indic-gsm8k | `c6899fb49e5405d5a5e339adebe78895b70e8b42` | `test.parquet`, `README.md` | eval and decontamination list only (Apache-2.0; its English `question` column joins the English list) | indic_gsm8k_hi_ai4bharat_test |

All 86 files of `data/pilot_math/raw/DOWNLOADS.json` (18.6 GB) were re-hashed on 2026-12-15 and match their recorded size and sha256.
| CLINC150 (`plus` config) and DBpedia-14, repo ids not recorded in `decide.py` | `155b9c710419136e17307b80d0a13e68cd46b4ec` (clinc), `9abd46cf7fc8b4c64290f26993c540b92aa145ac` (dbpedia) | `plus/*.parquet`, `dbpedia_14/*.parquet` | `decide.py` -> `data/decide_general/{clinc,dbpedia}/` | the Decide baselines only, never Omni |

**Unknown, and why:** HuggingFaceFW/fineweb-edu (14 shards), HuggingFaceFW/fineweb-2 (hin_Deva shards 000-003),
nvidia/OpenCodeInstruct, OpenCoder-LLM/opc-sft-stage1, codeparrot/codeparrot-clean (`fetch_code.py`),
codeparrot/github-code-clean (`build_code_clean.py` reads shards through `HfFileSystem` at `main`), CohereLabs/aya_dataset
(the `fetch_hf.py` copy), ai4bharat/indic-align, jinaai/code_exercises, glaiveai/glaive-code-assistant, openai/openai_humaneval,
google-research-datasets/mbpp: all fetched from `main` without a pinned revision and no metadata kept. ai4bharat/Kathbath:
gated, fetched with `snapshot_download` into `data/kathbath_hi/` (32 train shards, README.md, no `.cache` folder) and
absent from the Hub cache, so its commit is not recorded anywhere on this PC. Hindi Wikipedia for the chat QA pairs
and the early corpora came from `dumps.wikimedia.org/hiwiki/latest`, which moves. Non-Hub sources (Open Images,
Localized Narratives, DOCCI, TextVQA, VizWiz, MUCS/OpenSLR 104, LibriSpeech/OpenSLR 12, BANKING77 on GitHub) have
no revision to record; the train-clean-360 tarball was md5-checked against OpenSLR's list (`prep_ls360.py`), train-clean-100 was not
(`fetch_speech.py` has no checksum).

To pin the unknown ones for a future rebuild: `huggingface_hub.HfApi().dataset_info(repo).sha` at download time,
written next to the files, or `fetch_hf.py` taught to record it.

## 4. Attribution files that must travel with the model

- `data/omni/ATTRIBUTION_open_images.csv` (39,998 photos: author, URL) and `C:/workspace/AnuLM/data/next/ATTRIBUTION_open_images_extra.csv`
  (59,999 photos): CC BY 2.0 attribution for every Open Images photo behind `caption_v2`.
- `data/omni/ATTRIBUTION_textvqa.csv` (25,119 photos): the Open Images photos behind TextVQA in `vqa_v2`.
- Neither is in git (data/ is ignored); the release and `NOTICE` must carry them or a copy.
