# The `data/next` builders

These five scripts built the extra training data that **Omni run 2** (2026-11-06, `experiments/omni_one.py --data v2`)
trained on, and so the phone model `ckpt_omni_tools.pt`, which continued from run 2's `ckpt_omni.pt`
(`datasets/PROVENANCE.md`). Until 2026-12-14 they lived only in `C:/workspace/AnuLM/data/next/scripts/` on the
build PC. They are copied here **unchanged** (byte-identical, checked with `cmp`), together with the manifest they
were documented in (`MANIFEST.md`, written 2026-11-05) and each output's `*.stats.json` with exact row and drop counts.

Each one is run as `python -I <script> C:/workspace/AnuLM ...`: the first argument is the repo root whose `data/`
it reads and whose `data/next/` it writes. None of them changes a file outside `data/next/` and the raw download
folders. Their outputs are then merged into the training files by `experiments/make_chat_v6.py` (chat) and
`experiments/make_omni_v2_data.py` (reading, speech, captions, image questions), both in the repo.

| script | builds | reads | rows | goes into |
|---|---|---|---|---|
| `prep_chat_extra.py` | `data/next/chat_extra.jsonl`: 13,163 human-written English pairs, `{question, answer, lang, source}`: oasst2 later turns (6,590) and alternative rank-1 first-turn replies (2,922), Aya English rows (3,392); also `chat_extra_hi_mt.jsonl`, 18,399 machine-translated Hindi rows from IndicAlign Dolly-T and OpenAssistant-T (**kept separate, never trained on**) | `data/chat_train.jsonl`, `chat_heldout.jsonl`, `dolly_train.jsonl`, `dolly_heldout.jsonl` (for dedupe); `data/raw/oasst2/2023-11-05_oasst2_ready.trees.jsonl.gz` (oasst2@179dd21f); `data/raw/CohereLabs__aya_dataset/data/{train,test}-00000-of-00001.parquet` (Aya); `data/raw/ai4bharat__indic-align/.../Dolly.parquet`, `data/indic_align/indicalign-instruct__oasst__oasst.parquet` (IndicAlign) | 13,163 (+18,399 MT) | `data/chat_train_v6.jsonl` via `experiments/make_chat_v6.py` |
| `prep_rc_hi_extra.py` | `data/next/rc_hi_extra.jsonl`: Hindi reading rows in `rc_train.jsonl`'s format (three passages, BM25 hard negatives from `rag.py`, 15% unanswerable), with a `source` field | `data/rc/facebook__mlqa/mlqa.hi.hi/validation` (506 rows, native Hindi Wikipedia contexts) and `mlqa-translate-train.hi/train` (rows not already in `rc_train`/`rc_heldout`); the eval sets for dedupe: MLQA hi.hi test, XQuAD hi, IndicQA hi, SQuAD dev, `data/rc_eval_*.jsonl`; `rag.py`'s BM25 index | 52,666 after `drop_tt_val.py` | `data/rc_train_v2.jsonl` via `experiments/make_omni_v2_data.py` |
| `drop_tt_val.py` | rewrites `rc_hi_extra.jsonl` in place, removing the `mlqa_tt_hi_val` rows: that split (10,133 rows) is SQuAD dev machine-translated, and SQuAD dev is an eval set here | `data/next/rc_hi_extra.jsonl` and its `.stats.json` | drops 10,133 | as above |
| `prep_images_extra.py ln 60000` | `data/next/caption_ln_extra.jsonl` (59,999 Localized Narratives captions, image paths relative to `data/next`), the photos in `data/next/omni_img/open_images/`, and `data/next/ATTRIBUTION_open_images_extra.csv` (author and URL per photo, which CC BY requires) | `anulm/multimodal/omni_images.py`'s helpers; Localized Narratives shard 0 (reused read-only from `data/omni_img/raw/ln_train_0.jsonl`) and shard 1 (downloaded to `data/raw/google__localized-narratives/`); Open Images' `train-images-boxable-with-rotation.csv` (licence per photo: CC BY 2.0 only); `data/omni/_ln.jsonl` (the 40,172 photos already used) and TextVQA val ids (excluded) | 59,999 | `data/omni/caption_train_v2.jsonl` via `experiments/make_omni_v2_data.py` |
| `prep_images_extra.py vizwiz` | `data/next/vqa_vizwiz_train.jsonl` (20,523 questions, `omni_images`' format plus `answerable`) and `vqa_vizwiz_val.jsonl` (4,319, **held out**); photos unpacked to `data/next/omni_img/vizwiz/` | `data/raw/vizwiz__vqa/{train,val,Annotations}.zip` from vizwiz.cs.colorado.edu | 20,523 train, of which 12,935 answerable rows are trained on | `data/omni/vqa_train_v2.jsonl` via `experiments/make_omni_v2_data.py` (answerable rows only) |
| `prep_ls360.py` | `data/next/speech_ls360.jsonl`: `{text, audio, seconds}` for LibriSpeech train-clean-360 (absolute flac paths, 0.4-20 s, lowercased), the shape `omni_data.librispeech_rows` writes | `data/raw/openslr__librispeech/train-clean-360.tar.gz` (md5 checked against OpenSLR's `md5sum.txt`), unpacked to `data/raw/openslr__librispeech/LibriSpeech/train-clean-360/`; `data/speech_devclean.jsonl` for the speaker-overlap check | 103,997 clips, 363.5 h, 921 speakers | `data/speech_ls460.jsonl` via `experiments/make_omni_v2_data.py` |

Sources, licences, dedupe and the candidates rejected are in `MANIFEST.md` here (a copy of `data/next/MANIFEST.md`).
The registry entries `chat_v6`, `reading_v2`, `asr_en_ls460`, `caption_v2` and `vqa_v2` in `datasets/registry.json`
name these scripts as their builders.

What a clone needs that is not in this folder: the raw downloads listed in the "reads" column (about 92 GB, mostly
LibriSpeech, Open Images photos and VizWiz; `MANIFEST.md` "Download / build status"), `rag.py`'s BM25 index for the
reading rows, and the Hugging Face commits in `datasets/PROVENANCE.md` for the Hub files.
