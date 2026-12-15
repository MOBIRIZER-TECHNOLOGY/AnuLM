# data/next: extra training data for the next AnuLM-Omni runs

Prepared 2026-11-04. Nothing under `data/` outside `data/next/` and the new
`data/raw/<owner>__<name>/` folders was modified. The scripts that built these files are copied
to `data/next/scripts/` (run each as `python -I <script> C:/workspace/AnuLM ...`; usage in each
docstring). They are not part of the repo yet. Each prepared file has
a `*.stats.json` beside it with exact row and drop counts.

Licences are as stated on the source on 2026-11-04.

## Prepared or downloaded

| dataset | source | licence (quoted) | attribution / share-alike | on disk | rows / hours | for | held-out dedupe | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenAssistant oasst2: later turns and rank-1 replies | https://huggingface.co/datasets/OpenAssistant/oasst2 (existing `data/raw/oasst2` dump) | "apache-2.0" | Apache 2.0 NOTICE/attribution | in `chat_extra.jsonl` | 9,753 en (6,780 later turns, 2,973 alternative first-turn replies); 0 Hindi | chat | 48 trees whose root prompt is in chat_heldout, 8 rows with any turn matching chat_heldout; 20 pairs already in chat_train | ready |
| Aya dataset, English rows | https://huggingface.co/datasets/CohereLabs/aya_dataset -> `data/raw/CohereLabs__aya_dataset` | "apache-2.0" | Apache 2.0 | 140 MB raw | 3,410 en | chat | 90 rows in the Aya test split, 25 matching chat_heldout; all 1,089 Hindi rows already in chat_train | ready |
| **`chat_extra.jsonl`** (the two rows above) | | | | 16 MB | 13,163 rows, {question, answer, lang, source} | chat | as above; also answer <= 1,500 chars (make_chat's cap), question <= 2,500 | ready |
| Python Q&A (human-written) | the oasst2 and Aya rows above whose question mentions Python and whose answer has code (`source` ends in `+python`) | as above | as above | in chat_extra | 259 | chat (Python) | as above | ready (no separate commercially clean human-written Python Q&A source found) |
| IndicAlign Dolly-T + OpenAssistant-T, Hindi | https://huggingface.co/datasets/ai4bharat/indic-align (Dolly -> `data/raw/ai4bharat__indic-align`; oasst read from existing `data/indic_align`) | "license: cc-by-4.0" (card); sources Dolly CC BY-SA 3.0, oasst1 Apache 2.0; translated with IndicTrans2 (MIT) | CC BY 4.0 attribution; Dolly-derived rows also CC BY-SA 3.0 share-alike | 158 MB raw; 30 MB prepared | 18,399 hi (9,777 Dolly-T, 8,622 oasst-T) | chat (Hindi), **optional** | 363 + 183 rows whose English source matches chat_heldout or dolly_heldout; 4,490 Dolly rows dropped because the translation lost their context passage | ready as **`chat_extra_hi_mt.jsonl`**, kept separate: machine-translated, not human-written Hindi; quality is mixed |
| MLQA hi.hi dev + unused MLQA translate-train hi | https://huggingface.co/datasets/facebook/mlqa (existing `data/rc/facebook__mlqa`) | "CC BY-SA 3.0" | attribution + share-alike | see below | 52,666 rows: 506 MLQA hi.hi dev (Hindi Wikipedia contexts) + 52,160 translate-train rows not already in rc_train | Hindi reading | dropped: 30,160 questions already in rc_train/rc_heldout; 3 matching an eval question (MLQA hi.hi test, XQuAD hi, IndicQA hi, SQuAD dev, rc_eval_*); 131 duplicates; the **whole `mlqa-translate-train.hi/validation` split (10,133 rows) was removed** because all its ids are SQuAD dev ids. No context matched an eval context | ready as **`rc_hi_extra.jsonl`** (270 MB; make_rc's format and builder, BM25 hard negatives from rag.py, 15% unanswerable, extra `source` field). Mostly machine-translated: native-question Hindi QA under a commercial licence was not found |
| Localized Narratives on Open Images, 60k more photos | https://google.github.io/localized-narratives/ ; photos https://storage.googleapis.com/openimages/web/index.html | annotations "CC BY 4.0"; photos kept only where Open Images lists "https://creativecommons.org/licenses/by/2.0/" | per-photo author + URL in `ATTRIBUTION_open_images_extra.csv` (CC BY requires it) | LN shard 1: 1.6 GB raw (`data/raw/google__localized-narratives`; shard 0 reused read-only from `data/omni_img/raw`); photos 18 GB in `data/next/omni_img/open_images/` | 59,999 photos, one narrative each (1 photo failed to download) | captions | excluded 40,172 photos already in `data/omni/_ln.jsonl` (so the 500 caption_test photos too), 101 TextVQA val photos, and 994 narratives under 5 words. Every candidate photo was CC BY 2.0 | ready as **`caption_ln_extra.jsonl`** (omni_images' tidy_narrative; image paths relative to `data/next`) + `ATTRIBUTION_open_images_extra.csv`. All images present |
| VizWiz-VQA | https://vizwiz.org/tasks-and-datasets/vqa/ | "This work is licensed under a Creative Commons Attribution 4.0 International License." | CC BY 4.0 attribution (Gurari et al.) | zips 14 GB in `data/raw/vizwiz__vqa` (can be deleted, extracted copy is complete); 14 GB extracted to `data/next/omni_img/vizwiz/` | train 20,523 Q; val 4,319 Q | image questions | train only for training; **`vqa_vizwiz_val.jsonl` is held out** (use as test, as omni_images does); test split not downloaded. Photos are disjoint from TextVQA/Open Images | ready as **`vqa_vizwiz_train.jsonl`** (omni_images' format: majority of 10 answers, all 10 kept, plus `answerable`). Note 7,588 train targets (37%) are "unanswerable" (blurry or off-frame photos), so consider down-weighting them |
| LibriSpeech train-clean-360 | https://www.openslr.org/12/ | "CC BY 4.0" | attribution | 44 GB: 23.0 GB tarball (md5 matches OpenSLR's) + 21 GB unpacked flac, in `data/raw/openslr__librispeech` | 103,997 clips, 363.5 h, 921 speakers (17 clips outside 0.4-20 s dropped) | English ASR | 0 speakers shared with the 40 dev-clean speakers in `data/speech_devclean.jsonl`; LibriSpeech splits are speaker-disjoint by design | ready as **`speech_ls360.jsonl`** ({text, audio, seconds}, the shape `omni_data.librispeech_rows` writes; absolute flac paths; no SNAC .bin) |

## Gated: need the user

| dataset | URL | licence | why not fetched |
| --- | --- | --- | --- |
| Shrutilipi, Hindi (~1,600 h of the ~6,400) | https://huggingface.co/datasets/ai4bharat/Shrutilipi | "This dataset is released under the CC BY 4.0" | gated (HF token present but `GatedRepoError`). Also: audio is mined All India Radio news bulletins; Prasar Bharati's rights in the audio are not addressed on the card, so check before commercial use |
| IndicVoices, Hindi (82 shards) | https://huggingface.co/datasets/ai4bharat/IndicVoices | "This dataset is released under the CC BY 4.0" | gated (`GatedRepoError`) |
| Common Voice, Hindi | https://datacollective.mozillafoundation.org (Hub repo now says "Effective October 2025, Mozilla Common Voice datasets are now exclusively available through Mozilla Data Collective") | CC0 | needs a Mozilla Data Collective account and terms |
| SPRING-INX Hindi (IIT Madras) | https://aikosh.indiaai.gov.in (AIKosh catalog); paper https://arxiv.org/abs/2310.14654 | CC BY 4.0 per AIKosh catalog; official page https://asr.iitm.ac.in/dataset returns 404 | download is via AIKosh registration; the Hub mirror `speechlab/SPRING_INX_R1` has no card or licence. Verify before use |

## Rejected

| candidate | why |
| --- | --- |
| Aya collection, templated Hindi (`templated_hindi_headline`, `templated_hindi_news`, `templated_indic_sentiment`) | card is Apache 2.0 overall but names no source or licence per templated subset (provenance unclear); `templated_indic_paraphrase` is built on IndicParaphrase, CC BY-NC 4.0; translated subsets are NLLB output |
| IndicAlign Anudesh / Wiki-Chat / IndicShareLlama; indic-instruct `anudesh` | Llama 2 70B Chat outputs (Llama 2 licence restricts using outputs to improve other LLMs); ShareGPT prompts |
| IndicAlign / indic-instruct WikiHow | WikiHow content is CC BY-NC-SA |
| HuggingFaceH4/no_robots | CC BY-NC 4.0 |
| sarvamai/samvaad-hi-v1 | Apache 2.0 but model-generated conversations; generator terms not verified |
| chaii (Hindi/Tamil QA, ~740 Hindi) | Kaggle competition data behind Kaggle rules; no open licence found |
| l3cube-pune/indic-squad (Hindi) | card says CC BY 4.0, but it is a machine translation of SQuAD 2.0 (CC BY-SA 4.0) made with DeepTranslator (Google Translate wrapper) per the MahaSQuAD paper; its val/test derive from SQuAD dev, an eval set here |
| aneesh-b/SQuAD_Hindi and other Hub Hindi QA uploads | licence unknown or missing |
| MUCS 2021 sub-task 1 Hindi (OpenSLR 103, 95 h) | licence is a link to Microsoft Research Open Data that no longer resolves; terms unclear (SLR104, already used, is plainly CC BY-SA 4.0) |
| ai4bharat/Lahaja | MIT but gated, and it is an evaluation benchmark |
| Stack Exchange Python Q&A | CC BY-SA content, but current dump access terms restrict LLM training |
| MBPP train split | CC BY 4.0, but MBPP is an eval benchmark here; kept out to avoid contamination |

## Download / build status

Nothing is still downloading. New on disk, about 92 GB in total: LibriSpeech 44 GB, Open Images photos
18 GB, VizWiz 14 GB zips + 14 GB extracted, Localized Narratives shard 1.6 GB, Aya + IndicAlign
0.3 GB, prepared jsonl 0.35 GB. Deleting `data/raw/vizwiz__vqa/{train,val}.zip` and
`train-clean-360.tar.gz` frees 37 GB.

Before training on any of this: add each source's attribution to `NOTICE` and
`docs/DATASETS.md`. Note that CC BY-SA 3.0 (Dolly-T, MLQA) carries share-alike.
