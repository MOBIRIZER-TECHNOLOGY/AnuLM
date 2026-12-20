# Speech recognition and lesson images: which open models to use

20 Dec 2026. Pawan's rule: only the language model is our own; speech recognition, images and anything else use existing open-source models, offline and
free. This is web research; nothing was downloaded or run. "Checked" means the licence or figure was read again at its source on 20 Dec; the rest comes
from the research pass and must be read again before shipping.

## Result

- **Speech:** test **Shruti Hindi** first (Apache 2.0, 29.5 MB, Hindi + Indian English + Hinglish in one model). Second: **IndicConformer Hindi** (MIT,
  138 MB), more accurate on pure Hindi but it does not do English.
- **Images:** no image generation on the phone. Ship a pack of openly licensed pictures and draw diagrams in code. No published run on a 4 GB phone was
  found, and generated diagrams get labels and facts wrong.

## Speech

The app already uses an open model for Hindi: indic-lekhan (CC BY 4.0, 25.8M parameters, sherpa-onnx). It has **28.2%** word errors on 120 FLEURS Hindi
*dev* clips on the OPPO. It is Hindi only: English or Hinglish come out as nonsense (docs/REVIEW_indic_lekhan_asr.md).

Word errors in %, lower is better. All rows are from one comparison by Shruti's own authors; no independent check was found. They used the FLEURS *test*
split and their own scorer, so these figures cannot be set against our 28.2%.

| model | licence | size | FLEURS Hindi | Lahaja (Hindi accents) | MUCS (Hinglish) | Svarah (Indian English) |
|---|---|---|---|---|---|---|
| [Shruti Hindi](https://github.com/udgamlabs/shruti) (checked) | Apache 2.0, not gated | 29.5 MB | 19.92 | 26.28 | 35.21 | 22.47 |
| [IndicConformer Hindi](https://huggingface.co/ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large) (checked, full precision) | MIT, original needs a sign-in | 482 MB; int8 138 MB | 11.31 | 13.18 | 64.48 | Hindi only |
| [Koyal-hi-120M](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0) (licence checked) | CC BY 4.0, needs a sign-in | 481 MB | 9.56 | 18.70 | 57.51 | - |

- Shruti on a Galaxy F62 (6 GB RAM, 2 threads): median 1.0 s for a test sentence, 80 MB at the peak (checked, the authors' own file).
- [AksharSTT v4](https://huggingface.co/byteknotlabs/AksharSTT-V4) is close to Shruti (Apache 2.0, not gated: checked) and worth testing beside it.
- A copy of IndicConformer that needs no sign-in is listed by the research, but its page did not answer when checked again.
- Not usable: Meta MMS (non-commercial). SenseVoice and Moonshine have no Hindi.
- Shruti was trained on the MUCS and FLEURS training parts, so those two sets favour it. MUCS itself is share-alike; whether that reaches the model is unclear.
- **Children:** no figure for children's voices was found for any model small enough for the phone. This is the largest gap.

**Next:** score Shruti, AksharSTT, IndicConformer int8 and today's indic-lekhan on the same FLEURS Hindi dev clips with our scorer, then Hinglish and
Indian English, then speed and memory on the OPPO with our language model loaded. Needs Pawan's yes for about 250 MB of downloads.

## Images

| option | what was found |
|---|---|
| Stable Diffusion on a phone | published runs use flagship chips or 6-7 GB of RAM; weights about 2 GB |
| newer small models (SnapGen, MobileDiffusion, Mobile-O, DreamLite) | published runs are on premium phones; some have no weights or no clear licence |
| open picture sets | Noto Emoji (Apache 2.0 / OFL), Twemoji (CC BY 4.0), OpenMoji and Mulberry (CC BY-SA 4.0), Openclipart (CC0), Servier Medical Art (CC BY 4.0), Wikimedia Commons (licence for each file) |
| diagrams in code | SVG or Lottie with separate Hindi and English labels: exact, tiny, works for every class |

- Kindergarten to Class 5: emoji and symbol sets. Classes 6-10: SVG diagrams, then Commons and Servier pictures picked one by one.
- Do not use: ARASAAC (non-commercial), unDraw (forbids packs). StoryWeaver stays parked.
- A missing picture can be made on the PC, checked by a person and shipped as a normal file.
- The pictures and screens belong to the app (Mac side); the PC can prepare the pack and its credits.

## Downloaded for the comparison (20 Dec 2026, not run yet)

All without a sign-in, 220 MB together, every file's hash checked against Hugging Face. They are in `C:/workspace/AnuLM/data/models/asr_compare`, outside git.

| model | source and version | licence | size | runs in |
|---|---|---|---|---|
| Shruti Hindi | udgamlabs/Shruti-ONNX, a15d53d4, `hi/sherpa-onnx` | Apache 2.0 | 53 MB | sherpa-onnx, which the app already has |
| AksharSTT v4 | byteknotlabs/AksharSTT-V4, dc56f031 | Apache 2.0 | 29.5 MB | Cactus's own engine: a new library in the app; it reports usage unless switched off |
| IndicConformer Hindi int8 | daxpatel235/sherpa-onnx-indicconformer-hi-ctc-int8, a8ffc136 (a converted copy of AI4Bharat's model) | MIT | 138 MB | sherpa-onnx |

## Result of the comparison (20 Dec 2026)

`mobile/speech/bench_asr_models.py`, this PC's processor, 2 threads, with v24 training at the same time (speeds only compare the models with each other). Word errors, lower is better.

| clips | indic-lekhan (ours today) | Shruti Hindi | IndicConformer Hindi int8 |
|---|---|---|---|
| FLEURS Hindi dev (239) | 21.4% | 21.3% | **13.3%** |
| our demo, Hindi (25) | 23.9% | 23.1% | **14.6%** |
| our stress, Hindi (52) | 46.0% | 48.7% | **30.5%** |
| our demo, English (25) | 100% | **9.5%** | 100% |
| our stress, English (52) | 100% | **26.7%** | 100% |
| speed, times real time | **46.9x** | 14.0x | 21.7x |
| middle clip | **0.17 s** | 0.54 s | 0.35 s |

- indic-lekhan and IndicConformer write Devanagari only, so they cannot do English. Shruti writes English words in Latin letters (152 words in FLEURS, 126 in our stress clips), which counts as errors against Devanagari references, so its Hindi figures are somewhat too harsh.
- IndicConformer and Shruti were run on finished recordings; indic-lekhan streams.
- AksharSTT v4 was not scored: its runtime (cactus-needle 3.2.8) asks for an engine file, cactus_needle-3.3.3-py3-none-win_amd64.whl, that returns 404.
- Windows Application Control refused sherpa_onnx's library on the first Shruti run and allowed it on every later one.
- Not measured: speed and memory on the OPPO.
