# AnuLM hears pronunciation and pauses: plan (18 Dec 2026)

**Answer in short.** AnuLM is already multimodal for audio: the phone model (`anulm.pte`, 508 MB) carries a
Whisper-small audio encoder (int8) whose output goes straight into AnuLM, which writes what it heard. What it
does not do yet is *judge* the speech. The cheapest way to make it catch pronunciation mistakes and pauses uses
what is already on the phone:

1. **Now, no training, no new model (2-3 days):** score each word of the sentence the child was asked to say
   with AnuLM itself: feed the audio, then the expected sentence, and read AnuLM's own probability for every
   word ("goodness of pronunciation"). A word AnuLM finds unlikely given the sound is marked "say it again".
   Pauses and speed come from the audio itself (already in `ReadAloud.pauses`). Cost on the OPPO: 0 MB more,
   about +0.3-0.6 s per sentence (one extra decoder pass over ~15 tokens; the audio is encoded once).
2. **Then, a small training run (about 6-10 GPU hours on the RTX 5070):** teach AnuLM a new task, "write the
   sounds you heard" (phonemes), from openly licensed Indian-accent and standard English speech, so it can say
   *which sound* was wrong ("th" said as "d"). Cost on the OPPO: a LoRA adapter of about 10-20 MB, same speed.

A separate pronunciation model (a wav2vec2-style phoneme recogniser) would add about 100 MB and about 1 s per
sentence on the OPPO, and a second model to keep up to date. Step 1 gets most of the benefit for none of that.

## What is on the phone today

| Part | What | Size / speed on the OPPO |
|---|---|---|
| AnuLM-Omni (~400M MoE) + Whisper-small encoder + SigLIP | one `.pte`; text, audio and image in | 508 MB; English WER 12.9% |
| Hindi ear | indic-lekhan (sherpa-onnx, CC BY 4.0), separate | Hindi WER 23.9% (model's own: 43.1%) |
| Voice out | Android's built-in offline TTS | - |
| Reading printed text in photos | ML Kit Devanagari OCR (offline), then AnuLM | - |
| Pauses, words per minute | from the audio energy (`ReadAloud.pauses`) | already in the app |

## Step 1: pronunciation score from AnuLM itself (start now)

- **How:** the speech prompt is `<|speech|> [audio] <|text|>`; instead of letting AnuLM write freely, give it the
  expected sentence and take, for each word, the average log-probability of its tokens (teacher forcing). Compare
  with the same score on clear speech (a per-word baseline from the phone's own TTS saying the sentence, made once
  per sentence on the phone) so long or rare words are not unfairly marked. A word below the threshold is
  "say it again", with the TTS playing that word.
- **Pauses:** a pause over 0.6 s inside a sentence, and words per minute, from the audio (exists); shown as
  "रुककर बोला" on the word after the pause.
- **Where it shows:** the English section (listen and say, Hindi to English, role-plays) and read-aloud.
- **Code:** `anulm/inference/pron_score.py` (PC, with tests) and a `score_text` method in the export (one more
  method in the same `.pte`, sharing the weights; checked by `export_omni.py --parity`).
- **How we know it works (validation only):** speechocean762 (English read by non-native speakers, with
  word-level pronunciation scores from 5 experts; licence to be checked before download: CC BY 4.0 as published)
  and our own recordings. Target: correlation of the word score with the experts' score, and the share of
  words the experts marked wrong that we also mark (recall) at a false-alarm rate under 10%.
- **Measured on speechocean762 (18 Dec, model v16, `experiments/pron/eval_so762.py`).** Every choice (the feature
  `lp`, the threshold -6.20, the rule "at most 1 good word in 10 sent back") was made on the train half (2,500
  sentences) and frozen in `logs/pron/choice.json`; the test half (2,500 sentences, 15,967 words, 1,220 words the
  experts scored under 6 of 10) was then scored once:

  | test half | AnuLM word score (step 1) | the app's check today (free decode + word match) |
  |---|---|---|
  | correlation with the experts' word score | 0.40 | 0.36 |
  | separates bad words from good (AUC) | 0.86 | 0.80 |
  | bad words caught / good words sent back, at the frozen threshold | 51% / 10.7% | - |
  | bad words caught when as many good words are sent back as today (28%) | 88% | 87% |
  | sentence: correlation with the experts' accuracy / total / fluency (pauses) | 0.44 / 0.45 / 0.55 | - |

  So the step-1 score separates bad words better than today's word match (AUC 0.86 vs 0.80), and at a
  child-friendly 10% false-alarm rate it catches half of the clearly bad words. Adding "the free decode missed
  the word" helps very little (AUC 0.862). Step 2 (phoneme feedback) aims at the other half.
- **Does not slow the 31 Dec work:** no GPU training; the eval runs on the GPU only between training runs
  (TRAINING.lock rule).

## Step 2: AnuLM writes the sounds it heard (after step 1 is measured)

- **New task in the existing task-mix trainer** (`omni_train.py`): `phones=asr:<manifest>` with the target text
  in phonemes (ARPAbet) instead of words, so AnuLM can say which sound was said. The child's phonemes are aligned
  with the expected ones (CMUdict, BSD 2-clause): "th → d", "v → w", "z → j" become specific Hindi tips.
- **Data (openly licensed only; every source goes into `edtech/licences.json` with train / eval flags):**
  - Svarah (AI4Bharat): Indian-accented English, CC BY 4.0: the accents our children have.
  - LibriSpeech clean subset: CC BY 4.0, standard English.
  - speechocean762: kept for validation only.
  - CMUdict: phonemes for the transcripts (BSD 2-clause, CMU; downloaded 18 Dec, data/lexicon/cmudict).
  - Avoid: L2-ARCTIC and other non-commercial sets (CC BY-NC); nothing the app could not redistribute.
- **GPU:** a LoRA run like v16 (2,800 steps, about 4-5 h) plus data prep and scoring: about 6-10 h on the
  RTX 5070, run overnight so it does not block the tool-calling runs.
- **Phone:** the adapter is merged into the same `.pte` as today (the gate input switches it), so about
  +10-20 MB, no extra speed cost.
- **Downloads to ask for first** (licence and size checked on the source page before asking): Svarah (about 3 GB), LibriSpeech clean-100 (about 6 GB), speechocean762
  (about 1 GB).

## Agentic work alongside

Tool choice is 87.0% on validation (Hindi 100%, English 93.1%, Hinglish 71.6%: set_timer read as set_reminder 17,
answer read as unsupported 19). Next run (v17): more Hinglish timer/reminder and answer/unsupported contrasts in
the tool-choice training rows, selected on the same validation set, reasoning kept at 98%+. It shares the GPU with
step 2 by running on alternate nights.

## Order of work

1. Today: step 1 prototype on the PC with v16 (pronunciation score + pause marks), measured on our own clips.
2. Ask for the three downloads; step 1 measured on speechocean762; then on the OPPO in the English section.
3. Overnight runs alternate: v17 (tool choice, Hinglish) and step 2 (phonemes).
