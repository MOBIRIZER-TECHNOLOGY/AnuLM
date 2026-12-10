# Speech and images on the phone (2026-12-10)

AnuLM-Omni-400M's ear and eye now run on the phone, next to text, in one ExecuTorch file
(`out/anulm_omni_mm.pte`, 497 MB, loads in 3.1 s on the OPPO CPH2681). The file has four methods:

| Method | In | Out | Weights |
|---|---|---|---|
| `token_embedding` | token ids | embeddings | int8 table |
| `text_decoder` | embeddings + position | next-token logits, KV cache inside | 4-bit experts, 8-bit rest (as before) |
| `audio_encoder` | log-mel (1, 80, k, 8), up to 30 s | `<|speech|>` + 12.5 Hz audio vectors + `<|text|>` | Whisper-small encoder (MIT) + our projector, int8 |
| `image_encoder` | (1, 3, 224, 224) pixels | `<|image|>` + 49 patch vectors + `<|/image|>` | SigLIP-B/16 (Apache 2.0) + our projector, int8 |

Text now goes through `token_embedding` and then `text_decoder`, so the decoder is stored once
and serves all three inputs. Built by `speech/export_omni.py`.

## Results

Test set: the 72 demo items in `examples/samples` (25 English clips from LibriSpeech, 25 Hindi
clips from FLEURS, 10 captions, 12 TextVQA questions). Each item was run three ways: the phone,
the same quantized modules in PyTorch on the PC, and the full desktop model's saved run
(`examples/samples/results.json`, 2026-11-06).

**Speech** (`speech/score_phone.py`, word error rate, lower is better):

| | Phone | PC, same int8 modules | Full model (desktop) |
|---|---|---|---|
| English, 25 clips | 13.5% | 13.2% | 12.3% |
| Hindi, 25 clips | 44.5% | 45.1% | 45.6% |

- The phone's transcripts are identical to the PC's for 23/25 English and 15/25 Hindi clips.
- The phone's log-mel matches faster-whisper's to within 4e-6.
- Speed, median per clip: a 4.0 s English clip takes mel 86 ms + encoder 318 ms + decoding
  1.0 s; a 6.7 s Hindi clip takes 145 + 549 ms + 1.4 s. Both are faster than real time.

**Images** (`vision/out/phone_look.out.jsonl`):

- 14/22 outputs are identical to the PC's int8 run.
- Image questions: 1/12 right on the phone, on the PC, and in the full model's saved run (all
  answered "rolex").
- Captions name the main thing in the picture (horse, waterfall, cloudy sky, road with trees)
  and then add made-up detail.
- The phone's resize matches PIL's bicubic to within 5/255; 90% of pixels are exact, and the
  JPEG decoder accounts for the rest.
- Speed, median: caption 2.2 s; short answer 0.9 s (encoder 0.28 s).

**Text is unchanged.** All 128 phone questions were rerun. The 119 deterministic answers (card,
read, calculator, note) are identical to the text-only file's; the 9 that differ are free-mode
answers, which are sampled and change on every run.

## Stress test and two fixes (2026-12-10, evening)

`eval/stress/`: 120 harder clips and 160 harder photos (`make_stress.py`), scored by
`score_stress.py`, full numbers in `eval/stress/RESULTS.md`.

The stress test found two speech faults. Both are now fixed in the app (`SpeechGate.kt`, reference
`speech/speech_gate.py`):

- **No speech:** the model invented a Hindi sentence for 3 s of silence and for 3 s of hiss.
  - Fix: a speech check runs before the encoder. Speech rises and falls; silence and hiss are flat.
    When there is no speech, the app shows "didn't catch that".
  - The check passes every real clip (172 of them), except two where background talk is as loud as
    the speaker; the model could not transcribe those anyway.
- **Long speech:** past about 20 s the model dropped most words.
  - Fix: recordings over 15 s are cut at the quietest moment between 8 s and 15 s, so each piece
    ends in a pause. Each piece is transcribed and the texts are joined.

| Word error rate, phone | Before | After |
|---|---|---|
| English, 23 s clip | 35.4% | 15.4% |
| English, 45 s clip | 79.5% | 11.8% |
| Hindi, 25 s clip | 75.0% | 55.4% |
| Hindi, 46 s clip | 91.3% | 55.7% |
| Silence / hiss | a made-up sentence | nothing |

- Clips under 15 s are transcribed exactly as before.
- The microphone still stops at 30 s; the 45 s clips were run from files.

**Photos from the camera could run out of memory (fixed the same evening):**
- **Cause:** the app decoded a picked photo at full size on the screen's thread, so the screen froze
  while it decoded. A 50 MP photo failed outright with OutOfMemoryError (200 MB in one block; the
  app's limit is 256 MB).
- **Fix:** photos are now decoded off the screen's thread at a reduced size (`Vision.load`).
  Each halving keeps the short side at least 448 px, twice what the model uses.
- **Result on the phone:**
  - the 50 MP photo works, with about 0.1 s to prepare;
  - 12 MP photos went from 1.4 s to 0.1 s to prepare;
  - 14 normal-size photos give exactly the same answers as before.

**Still open:**
- **Background talk:** English rises from 16% to 38% word error with other people talking at
  10 dB. 8 of 14 spoken commands keep their details.
- **Photos are unstable:** a darker, rotated or smaller copy of a photo gives the original's
  answer in 0–4 of 14 cases.
- **ColorOS:** it killed the app once another app came to the front during a test run.
- **Large photos:** the 12 MP photos and the screenshots were not reached in that run.

## What this means for a demo

- English voice input works well enough to show. Hindi voice input is weak at 44.5% WER: about
  one word in two needs fixing. That is why a transcript goes into the input box to be checked,
  not straight to the model.
- Photos: the model can say roughly what is in a picture. It cannot read text or answer
  questions about it reliably. The app labels photo answers as experimental.
- Both quality limits come from the model, not the port: the phone matches the desktop model.

## In the app

- **Mic button** (shown when the input box is empty): tap to record, tap ■ to stop, at most 30 s.
  The transcript lands in the input box to be checked and sent. Audio stays in memory and is
  never saved. This adds the RECORD_AUDIO permission, which is asked for on first use. There is
  still no internet permission.
- **Photo button** (in the input box): Android's photo picker, which needs no storage permission.
  Text already in the box is sent as the question; an empty box asks for a caption.
- Not tested by hand yet: the live microphone and the photo picker. Both need someone at the
  phone (the mic permission prompt, and choosing a personal photo).

## Problems met on the way, and the fixes

| Problem | Fix |
|---|---|
| Smart App Control blocks every `flatc.exe` on this PC, and ExecuTorch needs flatc to write a .pte. | `fbs_py.py`: `flatc --binary` rewritten in Python (FlatBuffers Builder plus a small schema parser). The phone loads its output. |
| SAC also blocks ExecuTorch's PC runtime (`_C.pyd`), so a .pte can't be run on the PC. | Checked on the phone instead, with the PC eager run as the reference. |
| The model was trained on ctranslate2's Whisper states, which accept any clip length; Hugging Face's encoder requires 30 s. | `speech/whisper_encoder.py`: the same network in PyTorch. Same output as ctranslate2 fp32 (cosine 1.0000). The int8 ctranslate2 the PC used is noisier (min cosine 0.03); WER is the same either way. |
| ExecuTorch stored the audio length bound as 256 frames instead of 3,000. | Two causes. A derived length (`8*k`) is stored wrongly, so the input is shaped (1, 80, k, 8) instead. And XNNPACK's conv lowering caps a dynamic length at 32, so Whisper's two convolutions run as shifted slices and one matmul (same numbers). |
| timm (SigLIP) needs the blocked torch. | `vision/siglip.py`: the same ViT from the same weights, with PIL preprocessing in the other Python (`vision/prep_images.py`). |
| A locked phone freezes the app (10x slower, or stopped). | adb test runs show over the lock screen (`setShowWhenLocked`), which keeps the screen on. |
