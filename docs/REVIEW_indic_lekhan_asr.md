# Review: indic-lekhan streaming Hindi speech recogniser for the hands-free tutor

Date 2026-12-16. Measured on the PC CPU only (no GPU, a training run held it). Not yet run on a phone.

## Source and licence

- Model: https://huggingface.co/Henil1/indic-lekhan, commit `d13a34654cf84f5db266d3e36737f9f22e1183f4`
  (2026-11-10), ungated, **CC BY 4.0**. icefall Zipformer transducer, 25.8M parameters, causal
  (streaming), one encoder and decoder for hi/ta/te/ur, one joiner per language that only allows that
  language's script. Run with sherpa-onnx.
- Training data (model card): about 1,240 h, Hindi 328 h, from AI4Bharat IndicVoices, Kathbath and
  Shrutilipi (all CC BY 4.0), speed perturbation 0.9/1.0/1.1, 45 epochs.
- Reported Hindi WER / CER on up to 100 IndicVoices `valid` clips (conversational; the author also chose
  checkpoints on this set, so it is optimistic): int8 320 ms 16.0 / 7.2, int8 640 ms 15.4 / 6.9.
- Runtime: sherpa-onnx 2.0.4 (k2-fsa, Apache-2.0), official PyPI wheel on the PC and the official
  GitHub release AAR for Android; it contains ONNX Runtime 1.28.2 (Microsoft, MIT).

Attribution to ship (About / licences screen; also `StreamingAsr.ATTRIBUTION`):

> Hindi speech recognition: indic-lekhan by Henil1 (https://huggingface.co/Henil1/indic-lekhan),
> licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); int8 640 ms files used unchanged.
> Trained on AI4Bharat IndicVoices, Kathbath and Shrutilipi (CC BY 4.0). Run with sherpa-onnx (k2-fsa,
> Apache-2.0) and ONNX Runtime (Microsoft, MIT).

The files are used unchanged, so no "changes made" note is needed; if they are ever re-quantised, say so.

## Files (outside git)

`C:\workspace\AnuLM\data\models\indic-lekhan\` (`SHA256SUMS` there; all match the Hugging Face LFS ids):

| File | Bytes | sha256 |
|---|---|---|
| 640ms/encoder.int8.onnx | 26,600,262 | ff41c925…ee85b9 |
| 320ms/encoder.int8.onnx | 26,601,373 | b164c1c0…cc89d9 |
| {320,640}ms/decoder.int8.onnx (same file) | 1,052,689 | ffd6830a…db4100 |
| {320,640}ms/joiner-hi.int8.onnx (same file) | 781,479 | c78586bd…66d0ed |
| {320,640}ms/tokens.txt (same file, 1,500 BPE pieces) | 20,578 | 7b954984…605c67 |
| README.md (model card) | 3,405 | 259a0106…996151 |

Download for the phone: 640 ms set = **28.5 MB** (`app/src/main/assets/asr_manifest.json`, full hashes).

`C:\workspace\AnuLM\data\models\sherpa-onnx-2.0.4\` (official release v2.0.4, digests match GitHub's):

| AAR | Size | arm64-v8a native libs (uncompressed / in the AAR) | x86_64 |
|---|---|---|---|
| `sherpa-onnx-static-link-onnxruntime-2.0.4.aar` (**use this**) | 42.1 MB | `libsherpa-onnx-jni.so` 26.5 MB / 9.8 MB, nothing else | 29.8 MB |
| `sherpa-onnx-2.0.4.aar` | 58.1 MB | jni 7.0 + c-api 6.5 + cxx-api 1.5 + `libonnxruntime.so` 22.2 = 37.2 MB / 13.9 MB | 41.8 MB |

The APK gains about 26.5 MB on disk for arm64 (native libs are stored uncompressed and page-aligned by
default, minSdk 26), about 10 MB of download size.

## Accuracy and speed (PC, one CPU thread, int8)

Script `mobile/speech/bench_indic_lekhan.py` (measuring only; nothing tuned). Audio fed in 0.1 s pieces
like LiveVoice. Raw rows: `mobile/speech/out/indic_lekhan_{320ms,640ms}.jsonl`. WER with the repo's
`anulm.eval.eval_speech.wer` (same normalisation as the speech check), CER over characters without
spaces. "Current" = the AnuLM-Omni model's own ear (Whisper-small encoder + the 400M decoder) on the
OPPO, from `mobile/speech/out/phone/asr_demo.out.jsonl` and `mobile/eval/stress/phone_asr.out.jsonl`
(the latest `check_all --only speech` reports Hindi 43.1 %, English 12.9 %). References write numbers
as digits ("6 इंच"), both recognisers say words: both lose the same few points there.

| Clips | indic-lekhan 320 ms WER / CER | indic-lekhan 640 ms WER / CER | current (phone) WER / CER |
|---|---|---|---|
| Hindi demo, 25 clips | 25.5 / 12.1 | **23.9 / 11.5** | 44.5 / 31.6 |
| Hindi stress clean, 10 | 29.3 / 14.1 | 28.7 / 14.0 | 51.1 / 36.2 |
| Hindi quiet (-25 dB), 10 | 30.5 / 15.0 | 29.9 / 14.0 | 45.4 / 30.8 |
| Hindi 8 kHz phone line, 10 | 32.8 / 18.4 | 31.6 / 16.1 | 51.7 / 40.2 |
| Hindi babble 10 dB, 10 | 60.9 / 40.5 | 55.7 / 37.3 | 62.6 / 51.6 |
| Hindi babble 0 dB, 10 | 100.6 / 88.5 | 97.1 / 82.7 | 130.5 / 124.5 |
| Hindi 28 s / 46 s | 42.9 / 29.6 | 39.3 / 30.4 | 55.4 / 55.7 |
| English demo, 25 | 100 (Devanagari) | 100 | 13.5 / 5.5 |
| Silence, hiss | no text | no text | no text |

| Speed | 320 ms | 640 ms | current |
|---|---|---|---|
| Real-time factor, PC, 1 thread (median / max) | 0.023 / 0.079 | **0.018 / 0.059** | - |
| Real-time factor, 2 threads | 0.024 (no gain) | - | - |
| Compute after the speaker stops (median / max) | 13 / 79 ms | 11 / 55 ms | OPPO median 2.2 s for a 7-8 s Hindi clip, 8.5 s for 28 s, 16 s for 46 s; emulator ~10 s for 2.5 s while training ran |
| First word on screen, audio seconds into the clip (median / p90) | 1.2 / 1.5 s | 1.5 / 1.5 s | only after the end |
| Text at the last audio chunk = final text | 22/25 | 20/25 | - |
| sherpa endpoint (0.8 s rule) after the clip's end, median / max | 0.36 / 1.05 s | 0.66 / 1.35 s | Vad: 0.7 s |
| Load time | 1.3 s | 1.5 s | - |
| Memory (RSS increase, one recogniser loaded / after decoding) | +82 MB / about +75 MB more with a 2nd recogniser | same | - |

Phone speed is an estimate until measured: a phone core is several times slower than this PC core, so
expect a real-time factor around 0.1-0.2 at 640 ms, which still keeps up with the microphone and leaves
the end-of-turn cost near 0.1 s instead of 2 s.

What it does with other speech (`--extra`, made with the Windows English voice; there is no Hindi SAPI
or OneCore voice on this PC):

- English: "What is the capital of India?" → "वरिष्ठिया फिर वो अव इंडिया". Useless.
- Hinglish read by the English voice: "Mujhe quadratic equation ka formula batao" → "मछली खाजवा लक
  एक्वेशन खा फार्मी वब्बेठायाओ". Hindi-accented English words in real Hindi speech do come out
  transliterated ("इंजीनियर्स", "नेशनल पार्क" in the demo clips), but English sentences do not.
- Spoken commands with background talk (c-v01..14): Devanagari renderings of English, unusable.

## Decision

**Use indic-lekhan (640 ms, int8, Hindi joiner) for hands-free turns when the voice language is Hindi;
keep the model's own ear for English and Hinglish.** Numbers:

- Accuracy: Hindi WER 23.9 % against 44.5 % (CER 11.5 against 31.6) on the same 25 demo clips, and
  better in every stress condition, including 8 kHz audio and long clips (the current path also needs
  15 s cutting; the streaming model does not).
- Speed: the transcript is ready about 10-60 ms of compute after the end of speech, instead of the OPPO's
  ~2.2 s (and ~10 s on the emulator during training). The answer can start that much sooner.
- 640 ms over 320 ms: 1.6 points better WER, 20 % less compute; the first partial comes ~0.3 s later,
  which only affects the words shown while the child speaks. The end of turn is decided by Vad either way.
- Cost: 28.5 MB download, ~26.5 MB of native library in the APK, ~80 MB RAM while live mode is on.
- English / Hinglish: 100 % WER, so routing is by the app's voice language setting (`AsrRoute`), not
  automatic. A Hindi-mode child who speaks an English sentence gets nonsense; see Risks.

## Code (new files only)

- `mobile/android/app/src/main/java/ai/anulm/mobile/StreamingAsr.kt` (builds without sherpa-onnx):
  - `AsrEngine` / `AsrStream`: the seam to the recogniser;
  - `StreamingAsr`: keeps the last 0.5 s while idle, `begin()` on Vad Start feeds it and then decodes
    every microphone chunk, `onPartial` when the text changes, `end()` on Vad End returns the final text
    (`onFinal`), `cancel()`, optional engine endpoint, 20 s cut, `feed(ShortArray)` for raw PCM,
    `decodeMs` / `firstWordAtMs` for the LIVE timing line, `clean()` (drops the `hi>` language token
    that sherpa-onnx 2.0.4 prints), `ATTRIBUTION`;
  - `AsrRoute.streaming(lang, filesReady)`; `IndicLekhanFiles` (names, folder `asr_hi`, `missing()`).
- `mobile/android/app/src/sherpa/java/ai/anulm/mobile/SherpaEngine.kt`: `AsrEngine` on sherpa-onnx's
  `OnlineRecognizer` (file paths, greedy search, CPU, endpoint rule 2 = 0.8 s). Outside `src/main` so
  today's build is untouched; compile-checked with kotlinc 2.2.21 against the 2.0.4 AAR's classes.jar.
- `mobile/android/app/src/main/assets/asr_manifest.json`: the four 640 ms files, pinned URLs, sha256, sizes.
- `mobile/android/app/src/test/java/ai/anulm/mobile/StreamingAsrTest.kt`: 11 JVM tests with a fake
  engine (pre-roll, partials, final, cancel, endpoint, cut, PCM scaling, cleaning, routing, manifest vs
  file names, missing files): 11/11 pass.
- `mobile/speech/bench_indic_lekhan.py` and its results in `mobile/speech/out/indic_lekhan_*`.

## Integration (for the parent)

1. Put the AAR outside git (it is 42 MB; `C:\workspace\AnuLM\data\models\sherpa-onnx-2.0.4\` has it,
   sha256 `0a8a733aeec4da28f0a22375606ee1c7d8b9c7125babd707a9a0d4e3a3975087`), or copy it to
   `mobile/android/app/libs/` and add `app/libs/*.aar` to `.gitignore`.
2. `app/build.gradle.kts`:

   ```kotlin
   android {
       sourceSets["main"].java.srcDir("src/sherpa/java")
       // nothing else: the static-link AAR brings no libonnxruntime.so, so no pickFirst is needed
   }
   dependencies {
       implementation(files(providers.gradleProperty("sherpaAar")
           .getOrElse("libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar")))
   }
   ```
   `abiFilters` stays `arm64-v8a` (the OPPO). Local AAR files are allowed in the app module (AGP only
   forbids them in library modules). R8 is off today; if it is turned on, add
   `-keep class com.k2fsa.sherpa.onnx.** { *; }` (the JNI code reads Kotlin fields by name).
3. Download like the main model: `ModelManifest.parse(ctx.assets.open(IndicLekhanFiles.MANIFEST)…)`,
   `ModelStore.downloader().download(m, File(ctx.noBackupFilesDir, IndicLekhanFiles.DIR), progress)`;
   ready = `ModelStore.downloader().ready(m, dir)`. Offer it with Offline mode or when the voice language
   is set to Hindi.
4. LiveVoice (worker loop), when `AsrRoute.streaming(...)`:
   ```kotlin
   asr.feed(f, n)                                  // first: idle -> pre-roll ring, active -> decode
   var ended = false
   for (e in vad.feed(f, n)) when (e) {
       is Vad.Event.Start -> { asr.begin(); onStart() }
       is Vad.Event.End -> { ended = true; val t = asr.end()
                             if (t.isNotEmpty() && SpeechGate.hasSpeech(e.audio)) onText(t) }
   }
   if (asr.active && !ended && !vad.speaking) asr.cancel()   // Vad dropped a steady noise
   ```
   and `asr.cancel()` where `paused` resets the Vad. Create `StreamingAsr(SherpaEngine(dir, threads = 2), onPartial = …)`
   once per live session (load ~1.5 s) and `close()` it in `stop()`.
5. ChatViewModel: for a text turn skip `a.hear(audio)` and go straight to `ask(text)`; show partials as
   the "hearing" text; add `asr=${decodeMs}ms first_word=${firstWordAtMs}ms` to the LIVE timing line.
6. Measure on the OPPO before switching it on by default: per-chunk decode time on the mic thread (if
   above ~60 ms for a 100 ms chunk, move decoding to its own thread), WER on the demo clips through
   `--es asr` (add an engine switch), RAM with the 500 MB model loaded.

### ONNX Runtime twice in one APK (with the vector-search helper)

- `com.microsoft.onnxruntime:onnxruntime-android` (latest 1.32.0) ships `lib/<abi>/libonnxruntime.so` and
  `libonnxruntime4j_jni.so`.
- The **regular** sherpa-onnx AAR also ships `lib/<abi>/libonnxruntime.so` (1.28.2). Both together fail
  `mergeDebugNativeLibs` ("2 files found with path lib/arm64-v8a/libonnxruntime.so"). `packaging {
  jniLibs { pickFirsts += "**/libonnxruntime.so" } }` builds, but then one ORT serves both and which one
  is picked is not guaranteed; sherpa built against 1.28 usually runs on 1.32 (the C API is backward
  compatible), the reverse is not. Fragile: avoid.
- The **static-link** AAR has ORT inside `libsherpa-onnx-jni.so`: `llvm-readelf` shows its only NEEDED
  libraries are libandroid, liblog, libm, libdl, libc, and it exports no `Ort*` symbols (only the 139
  `Java_` JNI entry points). So no file clash and no symbol clash: both live in one APK with **no
  pickFirst and no exclude**, each with its own ORT version. Cost: a second ORT copy, ~26.5 MB on disk
  (already counted above), and its own thread pool. Its arm64 LOAD segments are 16 KB aligned (fine for
  Android 15 16 KB-page devices).
- Only its 32-bit x86 folder still carries `libonnxruntime.so`; `abiFilters arm64-v8a` drops it. If
  `x86` is ever added, exclude `lib/x86/libonnxruntime.so` from one side or pick the MS one.

## Risks

- **Hindi only**: English or Hinglish sentences become Devanagari nonsense (100 % WER). Routing is by
  setting; a later guard could fall back to `Assistant.hear` when the per-token probabilities
  (`OnlineRecognizerResult.ysProbs`) are low.
- English terms inside Hindi come out transliterated ("एक्वेशन"); whether the AnuLM model and the tools
  understand them (and Hindi number words, "छह", for the calculator) needs a test on study questions.
- No punctuation or digits in the output.
- Tested on read adult speech and TTS, not children; babble at 10 dB still gives 56 % WER.
- Not yet run on the phone: speed, RAM next to the 500 MB model, and the mic-thread timing are estimates.
- Single-author repository with no other users yet; mitigated by pinning the commit and sha256 checks
  (ONNX files are data, not code). The author's dev numbers were also used to pick checkpoints.
- The PC demo/stress clips were used only to measure; nothing was tuned on them.
