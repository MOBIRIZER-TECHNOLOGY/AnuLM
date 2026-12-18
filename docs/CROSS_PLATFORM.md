# AnuLM on iOS, web and school-lab PCs: the plan

Written 2026-12-18 from the code in `mobile/android/` (93 Kotlin files, 19,033 lines). Nothing here
has been built or run on iOS or in a browser; claims marked *(unverified)* need a Mac, an iPhone or
a browser test.

## The short answer (to read aloud)

iOS cannot ship tomorrow. It needs a Mac, an iPhone to test on, and an Apple developer account
(about 99 dollars a year, unless Apple's fee waiver for non-profits or government applies). That
is money, so it is your decision. The good news: the model file should run on an iPhone as it is,
because it uses the same CPU engine (ExecuTorch with XNNPACK) that iOS supports. The work is in
the app around the model. About 40 of our 93 Kotlin files are plain logic that can be shared
with iOS with little or no change. The screens are Compose, and Compose Multiplatform runs on
iOS too, so we keep one codebase in one language. The phone parts (microphone, voices, OCR,
reminders, the call and SMS hand-offs) must be written again for iOS. A full iOS app is about
16 to 20 person-weeks: four to five months for one developer. The order I recommend: first,
share the logic in a new module, which helps every platform and does not break Android. Second,
a school-lab web page that talks to our existing PC server, two to three weeks, because Bihar
schools have PC labs and few children have iPhones. Third, iOS.

## 1. What the Kotlin code is made of

Each file was checked for `import android.*` / `import androidx.*` lines **and** for fully written
names such as `android.content.Context` in the body, plus JVM-only APIs (`java.io`, `org.json`,
`String.format`, `java.time`, `System.nanoTime`), because iOS Kotlin (Kotlin/Native) has no JVM.

| Group | Files | Lines | Moves to |
|---|---|---|---|
| A. Pure Kotlin, no outside dependencies | 7 | 432 | `commonMain` as is |
| B. Pure logic, small swaps or a tangled neighbour first | 33 | 6,352 | `commonMain` after small edits |
| C. Plain JVM I/O or native bridges (no Android, not portable) | 16 | 2,331 | `expect`/`actual` or an interface |
| D. Tied to Android APIs | 18 | 4,370 | `androidMain`; rewrite for iOS/web |
| E. Compose UI | 19 | 5,548 | Compose Multiplatform `commonMain` |

**A (7):** app `HeardCheck`, `PageText`, `Pron`, `Roman`; sdk `AdapterGate`, `RepeatGuard`,
`rag/SqlDb`. They use only the Kotlin standard library (`Pron` uses `kotlin.math.sqrt`) and no class
from another file. Their tests exist: `HeardCheckTest`, `PageTextTest`, `PronTest`, `RomanTest`,
`AdapterGateTest`, `RepeatGuardTest`.

**B (33):** the brain of the app.
- Planner and tools: `Agent` (626 lines, the twin of `mobile/agent/agent.py`), `Spoken`,
  `MultiStep`, `NotesSearch`, `ToolCall`, `AgentCheck`, sdk `Tools`, `decode/ToolCallGrammar`,
  `decode/TokenConstraint`, `graph/Graph`, `graph/AgentGraph`, `graph/RagGraph`.
- Tutor: `Assistant`, `AnswerBank`, `CalcSteps`, `CopyCheck`, `PointCheck`, `Practice`, `Learn`,
  `ReadAloud`, `SpeechGate`, `SpeakEnglish`, `StudyMemory`, `Knowledge`, `Anim`, `Profile`,
  `Progress`, `TodayPlan`, `Vad`, `VecMath`, `GemmaTokenizer`.
- Search: sdk `rag/PackStore`, `rag/EmbedDrift`.

What blocks them is small and repeated: `Math.*` → `kotlin.math`; `"%.2f".format` → a small
formatter; `java.util.Random` → `kotlin.random`; `java.time.LocalDate` / `SimpleDateFormat` /
`Calendar` → `kotlinx-datetime`; `System.nanoTime` → `kotlin.time.TimeSource`; `org.json` →
`kotlinx.serialization.json`; `java.text.Normalizer` (`Learn`, `PointCheck`) → an `expect fun nfc()`;
`ConcurrentHashMap` (sdk `Tools`) → a lock or atomicfu. Three tangles need a split first:
- `Agent` uses regexes and arguments from `Memory` (Android contacts) and `Calc` (inside `Assistant.kt`).
- `NotesSearch` uses `Notes` (inside the Android `Tools.kt`).
- `Assistant.look()`, `Profile.PrefsKeyValue`, `Progress.prefs()` each take one Android type.

Moving the pure halves out of `Memory.kt`, `Tools.kt` and `Assistant.kt` unblocks the planner.

**C (16):** `AnuLMEngine` (ExecuTorch Java API), `BpeTokenizer` (`java.util.regex`), `Mel`
(`java.io.File`, `ByteBuffer`), `MemoryStore`, `ModelDownloader` (`HttpURLConnection`,
`MessageDigest`), `NativeSqlite` (JNI to our own SQLite with FTS5 and sqlite-vec, `src/main/cpp`),
`rag/Pack`, `rag/Search`, `rag/TextNorm`, `Catalog`, `CrashLog`, `Embedder` (ONNX Runtime by
reflection), `GemmaQueryEmbedder`, `StreamingAsr` (seam for sherpa-onnx, `src/sherpa/java/SherpaEngine.kt`),
`StudyPack` (zip + SHA-256), `Todo`. Fix: files, zip, SHA-256 through `okio`/`kotlinx-io` or a tiny
`expect` API; a `ModelRuntime` interface in common code, implemented by `AnuLMEngine` on Android and
by Swift on iOS.

**D (18):** `ChatViewModel` (1,961 lines, an `AndroidViewModel`), `Nav` (`KidViewModel`), `MainActivity`,
`Tools` (app: intents, torch, volume), `Memory` (contacts), `Reminders` (AlarmManager, notifications,
boot receiver), `Speaker` (TextToSpeech), `Recorder`, `LiveVoice` (AudioRecord, echo cancel),
`Ocr` (ML Kit), `ModelStore` (asset pack copy, StatFs), `ChatStore`, `AgentPrefs`, `VoiceTile`
(Quick Settings tile), `DevTools`, `DevRagBench`, sdk `Vision` (Bitmap decode), sdk `rag/PackStores`.
`ChatViewModel` is the biggest job: most of it is logic that should move to a shared view model,
leaving the Android calls behind an interface.

**E (19):** `Ui`, `LearnUi`, `KidHome`, `KidShell`, `KidUi`, `Onboarding`, `Tutorial`, `Celebrate`,
`AnimPlayer`, `ChapterScreen`, `SubjectScreen`, `SubjectArt`, `EnglishScreen`, `MemoryScreen`,
`ProgressScreen`, `SettingsScreen`, `TodoScreen`, `Theme`, `Brand`. Most are portable as Compose
Multiplatform. Android-only bits inside them: `WebView` in `Ui.kt` and `AnimPlayer.kt` (iOS: WKWebView
through `UIKitView`), `BackHandler`, `LocalContext` preferences, `LocalView` window insets in `Theme`.

## 2. The model on each platform

| Platform | Runtime | Model file | Status |
|---|---|---|---|
| Android | ExecuTorch 1.5.1 Java (`org.pytorch:executorch-android`, `anulm-sdk/build.gradle.kts`), XNNPACK, `LOAD_MODE_MMAP` (`AnuLMEngine.kt:23`) | `anulm_omni_onefile.pte`, 508 MB | works, OPPO |
| iOS, step 1 | ExecuTorch iOS frameworks (Swift Package), XNNPACK on CPU | **the same `.pte`** | *(unverified)* |
| iOS, later | Core ML or MPS delegate for some methods | a second, iOS-only `.pte` | *(unverified)* |
| Lab PC | PyTorch through `python -m anulm api` | the checkpoint | works today |
| Browser | ONNX Runtime Web (WebGPU/wasm) or a llama.cpp-style wasm build | a new export | research only |

**iOS, step 1: no export change expected.** `export_omni.py` lowers all four methods
(`token_embedding`, `text_decoder`, `audio_encoder`, `image_encoder`) with `XnnpackPartitioner` (line
345) and uses ExecuTorch's `llama::update_cache` / `llama::custom_sdpa` ops (`anulm_mobile.py`) and
torchao `Int8DynamicActivationIntxWeightConfig` weights. XNNPACK programs are not tied to Android.
The iOS app must link the XNNPACK backend, the LLM custom-ops kernels and the quantized and optimized
kernels, all at **1.5.1**, the version the file was written with *(unverified: which iOS packages
carry these ops)*. First test: the in-app self-test (`golden.json`, next words must match the PC).

**iOS, later.** The partitioner is already chosen per method, so `export_omni.py` could get a
`--target ios-coreml` flag that hands `audio_encoder` (Whisper-small) and `image_encoder` (SigLIP), the
plain conv/transformer encoders, to the Core ML partitioner for the Neural Engine. `text_decoder` stays
on XNNPACK: its MoE routing, custom attention ops and int8-activation weights are unlikely to lower to
Core ML *(unverified)*. It would be a separate file, checked with `--parity` like today.

**Memory on iOS.** iOS stops an app that uses too much memory, at a limit that depends on the
iPhone. Pages of an mmapped read-only file are "clean" and can be dropped by the system, but XNNPACK
repacks weights at load time into memory the app owns *(unverified how much, here)*. To do: measure
peak memory on a real iPhone, ask for the `increased-memory-limit` entitlement, and support only
iPhones with 4 GB of RAM or more at first *(unverified floor)*. Bonus: an app bundle's files are
real files, so the model can be mmapped from the bundle with no first-launch copy. Android stores
it twice (about 1 GB; `PRODUCTION.md`).

**Web: is 508 MB in a browser realistic?** For a demo on a good laptop, perhaps. For a Bihar
school lab, no. Reasons:
- ExecuTorch has no supported browser runtime, so it means a new ONNX export of the MoE decoder and
  both encoders, with their own parity checks (several weeks).
- Every lab PC must download and cache 0.5 GB.
- WebGPU is missing on old PCs, and the wasm CPU fallback on 4 GB machines would be slow
  *(unverified)*.
- A llama.cpp/wasm route would need our MoE architecture added to llama.cpp first.

**The fallback is the main plan for labs:** one PC runs the model, and the others use a browser over
the school's own network:
- `python -m anulm api --host 0.0.0.0 --port 8000` (`docs/DEPLOY.md`) already serves chat, vision,
  speech-to-text (`/v1/audio/transcriptions`), read-aloud (`/v1/audio/speech`) and tools (`/v1/tools`).
- Set `ANULM_API_KEY` so only the lab can use it (`api.py:176`).
- Nothing leaves the school.
- Gaps:
  - api.py has no CORS handling, so the web page should be served from the same server.
  - api.py answers one request at a time *(unverified)*; 30 children at once needs a load test.
  - The tutor features (copy check, read aloud, practice) live in Kotlin, not in api.py.

Two ways to close the last gap:
- (a) Compile the shared Kotlin logic to Wasm/JS for the page.
- (b) Port the needed parts to Python, as was done for the planner.

The planner rule stays as it is: `agent.py` must match `Agent.kt`. Once `Agent.kt` is shared, its
281 golden plans (`AgentTest`) run once in common tests and cover every platform.

## 3. Android-only pieces and what replaces them

| Used today (where) | iOS | Web / lab |
|---|---|---|
| ExecuTorch Android AAR (`anulm-sdk`) | ExecuTorch iOS frameworks | lab PC API |
| ML Kit Devanagari OCR 16.0.1 (`Ocr.kt`) | ML Kit has an iOS SDK with Devanagari (closed Google binary, same results); Apple Vision only if it reads Hindi *(unverified)*; Tesseract `hin` as the open option | Tesseract.js, or OCR on the lab PC |
| Android `TextToSpeech`, network voices off (`Speaker.kt`) | `AVSpeechSynthesizer` (on-device voices; Hindi voice may need a download) | `/v1/audio/speech` (Piper) from the lab PC; browser voices can be online, so avoid them |
| Hindi ear: sherpa-onnx AAR + indic-lekhan int8 (CC BY 4.0, `asr_manifest.json`, ~28 MB) | sherpa-onnx built for iOS from source (it has Swift support) *(unverified)* | sherpa-onnx wasm *(unverified)*, or `/v1/audio/transcriptions` |
| ONNX Runtime 1.32 + EmbeddingGemma q4 (~200 MB, `Embedder.kt`) | `onnxruntime-objc` pod | lab PC, or transformers.js |
| `AudioRecord`, echo cancel (`Recorder`, `LiveVoice`) | `AVAudioEngine` at 16 kHz, voice-processing mode | `getUserMedia` + AudioWorklet (**needs HTTPS** on a LAN address) |
| Own SQLite + FTS5 + sqlite-vec via JNI (`NativeSqlite`, `src/main/cpp`) | compile the same C files into the iOS framework | official sqlite-wasm with OPFS, or server |
| `filesDir`, `SharedPreferences`, no backup | Application Support + `isExcludedFromBackup`; `NSUserDefaults` | IndexedDB / OPFS |
| Install-time asset pack `model_pack` | in the app bundle (an app over 200 MB asks before a cellular download *(unverified current limit)*); or the first-launch download, `ModelDownloader` + `model_manifest.json`; or import from Files/USB. On-Demand Resources is being replaced by Background Assets *(unverified)* | served by the lab PC |
| `AlarmManager` + notifications + boot receiver (`Reminders.kt`) | `UNUserNotificationCenter` calendar triggers (kept over reboot; max 64 pending) | Notification API, page must be open |
| Alarm/timer intent (`Tools.kt:118`) | no public Clock app hand-off; AlarmKit on new iOS *(unverified)*, else a notification | not offered |
| Call `ACTION_DIAL`, SMS `smsto:`, email `mailto:`, calendar insert | `tel:` URL (iOS asks first), `MFMessageComposeViewController`, `MFMailComposeViewController`, `EKEventEditViewController`: all pre-filled, the person sends | not offered on a lab PC |
| Contacts (`Memory.kt`, `ContactsContract`) | `CNContactPickerViewController` (no permission needed) | not offered |
| Torch, volume (`Tools.kt`, camera2, `AudioManager`) | `AVCaptureDevice.torchMode`; apps cannot set volume, show `MPVolumeView` | not offered |
| Quick Settings voice tile (`VoiceTile.kt`) | App Intent / Siri Shortcut or a Control Center control | PWA shortcut |
| Photo picker, `Bitmap`, `ImageDecoder` (`Vision.kt`) | `PHPickerViewController`, `CGImage` | `<input type=file capture>` |
| Show over lock screen, keep screen on (`MainActivity`) | `isIdleTimerDisabled`; no lock-screen mode | Wake Lock API |

iOS limits that matter:
- Only the foreground app may run the model; a long answer stops if the child switches apps.
- No sideloading of `.ipa` files the way Android allows `.apk`. Builds reach children only through
  TestFlight or the App Store. A free Apple ID installs on your own iPhone for 7 days only.
- App Review will check that a 500 MB app with a microphone and contacts explains why.

## 4. UI: Compose Multiplatform or SwiftUI

**Recommendation: Compose Multiplatform.**
- The 19 UI files (5,548 lines) and the view models stay Kotlin.
- A two-person team keeps one language and one design.
- The same UI can later run on desktop (JVM) and in the browser (Wasm).
- Compose Multiplatform for iOS has been stable since 2025.

Costs to watch:
- iOS look and feel is not native.
- VoiceOver support is less mature than SwiftUI's *(unverified for our screens)*.
- Bundle Noto Sans Devanagari (OFL) so Hindi renders the same everywhere.

Native screens still come in through `UIKitView`: photo picker, message/mail composers, WKWebView.
SwiftUI would mean rewriting every screen and keeping two UIs in step forever; not worth it at our
size.

For the lab, start with a plain HTML page served by the PC API, like `site/` today. It is light on
old PCs. Compose for Web (Wasm) only once the shared module exists.

## 5. Steps and effort (person-weeks, one experienced Kotlin developer)

| # | Step | Weeks | Android risk |
|---|---|---|---|
| 1 | `shared` KMP module, move group A unchanged | 0.5 | none: same packages, same tests |
| 2 | Small swaps in group B; split pure parts out of `Memory.kt`, `Tools.kt` (`Notes`), `Assistant.kt` (`Calc`, `look`); move B; JVM tests to `commonTest` | 3 | low: the 281 golden plans and the unit tests guard it |
| 3 | Group C behind interfaces (`ModelRuntime`, files/zip/SHA-256, HTTP, JSON, SQLite) | 3 | low |
| 4 | Split `ChatViewModel`/`KidViewModel` into a shared view model + platform services | 2 | medium: the biggest file |
| 5 | Lab web page on `anulm api` (chat, voice, photo, read-aloud), HTTPS on the LAN, 30-user load test | 2–3 | none |
| 6 | iOS bring-up: Mac, Xcode, ExecuTorch 1.5.1 frameworks, same `.pte`, self-test, speed and memory | 2 | none |
| 7 | iOS platform services in Swift (table in section 3) | 3–4 | none |
| 8 | UI to Compose Multiplatform `commonMain`, iOS fixes (WebView, back, insets, fonts) | 2–3 | medium: screens move |
| 9 | iOS model delivery, privacy labels, TestFlight, testing on 2–3 iPhones, App Review | 2 | none |

- **Steps 1–4 (shared code): about 8.5 weeks.** Useful even if iOS never comes.
- **Lab web: 2–3 weeks.** Can start now, in parallel.
- **iOS on top of the shared code: about 9–11 weeks.**
- **Total iOS-ready: about 17–20 person-weeks.**
- Optional Core ML encoders: +2. In-browser model research: +2–3 for a spike, 6–10 to build, if
  ever.

### The first safe step (step 1), exactly

1. Add `mobile/android/shared/` with the Kotlin Multiplatform plugin, Android target only. Add a
   no-Mac compile check (`wasmJs()` or `mingwX64()` target) so nothing JVM-only slips into
   `commonMain`. Real iOS targets come when there is a Mac. Building klibs for Apple targets on
   Windows is experimental *(unverified)*.
2. `include(":shared")` in `settings.gradle.kts`; `api(project(":shared"))` in `anulm-sdk`, and
   through it the app.
3. `git mv` these 7 files into `shared/src/commonMain/kotlin/` **keeping their packages** (so no
   import in any other file changes):
   - `app/src/main/java/ai/anulm/mobile/HeardCheck.kt`
   - `app/src/main/java/ai/anulm/mobile/PageText.kt`
   - `app/src/main/java/ai/anulm/mobile/Pron.kt`
   - `app/src/main/java/ai/anulm/mobile/Roman.kt`
   - `anulm-sdk/src/main/java/ai/anulm/sdk/AdapterGate.kt`
   - `anulm-sdk/src/main/java/ai/anulm/sdk/RepeatGuard.kt`
   - `anulm-sdk/src/main/java/ai/anulm/sdk/rag/SqlDb.kt`
4. Leave their tests where they are for now; they still see the classes.
5. Check: `assembleDebug testDebugUnitTest`, the on-phone self-test, and
   `check_all.py --only plans,agent,answers`. The APK should behave exactly as before.

Next batch (step 2 start): `VecMath` (`Float.fromBits`), `Practice` (`kotlin.random`),
`SpeechGate` + `ReadAloud` (after `Mel`'s pure maths is split from its file reading), then the
`Agent` group once `Memory`/`Notes`/`Calc` are split.

## 6. More use cases that fit the mission

Built from what is already in the code. All offline, free, Hindi and English.

- **School lab mode.** One PC with the model serves the lab's browsers: tutor, read aloud and
  English speaking for a whole class. A teacher page shows class progress (`Progress`, `StudyMemory`).
  The data stays on the PC.
- **Teacher's copy checking.** Photograph a pile of notebooks; `CopyCheck` / `PointCheck` give marks
  and a list of common mistakes. This saves teachers hours.
- **Board-exam practice.** Licensed CBSE sample papers and our own questions, marked step by step
  (`Practice`, `CalcSteps`), with a countdown plan (`TodayPlan`, `Todo`, `Reminders`).
- **Reading fluency check.** `ReadAloud` + `Pron` give words-per-minute and missed words in
  Hindi and English. The level can be tracked each month, as a teacher would.
- **Speak English.** `SpeakEnglish` and `talk_en_v1` grow into role plays: interview, shop, bank form.
- **Parent voice mode.** A parent who cannot read asks, by voice in Hindi, how the child is doing,
  and the answer is read aloud. Needs better Hindi speech first (44.5% WER today).
- **Scholarship and form help.** The knowledge pack (`Knowledge`, `RagGraph`) answers which
  documents a Bihar scholarship or certificate needs. Facts only from sources we may show.
- **Share packs without internet.** Study packs are zip files with SHA-256 checks (`StudyPack`).
  They can pass phone to phone or lab to phone by USB, Bluetooth or SD card.
- **Low-vision and dyslexic learners.** Everything can be read aloud. Add a large-text mode.
- **Class 6–8.** The class 6 learn packs exist (`Class6LearnPacksTest`); the same app can grow
  downward.

Not in scope while the money rule holds: cloud sync, paid OCR or voice APIs, a hosted web model.
