# Production readiness: app, SDK, model, packs, on-device memory

Checked 2026-12-17 on branch `agent-distill` (worktree `AnuLM-clean`), on this PC and the emulator
`emulator-5554` (the OPPO was not used). Each item is **DONE**, **PARTLY** or **MISSING**, with one line of
evidence. Paths are under `mobile/android/` unless they start with `docs/`, `edtech/` or `.github/`.

**Count: 40 DONE, 19 PARTLY, 10 MISSING** (69 items).

Fixed in this pass: R8 minify + resource shrinking for release (keep rules for every native binding),
release builds drop `Log.v/d/i` (one of them printed the child's spoken question), and a local crash log
with a note on the next start. Details under each section; what only Pawan can do is at the end.

## 1. Crashes and offline fallbacks

| Item | State | Evidence |
|---|---|---|
| Uncaught crashes are recorded, not lost | **DONE** (new) | `app/.../CrashLog.kt`: writes `files/crash/crash_<time>.txt` (last 5), class names + frames only, no exception messages; chains to Android's handler. Installed in `MainActivity.kt:25`. Checked on the emulator release build: `am crash ai.anulm.mobile`, restart shows "AnuLM closed unexpectedly last time. Sorry!" |
| Crash text holds no child data | **DONE** (new) | `CrashLogTest.traceHasNoExceptionMessages`: a name, phone number and question in the messages never reach the file |
| Crash reports reach the developers | **MISSING** | by design nothing is sent; the file is read with `adb` on a test phone. A "share crash report" button the child/parent presses would be the offline-friendly way (needs a decision, see Needs Pawan) |
| No model on the phone | **DONE** | `ChatViewModel.kt:348` `Load.Missing` -> download card; the study home, Learn and pack answers work without it. Emulator release build, model set aside: home, Maths, chapter 1, Learn step 1 and a pack answer ("From the knowledge pack ... on this phone · 0.0 s") all shown |
| Model fails to load | **DONE** | `ChatViewModel.kt:391` `Load.Failed(e)`; `Ui.kt:300` shows "Could not load the model"; `KidShell.kt:184` keeps the kid app usable |
| No meaning-search model (embedder) | **DONE** | `Embedder.kt:75-84` `runCatching ... getOrNull()` -> keyword search (FTS5); `Embedder.kt:67` checks the runtime exists |
| Corrupt or unreadable study pack | **DONE** | `StudyPack.kt:258-262` and `Catalog.kt:98-101`: each pack read in `runCatching`, a bad one is skipped and the rest load |
| Pack search store half-built after a crash | **DONE** | `anulm-sdk/.../rag/PackStores.kt:13`: writes `<name>.part`, renames only when complete |
| Full storage: model download | **DONE** | `anulm-sdk/.../ModelDownloader.kt:99-101` refuses with `NO_SPACE` before starting (needs size + 64 MB margin, `ModelStore.kt:23`); kind message `ChatViewModel.kt:235` |
| Full storage: chats, memory, notes | **PARTLY** | writes go to `.tmp` then rename (`ChatStore.kt:35`, `MemoryStore.kt:157`, `Tools.kt:293`) and callers swallow the error (`ChatViewModel.kt:175`, `:1135`, `Assistant.kt:157`), so no crash; but the child is not told "could not save", and `MemoryStore.kt:159` deletes the old `memory.json` when a rename fails |
| ONNX Runtime loads at every app start | **MISSING** (found now) | onnxruntime-android 1.32 merges a `ContentProvider` `ai.onnxruntime.TelemetryInitializer` (merged manifest line 187) that `System.loadLibrary("onnxruntime")` before any app code. On the x86_64 emulator this SIGSEGVs in `libonnxruntime.so` at start, debug and release alike (`logcat -b crash`), which is why the emulator needs `-PnoOnnx`. On the phone it costs start-up time and memory even when meaning search is off. Fix: one line in `AndroidManifest.xml` (not in this pass's files): `<provider android:name="ai.onnxruntime.TelemetryInitializer" android:authorities="${applicationId}.onnxruntime_telemetry_initializer" tools:node="remove" />` |
| ANR safety: model/pack work off the main thread | **PARTLY** | model, packs, OCR and downloads run on `worker`/`Dispatchers.IO` (`ChatViewModel.kt:294`, `:333`, `:418`); no StrictMode or ANR test was run |

## 2. Model download and update

| Item | State | Evidence |
|---|---|---|
| SHA-256 check of every downloaded file | **DONE** | `ModelDownloader.kt:128-131`: mismatch deletes the part and fails with `CHECKSUM`; manifest pins 64-hex sums (`:21`) |
| Pinned, immutable source | **DONE** | `assets/model_manifest.json`: Hugging Face URLs pinned to commit `740024a...`, size + sha256 per file |
| Resume after a broken download | **DONE** | `ModelDownloader.kt:81-84`, `:112-126`: `.part` + HTTP Range, retries with back-off |
| HTTPS only | **DONE** | all manifest URLs are `https://`; targetSdk 36 blocks cleartext by default (no `usesCleartextTraffic`) |
| Mobile-data warning | **DONE** | `ACCESS_NETWORK_STATE` (`AndroidManifest.xml:9`) for the warning before the 508 MB download |
| Keep the previous model on update | **PARTLY** | the old `anulm.pte` stays usable until the new one is verified (`ModelDownloader.kt:132-136` deletes it only after the checksum passes), but it is then deleted: no rollback copy (`anulm.v<N>.pte`) on a child's phone, only on dev phones by hand |
| Model update check (new version available) | **MISSING** | the manifest is in the APK; a new model needs a new app build. Fine for an offline app; write it down as the update path |
| Model and app compatibility check | **PARTLY** | `anulm.json` travels with the `.pte`; no version field is compared against the app before loading |

## 3. On-device storage and privacy (memory, chats, people)

| Item | State | Evidence |
|---|---|---|
| Memory, chats, people, notes in private storage | **DONE** | `files/memory.json` (`ChatViewModel.kt:1131`), `files/chats/` (`ChatStore.kt:17`), `files/people.json` (`Memory.kt:177`), `files/notes.json` (`Tools.kt:272`), `files/reminders.json`: app-private, not readable by other apps |
| No cloud backup or device transfer | **DONE** | `android:allowBackup="false"` (`AndroidManifest.xml:28`) and `res/xml/data_extraction_rules.xml` excludes every domain for cloud and device transfer |
| Nothing the child types/says/photographs leaves the phone | **PARTLY** | the app's own code only downloads (model, ASR, embedder manifests); but ONNX Runtime 1.32 ships a telemetry HTTP client started at launch (`ai.onnxruntime.telemetry.HttpClient`, see section 1). What it sends was not measured (the emulator cannot load it, the OPPO was off limits): remove the provider, then confirm with `dumpsys netstats` on the phone |
| Child can delete chats | **DONE** | "Delete all chats" with a confirm dialog (`Ui.kt:1556-1563`, `ChatViewModel.kt:196`); single chat delete (`ChatViewModel.kt:191`) |
| Child can delete remembered facts | **PARTLY** | by voice/text only: "forget everything" / "सब कुछ भूल जाओ" and "forget that ..." (`StudyMemory.kt:43-53`, `:111-112`); no screen |
| Child/parent can **see** what is remembered | **MISSING** | no screen lists `memory.json` facts and diary, or `people.json`; Settings (`SettingsScreen.kt`) has none. Suggest a "What AnuLM remembers" page with delete per item and "delete everything" (facts, diary, people, chats, notes) |
| Delete the study diary and saved people | **MISSING** | `MemoryStore.clear(Kind.EPISODE)` exists (`MemoryStore.kt:87`) but nothing calls it; `People` has no delete (`Memory.kt:176-196`) |
| Model and embedder files on shared storage | **PARTLY** | `getExternalFilesDir` (`ModelStore.kt:25`, `Embedder.kt:87`): app-specific, but on Android 8-10 readable by apps with storage permission. They hold no personal data, so acceptable |

## 4. App size and speed

Measured on this PC (same code, `--offline`):

| Build | APK size | dex (raw) | Notes |
|---|---|---|---|
| debug (`app-debug.apk`) | 133.8 MB (133,806,019 B) | 3 dex, ~49 MB | not for children |
| release, no R8 (before) | 109.8 MB (109,818,686 B) | 49.4 MB raw, 13.7 MB packed | |
| **release, R8 + resource shrinking (now)** | **97.9 MB (97,871,239 B)** | **4.7 MB raw, 2.2 MB packed** | -11.9 MB (-11 %) vs release before, -35.9 MB vs debug |
| release, R8, `-PnoOnnx` (emulator) | 34.9 MB (34,877,642 B) | | shows what the two ONNX libraries cost |

| Item | State | Evidence |
|---|---|---|
| R8 minify + resource shrinking in release | **DONE** (new) | `app/build.gradle.kts` release block; `app/proguard-rules.pro`; `anulm-sdk/consumer-rules.pro`. Release installed on the emulator: onboarding, study home, subject, chapter, Learn, pack answer, crash note all work, `logcat -b crash` empty except the forced test crash. Not yet run with the ONNX libraries on an arm64 phone (the emulator needs `-PnoOnnx`): the first OPPO release run must try meaning search, Hindi voice and a page scan (their packages are kept whole, so the risk is low) |
| R8 mapping kept per shipped build | **PARTLY** | `app/build/outputs/mapping/release/mapping.txt` (50 MB) is made; nothing archives it. Copy it next to every APK that is given out, or crash lines cannot be read |
| Native libraries (now 85 % of the APK) | **PARTLY** | `libonnxruntime.so` 36.3 MB + `libsherpa-onnx-jni.so` 26.5 MB (it links its **own** ONNX Runtime: two copies), `libmlkit_google_ocr_pipeline.so` 11.1 MB, `libexecutorch.so` 9.1 MB. Biggest saving left: sherpa-onnx's shared-ORT build reusing `libonnxruntime.so` (about -20 MB, needs a different AAR = a download), or an ORT "mobile" minimal build with only the embedder's ops |
| Only arm64 shipped | **DONE** | `abiFilters += "arm64-v8a"` (`app/build.gradle.kts`) and x86 excluded |
| Model outside the APK | **DONE** | 508 MB `.pte` via asset pack (`model_pack`, `assetPacks`) or the checked download |
| Play bundle splits | **PARTLY** | `bundleRelease` + `installBundle` task exist (`build.gradle.kts`); sideloaded APKs (common for schools) get no split, so the 98 MB APK is what a child downloads. `jniLibs.useLegacyPackaging = true` would compress the .so files in the APK (smaller file to share, larger install); not changed |
| Speed on the phone | **PARTLY** | `docs/PHONE_TEST_2026-12-16.md` (OPPO, debug build): cold start 2.2-5.5 s, model ready 2.6-11 s, answer median 6.1 s, PSS 685-768 MB, no slowdown in 15 min. Not yet measured on a release build or a 3-4 GB RAM phone; emulator release cold start `TotalTime` 1.2-3.6 s |

## 5. Battery and background work

| Item | State | Evidence |
|---|---|---|
| No wake locks | **DONE** | `grep WakeLock` over app and SDK: none |
| Screen kept on only while the app is open | **DONE** | `FLAG_KEEP_SCREEN_ON` on the activity window (`MainActivity.kt:34`): released when the app leaves the screen |
| Background work | **DONE** | no services running in the background, no WorkManager/JobScheduler; reminders use inexact `AlarmManager.setWindow` (`Reminders.kt:19`, `:50`), re-armed after boot (`ReminderReceiver`, `RECEIVE_BOOT_COMPLETED`) |
| Battery drain measured | **MISSING** | the 15-min session ran on the charger (`PHONE_TEST_2026-12-16.md:22`); a 30-min unplugged run with `dumpsys batterystats` is still to do |
| Heat | **DONE** | same test: thermal status 0, CPU 35-37 °C |

## 6. Tests and CI

| Item | State | Evidence |
|---|---|---|
| JVM unit tests (app) | **DONE** | `:app:testDebugUnitTest`: 239 tests, 0 failed (235 before + 4 new `CrashLogTest`) |
| JVM unit tests (SDK) | **DONE** | `:anulm-sdk:testDebugUnitTest`: 99 tests, 0 failed |
| Python tests | **DONE** | `pytest -q tests` (CLAUDE.md); last full run in `docs/PHONE_TEST_2026-12-16.md` |
| CI runs the Android tests | **MISSING** | `.github/workflows/tests.yml` runs only Python (ruff, `tests.test_model`, pipeline tests, a 50-step train, `tools.smoke`); no Gradle job. The app tests need `app/libs/sherpa-onnx-*.aar` (not in git) to compile, so a CI job also needs that AAR fetched or the sherpa source set made optional |
| Release build checked automatically | **MISSING** | R8 bugs show only in release; no test installs a release build. `CrashLogTest.releaseRulesKeepNativeBindingsAndDropInfoLogs` guards the keep rules, the emulator run here was by hand |
| On-device checks | **PARTLY** | `mobile/eval/check_all.py` (plans, agent, answers, speech, photos) runs on the OPPO with a debug build only (dev intents are debug-only by design, `MainActivity.kt:37-41`) |

## 7. Logging without personal data

| Item | State | Evidence |
|---|---|---|
| Release drops info/debug logs | **DONE** (new) | `proguard-rules.pro` `-assumenosideeffects class android.util.Log { v, d, i, isLoggable }`. Checked in the release dex: "LIVE timing", "STUDY ", "meaning search: " are gone; the emulator's release logcat shows no `AnuLM` info lines |
| Child's spoken question in logs | **PARTLY** (release fixed) | `ChatViewModel.kt:694-696`: `Log.i("AnuLM", "LIVE timing ... heard=\"$text\" ...")` prints what the child said. Release now drops it; the source line should also be gated on `BuildConfig.DEBUG` (ChatViewModel.kt is being edited by another agent, left alone) |
| Demo/study runs logging answers | **DONE** | `ChatViewModel.kt:1114`, `:1419-1457` (`DEMO ... q=... text=...`): only reachable from debug-only dev intents (`MainActivity.kt:37-41`) and dropped in release |
| Warnings/errors | **PARTLY** | `Log.w/e` stay in release with exceptions (`ChatViewModel.kt:267,271,460,635,854,929`, `Embedder.kt:84`); none prints user text, but `ChatViewModel.kt:635` prints `e.message` and `:391` shows `e.toString()` in the UI |
| Names, phone numbers | **DONE** | no log line prints `People`/contacts; `DevTools.kt:126` (reminder id, alarm time) is debug-only |
| Crash files | **DONE** | no messages, see section 1 |

## 8. Licences and notices

| Item | State | Evidence |
|---|---|---|
| Data/source licence manifest | **DONE** | `edtech/licences.json` (`sources`, `avoid`), checked by `python -m anulm.data.licences check` |
| Project NOTICE (training data provenance) | **DONE** | `NOTICE`, `LICENSE` (MIT) at the repo root |
| Gemma terms notice | **PARTLY** | `assets/NOTICE_gemma.txt` is in the APK and the download row says "Gemma Terms of Use" (`Ui.kt:121`); `Embedder.NOTICE` (`Embedder.kt:63`) is never shown and no screen opens the notice file |
| Third-party licences shown in the app | **MISSING** | ExecuTorch (BSD), ONNX Runtime (MIT), sherpa-onnx (Apache-2.0), fbjni/SoLoader (Apache-2.0/MIT), ML Kit (Google terms), SQLite (public domain), sqlite-vec (MIT/Apache), Jetpack Compose (Apache-2.0), Noto Sans Devanagari (OFL, `assets/licenses/OFL-NotoSansDevanagari.txt`): only the OFL file is shipped; no "Open-source licences" screen |
| Speech model credit | **DONE** | `StreamingAsr.kt:138` CC BY 4.0 attribution for the Hindi ASR files |
| Pack content licences | **PARTLY** | packs carry their sources (StudyPack `src`); the app shows "Source" under answers; no single list of pack sources in the app |

## 9. Release build and signing

| Item | State | Evidence |
|---|---|---|
| Signing config from a git-ignored file | **DONE** | `app/build.gradle.kts`: `keystore.properties` (ignored by `mobile/.gitignore:10`) -> `signingConfigs.release`; without it the release is signed with the debug key (local checks only) |
| Real upload/release key | **MISSING** | none exists (correctly: only Pawan should make it, see below) |
| Version code/name bumped per release | **PARTLY** | `versionCode = 3`, `versionName = "0.3.0"`, bumped by hand |
| Release build steps | **DONE** (written here) | 1) `keystore.properties` with `storeFile/storePassword/keyAlias/keyPassword`; 2) `gradlew copyModel :app:bundleRelease` (or `:app:assembleRelease` for a sideload APK); 3) keep `app/build/outputs/mapping/release/mapping.txt` with the build; 4) install the release on a phone and run the study home, Learn, chat, page scan and voice once; 5) `logcat -b crash` empty |
| Debug-only developer modes | **DONE** | every dev intent extra is ignored when `!BuildConfig.DEBUG` (`MainActivity.kt:37-41`, `:63`) |

## 10. Permissions

| Permission | State | Why it is there / evidence |
|---|---|---|
| `RECORD_AUDIO` | **DONE** | voice questions; asked at first use (`LearnUi.kt:195-196`, `LiveVoice.kt:40`); audio stays on the phone (`AndroidManifest.xml:2-4`) |
| `INTERNET` + `ACCESS_NETWORK_STATE` | **PARTLY** | needed for the one-time model/ASR/embedder downloads (`AndroidManifest.xml:5-9`); ONNX Runtime's manifest also adds both and its telemetry client uses them (see section 1) |
| `READ_CONTACTS` | **PARTLY** | "call Ravi" finds the number; asked on first need (`Ui.kt:1016`, `Memory.kt:136`). For a children's study app this is the permission a store reviewer and a parent will question most: consider dropping it from the study build |
| `CAMERA` | **DONE** (not requested) | photos go through the camera app (`ActivityResultContracts.TakePicture`, `Ui.kt:1319`, `LearnUi.kt:529`) into the app's cache via FileProvider, so no CAMERA permission is needed; the merged release manifest has none |
| `SET_ALARM`, `POST_NOTIFICATIONS`, `RECEIVE_BOOT_COMPLETED` | **DONE** | alarms are handed to the Clock app for the person to confirm; reminders the app keeps itself (`AndroidManifest.xml:12-19`) |
| No `CALL_PHONE` / `SEND_SMS` | **DONE** | calls and messages open the dialler/Messages filled in (`AndroidManifest.xml:12-14`) |

## Problems in files other agents are editing now (not changed here)

- `ChatViewModel.kt:696` logs the child's spoken words (`heard="..."`) at info level. Release builds now drop
  it through R8, but gate it on `BuildConfig.DEBUG` in the source as well.
- `ChatViewModel.kt:391` puts `e.toString()` on screen (`Load.Failed`): a raw exception for a child; show a
  plain sentence and keep the detail for the crash/log file.
- `ChatViewModel.kt:635` logs `e.message` of the Hindi speech set-up (paths only today; keep it that way).
- `AndroidManifest.xml` (not in this pass's file list): remove ONNX Runtime's `TelemetryInitializer` provider
  (exact line in section 1). This also makes debug/release builds start on the x86_64 emulator again.
- `anulm-sdk/.../memory/MemoryStore.kt:159`: when `rename` fails it deletes `memory.json` first; on a full
  disk that loses the child's facts. Write, `fsync`, then rename, and leave the old file if the rename fails.

## Needs Pawan (accounts, money, keys, uploads: not done by an agent)

1. **Release signing key**: create the upload keystore on a machine he controls, back it up offline (losing
   it means no updates), and write `mobile/android/keystore.properties`. Agents must never create or see it.
2. **Play Console** (one-time fee) or another store / distribution route (Bihar govt, school sideload via
   APK): the account, app listing, content rating, Families/Designed-for-Families policy for a children's
   app, data-safety form ("no data collected" is only true once the ONNX telemetry provider is removed).
3. **Privacy policy** page at a public URL (required by Play for apps with RECORD_AUDIO/READ_CONTACTS and
   for children's apps): text can be drafted locally, publishing it is his call.
4. **Hosting the model files**: the manifest points at the public Hugging Face repo `toonist/AnuLM-Omni-400M`
   pinned to a commit; any new model upload (and a new pinned commit) is his.
5. **Licence decisions**: NCERT/Bihar Board text permission before any book text is shown; confirming the
   Gemma terms are fine for a children's app; ML Kit terms for a government deployment.
6. **Crash reporting choice**: keep it local-only (now), or add a "send report" button the parent presses
   (needs an address to send to).
7. **Test phones**: a low-end 3-4 GB RAM Android 8-10 phone for speed/memory/battery checks, and an unplugged
   30-min battery run on the OPPO (only he can decide when the phone is free and unplugged).
8. **Downloads to shrink the APK**: sherpa-onnx's shared-ONNX-Runtime AAR (about -20 MB) or an ONNX Runtime
   minimal build; both are new downloads, so they need his OK first.
