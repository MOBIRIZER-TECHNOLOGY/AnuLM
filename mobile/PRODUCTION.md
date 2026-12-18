# AnuLM Android app: production readiness (v0.3.0, 2026-12-10)

**Store build:** `gradlew copyModel :app:bundleRelease` makes `app-release.aab` (437 MB), with the
model in an install-time asset pack. `gradlew copyModel installBundle` installs it on a phone over
adb the way Play would (base and splits, plus `model_pack`).

What is in place, how it was checked, and what is still needed before a public release.

## In place

**Privacy and safety**
- **INTERNET only for the model download (Offline mode, 2026-12-16).** The model, the knowledge pack,
  speech and photos all run on the phone. The one network use is the SDK's `ModelDownloader`, fetching the
  files named in `assets/model_manifest.json` and checking their SHA-256; nothing the person types, says or
  photographs is sent. (Before Offline mode the app had no INTERNET permission at all.)
- **The agent cannot act on its own.**
  - No CALL_PHONE or SEND_SMS permission. Calls, messages, alarms and reminders open
    the phone's own screen, filled in, for the person to finish.
  - READ_CONTACTS is declared (manifest line 12): `Memory.phoneContacts` reads names and numbers, read
    only and on the phone, to fill in "message Ravi"; without the permission the list is empty.
    (Corrected 2026-12-18; this line used to say the app had no READ_CONTACTS.)
  - Safety questions are answered, never acted on (`eval/AGENT.md`).
- **Nothing leaves the phone.** `allowBackup="false"` and data-extraction rules exclude everything
  from cloud backup and device-to-device transfer.
- **Private storage.** Notes and reminders are kept in app-private storage, written atomically, with
  Undo / Cancel in the chat.
- **No stored audio.** The mic records to memory only, and the transcript goes to the input box for
  checking.
- **Developer modes are debug-only.** In a release build, the adb test modes (benchmark, logit dump,
  scripts, ASR/photo/agent runs, show-over-lock-screen) are switched off, so no other app can trigger
  them.

**Getting the model onto a phone**
- **Offline mode (APK without the model):** with no model on the phone the app opens on "Offline mode":
  download the model once (resumable, free-space check first, SHA-256 checked, the address and checksums from
  `assets/model_manifest.json` inside the APK). The address is a placeholder until a server is chosen, so a
  release build offers only "Choose model file" until then. A debug build can read a developer manifest
  from the external files folder; `tools/serve_model.py` serves the files from the PC through `adb reverse`.
- **From the store bundle (the normal way):**
  - The model ships in the install-time asset pack `model_pack`. Play installs it with the app, with
    no download code.
  - ExecuTorch needs a real file path, so on first launch `ModelStore` copies the model into
    private no-backup storage: "Setting up the model · first launch only".
  - On the OPPO this took about 4 s, and a fresh install was ready to chat 16 s after the first tap.
    Later launches skip it, and an app update copies it again.
  - Cost: the model is stored twice (the pack and the copy), about 1 GB in all.
- Without a PC or store: the "model not found" screen has **Choose model file**. It copies the .pte (and
  .json) from phone storage, checks the ExecuTorch header, copies to a temporary name and renames,
  so a failed copy leaves nothing half-written.
- With a PC: `adb push`, as before.

**Answers read aloud** (`Speaker.kt`)
- A speaker button sits on every answer. After a question asked by voice, the answer is read on its
  own.
- Only voices installed on the phone are used, and network synthesis is turned off. Google's engine
  otherwise picks a "server" Hindi voice when the Hindi voice data is not downloaded, which would send
  the answer to the internet.
- With no offline voice, the app says how to install one (Settings › Text-to-speech).
- On the OPPO, English reads with an embedded voice. The Hindi voice was not downloaded, so Hindi
  showed the install note.
- Not tested: automatic reading after a real spoken question, because adb cannot speak into the
  microphone.

**Build**
- `versionName 0.3.0` / `versionCode 3`.
- compileSdk and targetSdk 36, Android Gradle plugin 8.10.1, Kotlin 2.2.21, Compose BOM 2025.10.01,
  activity 1.11, lifecycle 2.9.4.
  - The newest AndroidX releases need API 37 and Android Gradle plugin 9.1, a major upgrade left for
    later.
  - After the upgrade, all 118 fixed answers on the phone are identical to before, and the agent's
    plans all match.
- Release signing is read from `android/keystore.properties`, which is git-ignored, as are `*.jks`.
  Without that file the release APK is signed with the debug key: fine for testing, not for a store.
- R8 is off on purpose: ExecuTorch and fbjni look up Java classes by name from native code.
- Android lint (release): 0 errors, 11 warnings. The warnings are the API-37 library versions, a
  newer Gradle, no x86_64 build for ChromeOS, one note that data-extraction rules start at Android 12,
  and four style hints.

**Tests**
- **JVM unit tests** (`gradlew testDebugUnitTest`, `AgentTest`, 9 tests):
  - the Kotlin planner against 281 golden plans from `agent.py`;
  - spoken numbers to digits (English and Hindi), and spoken clock and relative times;
  - the speech check (silence and hiss are not speech) and the long-recording split (pieces at most 15 s, cut in pauses);
  - safety questions are never acted on;
  - talk of a call, message or email about an OTP or PIN is never dialled or drafted;
  - phone-number parsing;
  - reminder times (later today, past means tomorrow, "tomorrow" alone means 9:00).
  - The test was shown to fail when a golden plan is changed.
- **In-app self-test** (About → self-test):
  - the model's next words match the PC;
  - knowledge-pack plans match the PC;
  - agent plans match the PC.
- **On-phone checks** (debug build, see the eval docs):
  - text answers: 128 questions through the app, 118 fixed answers identical to before (the other 10
    are sampled free answers);
  - speech WER en 13.5% / hi 44.5%;
  - photos;
  - agent plans 281/281 with the phone's own model, and 14/14 spoken English commands through the
    phone's speech model;
  - answers read aloud: English with an offline voice;
  - the store bundle: a fresh install, first-launch setup, a question, a command, and a check that
    the release build ignores the developer modes.

## Still needed before a public release

1. **A release keystore**, kept safe: losing it means no updates.
2. **Play Console checks of the bundle.** The asset pack is built and works when installed with
   bundletool, but Play's own size and pre-launch checks have not run on it. Worth considering later:
   a fast-follow pack would avoid storing the model twice, but it needs the Play asset-delivery
   library.
3. **A privacy policy** for the store listing. It is short, because nothing is collected or sent.
   The Data safety form should still declare microphone and on-device notes.
4. **Hand testing on more phones**, at least one 4–6 GB RAM device. Still untested by a person:
   - the live microphone;
   - the photo picker;
   - torch and volume;
   - finishing an alarm, SMS or call in the phone's own app.
5. **Accessibility pass**: TalkBack labels, font scaling to 200%, touch targets.
6. **Quality limits** the app already labels:
   - Hindi speech (44.5% WER), so transcripts are shown for checking;
   - photo answers (1/12 on image questions), marked experimental.
   Both need model work, not app work.
7. **AndroidX releases that need API 37 / Android Gradle plugin 9.1**, when you choose to make that
   jump.
8. **iOS:** not started (needs a Mac).
