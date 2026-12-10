# AnuLM Android app: production readiness (v0.3.0, 2026-12-10)

What is in place, how it was checked, and what is still needed before a public release.

## In place

**Privacy and safety**
- **No INTERNET permission.** The model, the knowledge pack, speech and photos all run on the phone.
- **The agent cannot act on its own.**
  - No CALL_PHONE, SEND_SMS or READ_CONTACTS permission. Calls, messages, alarms and reminders open
    the phone's own screen, filled in, for the person to finish.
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
- Without a PC: the "model not found" screen has **Choose model file**. It copies the .pte (and
  .json) from phone storage, checks the ExecuTorch header, copies to a temporary name and renames,
  so a failed copy leaves nothing half-written.
- With a PC: `adb push`, as before.

**Build**
- `versionName 0.3.0` / `versionCode 3`.
- Release signing is read from `android/keystore.properties`, which is git-ignored, as are `*.jks`.
  Without that file the release APK is signed with the debug key: fine for testing, not for a store.
- R8 is off on purpose: ExecuTorch and fbjni look up Java classes by name from native code.
- Android lint (release): 0 errors, 7 warnings. The warnings are newer library versions, target API
  35 vs 36, and no x86_64 build for ChromeOS.

**Tests**
- **JVM unit tests** (`gradlew testDebugUnitTest`, `AgentTest`, 5 tests):
  - the Kotlin planner against 220 golden plans from `agent.py`;
  - safety questions are never acted on;
  - phone-number parsing;
  - reminder times (later today, past means tomorrow, "tomorrow" alone means 9:00).
  - The test was shown to fail when a golden plan is changed.
- **In-app self-test** (About → self-test):
  - the model's next words match the PC;
  - knowledge-pack plans match the PC;
  - agent plans match the PC.
- **On-phone checks** (debug build, see the eval docs):
  - text answers: the 128 eval questions all still take the unchanged answer path (checked with the
    planner); the last full phone run of them was before the agent was added;
  - speech WER en 13.5% / hi 44.5%;
  - photos;
  - agent plans 220/220 with the phone's own model.

## Still needed before a public release

1. **A release keystore**, kept safe: losing it means no updates.
2. **Delivering the model** (497 MB, well over Google Play's base download limit). Options:
   - Play Asset Delivery with an install-time asset pack, which needs no INTERNET permission in the
     app;
   - keep "Choose model file" for sideloading.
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
7. **Library updates** (Compose BOM, activity, lifecycle) and target API 36, each followed by a full
   test run.
8. **iOS:** not started (needs a Mac).
