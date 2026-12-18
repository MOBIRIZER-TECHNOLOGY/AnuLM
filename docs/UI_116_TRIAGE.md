# UI 116: triage against the code (2026-12-18)

The 116-point UI list (Hindi, written without seeing the code) checked against the Android app at commit
`c5e3184` (batch 1 + point 19). Paths are under `mobile/android/app/src/main/java/ai/anulm/mobile/` unless given.
Effort for PARTLY/TODO: S = hours, M = 1-3 days, L = a week or more.

Status: **DONE** in the app · **PARTLY** some of it exists · **TODO** not there and fits · **DROP** does not fit ·
**DEFERRED** needs model or data work (22, 38, 49, 51, 55, 91, 93, 101, 103).

## Counts

| Status | Count | Points |
|---|---|---|
| DONE | 26 | 3, 6, 7, 8, 9, 12, 17, 18, 19, 21, 26*, 27*, 30, 41, 61, 65, 66, 70, 76, 77, 80, 82, 87, 88, 89, 111 (*as scoped in batch 1) |
| PARTLY | 47 | 2, 4, 5, 10, 11, 13, 15, 16, 23, 24, 25, 31, 32, 34, 36, 39, 40, 45, 46, 50, 52, 54, 60, 64, 67, 68, 69, 71, 72, 74, 75, 78, 81, 85, 86, 90, 95, 96, 97, 98, 99, 106, 107, 108, 109, 110, 112 |
| TODO | 33 | 1, 14, 20, 29, 33, 35, 37, 42, 43, 44, 47, 48, 53, 56, 57, 58, 59, 62, 63, 73, 79, 83, 84, 92, 94, 100, 102, 104, 105, 113, 114, 115, 116 |
| DROP | 1 | 28 |
| DEFERRED | 9 | 22, 38, 49, 51, 55, 91, 93, 101, 103 |

Total 116. Of the TODOs, 94, 114 and 116 are process or docs, not code.

## Point by point

| # | Point | Status | Effort | Evidence / what is missing |
|---|---|---|---|---|
| 1 | Spoken welcome by the mascot | TODO | S | Onboarding.kt has a bobbing "अ" mascot (Mascot()) but nothing is spoken on first open. |
| 2 | Big picture cards that say their name | PARTLY | S | Big cards for language/board/class (Onboarding.kt LangStep, BoardStep, ClassStep). Missing: each card speaks its name on tap. |
| 3 | Own screen before camera/mic permission | DONE | - | Permissions.kt (rememberExplainedPermission, PermissionText.mic), batch 1. |
| 4 | Fun first-time setup | PARTLY | M | Ui.kt:429 LoadingView: "first time" text, MB progress, a card every 5 s. Missing: shown only inside the chat (kid screens show a plain spinner, KidShell.kt:213); no "3 of 5" steps; an interrupted unpack starts over (ModelStore.kt:67 deletes the folder). |
| 5 | One-minute guided first win | PARTLY | S | Demo flows exist (ChatViewModel demoCopy/demoVoice/demoPage). Missing: a guided easy question with a star at the end of onboarding. |
| 6 | Name and avatar, called by name | DONE | - | Onboarding.kt NameStep + AvatarPicker (12 avatars), name optional; KidHome replay greets by name. (Saying the name by voice is not there; minor.) |
| 7 | Skip and change later | DONE | - | SettingsScreen.kt: language, board, class, name, avatar one tap each; "Show the welcome again"; name skippable. |
| 8 | Four bottom tabs | DONE | - | TabScreens.kt:28 KidTabBar (पढ़ो, जाँचो, बोलो, मेरा), Nav.kt TABS. |
| 9 | Biggest "check copy" button | DONE | - | KidHome HeroButton "कॉपी जाँचो"; TabScreens.kt CheckScreen hero. |
| 10 | Today card, one big button, "5 min", ring | PARTLY | S | KidHome TodayCard: one big "आज का पाठ शुरू करो" button and "x of y done". Missing: time estimate ("5 मिनट") and a round progress ring. |
| 11 | "Where you left off" card on top | PARTLY | S | KidHome ContinueCard, but only when there is no today plan; TodayPlan starts from `last`. Missing: not at the top; a half-done copy check cannot be resumed. |
| 12 | Fixed colour and picture per subject | DONE | - | Catalog.kt:30-36 SubjectStyle colours + SubjectArt.kt icons, used on cards, top bars, today card. |
| 13 | Back always works, 1 tap home | PARTLY | S | BackHandler (KidShell.kt:67), 48 dp back in KidTopBar, tab back goes home. Missing: a one-tap Home from deep screens (tab bar hidden there, KidShell.kt:113). |
| 14 | Breadcrumb chip "गणित › अध्याय 3" | TODO | S | Top bars show only the screen title (KidUi.kt KidTopBar). |
| 15 | Mic first in search | PARTLY | S | No search screen; the ask box shows a big mic as its main button when empty (Ui.kt:1473). Missing: mic-first layout (text field is still the big element). |
| 16 | Light home: 5-6 things | PARTLY | S | Home has header + stat chips, hero, 3 tools, today card, English card, tasks card, subject grid (KidHome.kt). The English and tasks cards now duplicate the बोलो/मेरा tabs and can go. |
| 17 | "फिर सुनाओ" on every screen | DONE | - | KidUi.kt ReplayButton in KidTopBar `say`, batch 1. |
| 18 | Karaoke word highlight | DONE | - | Speaker.kt onRangeStart -> `word`; Karaoke.kt, batch 1. |
| 19 | Voice speed slow/normal/fast | DONE | - | Commit c5e3184: Profile.kt speed(), SettingsScreen.kt, Speaker rate, slow default up to class 7. |
| 20 | Long-press any word/button to hear it | TODO | M | No combinedClickable / long press anywhere. |
| 21 | Tap-to-talk mic, wave, auto stop | DONE | - | Ui.kt:137 "सुन रहा है… रुकते ही बंद", VoiceWave Ui.kt:1571, Recorder.kt silence stop. |
| 22 | "Did you say…?" chips, dialect Hindi | DEFERRED | - | Needs model/data. |
| 23 | Name under every icon; familiar pictures | PARTLY | S | Tabs and tool tiles have words. Missing: top-bar icons (settings, language, replay) have no visible word; no custom familiar-object pictures (emoji / Material icons). |
| 24 | Choose or speak instead of typing | PARTLY | S | Learn: options + mic answer (LearnUi.kt:287). Missing: Practice short answers are typed only (LearnUi.kt:473); no letter chips. |
| 25 | Warm "didi" TTS voice, setup help | PARTLY | M | Speaker.voiceFor picks an installed offline hi-IN voice (by latency, not quality); toast says how to add one (KidUi.kt ReplayButton). Missing: prefer the best-quality installed voice; a first-run voice check with a button to TTS settings. |
| 26 | Camera frame + spoken hints | DONE (scoped) | - | Spoken guidance as the system camera opens (ChatViewModel.guideCamera, PhotoQuality.guide). In-app frame not built: no CAMERA permission by design. |
| 27 | Auto capture | DONE (scoped) | - | Dark/blurry reason after a failed read (PhotoQuality.kt). Auto-capture itself is not possible with the system camera; would need CAMERA + CameraX (owner's call). |
| 28 | Big torch button | DROP | - | The system camera owns the torch; the app has no camera view. "Too dark, go near light" already comes after the photo (PhotoQuality DARK). |
| 29 | Auto crop and straighten | TODO | M | No crop/deskew. Do it after the photo (edge find + perspective), no permission. Avoid the ML Kit document scanner: Play-services delivered, new dependency. |
| 30 | Marks on the photo | DONE | - | PhotoMarks.kt (✓ ✗ ? with colour + shape), batch 1. |
| 31 | One correction at a time | DONE | - | Photo: only the first mistake is red, the lines after it grey (PhotoMarks.kt, AFTER); text report already points at the first mistake. |
| 32 | Result spoken with a count | DONE | - | CopyCheck.spoken: "तुमने N में से M कदम सही किए, पहली गलती … अनुमानित अंक"; read after each check when read-aloud is on. |
| 33 | Before and after, side by side | TODO | M | Same question can be re-checked (report says so) but photos are not compared. |
| 34 | Pick the question first | PARTLY | S | Copy check asks for a typed question or photo menu › practice question (ChatViewModel.kt:1062). Missing: chapter → question picker on the Check tab. |
| 35 | "My checks" gallery | TODO | M | Chats keep only a `photo` flag, not the image (ChatStore.kt:52). Needs app-private storage + size display; no permission. |
| 36 | Unsure words marked, tap to fix | PARTLY | S | UNCLEAR lines get an orange "?" on the photo and "(not read clearly: no marks lost)". Missing: wavy underline per word and tap-to-correct. |
| 37 | Own voice vs correct voice | TODO | S | No audio playback anywhere (no AudioTrack/MediaPlayer); recording is kept in memory only. |
| 38 | Phoneme-level hints | DEFERRED | - | Phoneme LoRA. |
| 39 | Three levels instead of % | PARTLY | S | SpeakEnglish.report: 3 tiers (शाबाश / बहुत अच्छे / अच्छी कोशिश), word counts, no %. Missing: per-tier sound/look; the header still counts "sentences said right". |
| 40 | Shadowing, slow then faster | PARTLY | S | "सुनो और बोलो" mode, mic opens by itself (EnglishScreen.kt:41, ChatViewModel.kt:971). Missing: slow first, faster on success (Speaker rate now exists). |
| 41 | Daily-life roleplays | DONE | - | assets/talk_en_v1.json: 8 scenes (friend, class, shop, way, family, day, doctor, weekend). Interview not there. |
| 42 | Tap an English word for Hindi meaning | TODO | M | Only sentence-level Hindi (SpeakEnglish Item.hi, Turn.hi). Needs an openly licensed en-hi word list [content]. |
| 43 | "Too noisy here" | TODO | M | Recorder.kt:43 measures the noise floor but never tells the child; no tap-to-choose fallback. |
| 44 | Path map of lessons | TODO | M | [content] Placeholder path first. |
| 45 | "You paused here" on a timeline | PARTLY | M | Pause count and longest pause (ReadAloud.kt:87, Pron.kt:46). Missing: timeline with marks. |
| 46 | Four buttons after a scan | PARTLY | M | After a scan only a note "ask about it" (ChatViewModel.kt:829); questions-from-page exist in the Practice picker (LearnUi.kt:649). Missing: listen / explain / make questions / hard words row. |
| 47 | Tap a hard word in scanned text | TODO | M | Needs a word-meaning source [content]. |
| 48 | Stroke order + trace | TODO | L | [content] needs stroke data we can redistribute. |
| 49 | Handwriting tips | DEFERRED | - | |
| 50 | Book card with page; "not this" → next passage | PARTLY | M | ReadCard (Ui.kt:966): source title + highlighted passage of our own notes. Missing: page/chapter reference and "ये सही नहीं" → next passage. Show page numbers only, never NCERT/Bihar Board text. |
| 51 | 👍👎 log | DEFERRED | - | |
| 52 | Calm live-voice screen | PARTLY | S | LivePanel (Ui.kt:1509): breathing circle, state in big words, asked + answer. Missing: tap anywhere to cut the answer short. |
| 53 | "हम्म…" after 1 s | TODO | S | No sound player. ToneGenerator or a TTS "हम्म" needs no dependency. |
| 54 | Talk summary card | PARTLY | S | Study diary (StudyMemory.kt, MemoryScreen) and past chats. Missing: "आज तुमने पूछा: …" card. |
| 55 | Answer length chips | DEFERRED | - | |
| 56 | Rest day for streak | TODO | S | Any gap resets (Profile.kt Streak.days, Progress.next). |
| 57 | Child picks daily goal | TODO | S | No goal anywhere. |
| 58 | Effort badges | TODO | S | No badges (grep). |
| 59 | Collection cards per chapter | TODO | M | [content] |
| 60 | Short, skippable celebration | PARTLY | S | Celebrate.kt: STAR 1.2 s, CONFETTI 2.2 s, PARTY 3.6 s (tap closes). Missing: shorter (1 s), only on big milestones (STAR fires on every right step, LearnUi.kt:129), a sound. |
| 61 | No dark patterns | DONE | - | No study notifications, no comparisons, no countdowns; only reminders the child sets (Reminders.kt). Keep this when 62 lands. |
| 62 | Study reminder, default 5 pm | TODO | S | Reminders.kt (AlarmManager.setWindow, boot re-arm) and POST_NOTIFICATIONS already exist; no daily study reminder. No new permission. |
| 63 | Weekly "my progress" story | TODO | M | ProgressScreen has a 14-day calendar only. |
| 64 | Gentle on wrong answers | PARTLY | S | Learn: yellow 💡 retry, "कोई बात नहीं" (Learn.kt:380). Missing: Practice still uses red Bad #C0392B and ✗ (LearnUi.kt:112, 456). |
| 65 | Shipped Hindi font | DONE | - | res/font Noto Sans Devanagari; Theme.kt Devanagari. |
| 66 | 18 sp body, 1.6-1.8 line height | DONE | - | Theme.kt TypeHi bodyLarge 18/32 sp; KidUi.kt fit(). |
| 67 | Only 5 font sizes | PARTLY | S | Material type roles in Theme.kt; about 41 hard-coded `fontSize =` literals remain. |
| 68 | Design tokens | PARTLY | M | Colours central (Theme.kt), no dynamic colour. Missing: spacing and corner tokens (dp literals everywhere). |
| 69 | Contrast 4.5:1 | PARTLY | S | Theme pairs checked (Theme.kt header, docs/BRANDING.md). Missing: audit of white text on subject gradients, tool colours and soft chips. |
| 70 | Dark mode | DONE | - | Settings "Look" bright/dark/phone; Theme.kt Dark; res/values-night. |
| 71 | One illustration style | PARTLY | M | [content] Vector subject icons (SubjectArt.kt); emoji elsewhere. |
| 72 | Mascot with 5 moods | PARTLY | M | [content] Bobbing "अ" mascot (Onboarding.kt Mascot) and AnuBadge; no moods. |
| 73 | Clear, even maths digits | TODO | S | No tabular-figure or digit style. |
| 74 | Clear card edges | PARTLY | S | Soft fills, almost no borders (borders only on unselected choices). |
| 75 | Empty screens that speak and suggest | PARTLY | S | ComingSoon (KidHome), Memory empty items, spoken only via the top-bar replay. Missing: "आज का पाठ करें?" action on each empty state. |
| 76 | Baseline profile | DONE | - | app/src/main/baseline-prof.txt (hand-written, batch 1). `androidx.profileinstaller` comes in through androidx.activity (ProfileInstallReceiver is in the release manifest), so sideloaded installs apply it; release cold start 0.6 s on the OPPO. Not generated by Macrobenchmark. |
| 77 | First screen in 1 s | DONE | - | Batch 1. |
| 78 | Model only when AI is needed | PARTLY | M | Model loads in the background. Missing: study packs / answer bank load inside loadModel (ChatViewModel.kt:369), so Learn/Practice wait for the model (NeedsPack, KidShell.kt:188). Load packs first. |
| 79 | 2-3 GB phones, onTrimMemory | TODO | M | Photo decode is capped (anulm-sdk Vision.sampleSize); no onTrimMemory/ComponentCallbacks. |
| 80 | Downsampled photos | DONE | - | anulm-sdk/.../Vision.kt sampleSize + ImageDecoder target sample size (short side kept ≥ 448). |
| 81 | List keys, stable classes | PARTLY | M | Some keys (TabScreens items key = packId); not audited with Layout Inspector. |
| 82 | App size | DONE | - | arm64 only (app/build.gradle.kts:28), R8 shrink, install-time asset pack `model_pack`. |
| 83 | Slow down when hot | TODO | M | No thermal status read (PowerManager API 29, no permission). |
| 84 | Fewer animations on weak phones | TODO | S | No device-class check. |
| 85 | Storage check | PARTLY | S | Unpack checks free space (ModelStore.kt:71). Missing: plain message; release builds show only the exception class name (ChatViewModel.kt `Load.Failed(e.javaClass.simpleName)`), so a full phone shows "IllegalStateException". |
| 86 | "Works fully offline" badge | PARTLY | S | LoadingView "no internet needed", English header "बिना इंटरनेट", Settings 🔒 card. Missing: in onboarding; "no data cost" line. |
| 87 | Clear "thinking" state | DONE | - | Ui.kt Thinking dots + "इसी फ़ोन पर सोच रहा है…", stop button. |
| 88 | Streamed answer | DONE | - | Streaming messages (Msg.streaming). |
| 89 | Simple error messages with one button | DONE | - | NoteBar with action (Ui.kt ~1400: copy/scan/mic/tts/settings), batch 1. |
| 90 | Work not lost after a crash | PARTLY | M | Nav stack in SavedStateHandle (Nav.kt:157, survives a background kill only), chats persisted, progress saved. Missing: survive crash/reboot; resume a half-done lesson step or copy check. |
| 91 | Honest "not sure" | DEFERRED | - | |
| 92 | Packs phone to phone | TODO | L | Packs live in APK assets; needs a pack import path. Use the system share sheet + file picker (no permission); Bluetooth/Nearby would need new permissions and play-services-nearby. |
| 93 | Gentle refusal card | DEFERRED | - | |
| 94 | Accessibility Scanner each batch | TODO | S | Process, no code. |
| 95 | Hindi TalkBack names | PARTLY | S | TapCard labels via tr() (KidUi.kt); 104 `Icon(..., null)` mostly decorative; not audited. |
| 96 | 200% font without breaking | PARTLY | M | fit() line heights; a debug "fontscale" extra for tests (MainActivity.kt:80). Not verified at 2.0. |
| 97 | Colour-blind safe right/wrong | PARTLY | S | Shapes ✓ ✗ ? with colours (PhotoMarks, options). Missing: hues other than red/green. |
| 98 | One-hand use | PARTLY | S | Bottom tabs. Home hero and today button sit in the upper half. |
| 99 | Captions for every voice | PARTLY | S | Answers shown as text with karaoke. Missing: the top-bar replay reads a `say` text that is not shown. |
| 100 | Respect "remove animations" | TODO | S | No ANIMATOR_DURATION_SCALE check. |
| 101 | Add task by voice | DEFERRED | - | |
| 102 | Task icons and a gentle reminder | TODO | S | TodoScreen: plain text tasks, no kind icons, no reminder per task. |
| 103 | Tasks from a diary photo | DEFERRED | - | |
| 104 | Family section behind a maths gate | TODO | M | Report image shared by the parent's own tap through the share sheet; no permission. |
| 105 | Teacher mode | TODO | L | |
| 106 | Privacy in plain words + "delete all" | PARTLY | S | Settings 🔒 "Everything stays on this phone"; delete memory (MemoryScreen.kt:119) and delete all chats (Ui.kt deleteAll). Missing: one "सब मिटाओ" (profile, progress, chats, memory); a line "photos and voice never leave the phone". Note INTERNET is there for model downloads only (PRODUCTION.md:12). |
| 107 | 200-300 ms transitions, shared element | PARTLY | M | Slide + fade 320 ms (KidShell.kt:86). Missing: card-to-screen shared element; trim to ≤ 300 ms. |
| 108 | Press shrink and haptic | PARTLY | S | pressScale on every TapCard (KidUi.kt). Missing: haptic on tap (only on celebrations, Celebrate.kt:92, and step ticks, Ui.kt:1172). |
| 109 | "Ting" + green glow / gentle shake | PARTLY | S | Star burst + haptic on right. Missing: sound; shake on wrong. |
| 110 | Mascot instead of spinners | PARTLY | M | Thinking dots with AnuBadge (Ui.kt:878). Missing: LinearProgressIndicator spinners in NeedsPack, LoadingView, chat busy bar. |
| 111 | Animation player controls | DONE | - | AnimPlayer.kt ScenePlayer: play/pause, back/next, replay in the engine, step text + narration, sound switch. |
| 112 | Count-up numbers | PARTLY | S | Rings and bars animate (KidUi.kt ProgressRing, FillBar). Missing: numbers count up. |
| 113 | Anonymous on-phone counts + export | TODO | M | Nothing logged for UI events; export via file picker, no permission. |
| 114 | Five-child test each batch | TODO | S | Process, no code. |
| 115 | Screenshot tests + Macrobenchmark | TODO | M | New Gradle dependencies (Roborazzi or Paparazzi; androidx.benchmark macro + a benchmark module). |
| 116 | Design checklist | TODO | S | Doc only. |

## Order for the remaining work

Following the list's own batches, with DONE and DROP points removed.

| Batch | Remaining points | Notes |
|---|---|---|
| 1 Foundation (rest) | 13, 16, 67, 68, 69 | 8, 9, 65, 66 done. |
| 2 Voice and states | none | 3, 17, 18, 19, 21, 87, 89 all done. |
| 3 Copy check | 29, 31, 32, 36 | 26/27 done as scoped, 30 done, 28 dropped. 29 without ML Kit document scanner. |
| 4 Speed | 78, 79, 81, 83, 84, 85 | 76, 77, 80, 82 done. |
| 5 AI answers, live voice | 52, 53, 54, 90 | 88 done. |
| 6 Pronunciation, English | 37, 39, 40, 43, 45 | 42 needs a licensed word list. |
| 7 Home, onboarding | 1, 2, 4, 5, 10, 11, 14, 15, 23, 86 | 6, 7, 12 done. |
| 8 Motivation | 56, 57, 58, 60, 62, 63, 64 | 61 done. 62 uses the existing POST_NOTIFICATIONS. |
| 9 Look and motion | 73, 74, 75, 107, 108, 109, 110, 112 | 70, 111 done. |
| 10 Access and tests | 94, 95, 96, 97, 98, 99, 100, 113, 114, 115, 116 | 115 needs new dependencies. |
| 11 Scan, tasks, family | 20, 24, 25, 33, 34, 35, 46, 47, 48, 50, 102, 104, 105, 106 | 47, 48 need content. |
| 12 Big ones | 92 | Share sheet + import, no Bluetooth. |
| Content-led (placeholders first) | 42, 44, 59, 71, 72 | |

### Needs the owner's OK

- New Gradle dependency: 115 (Roborazzi/Paparazzi, Macrobenchmark module); 29 only if the ML Kit document scanner were used (not advised: Play-services delivered).
- New permission: none of the remaining points if built as suggested. 27/28 (in-app camera, auto-capture, torch) would need CAMERA + CameraX; 92 would need Bluetooth/Nearby permissions + play-services-nearby if not done through the share sheet.
- Content licences: 42, 47 (word meanings), 48 (stroke data), 44, 59, 71, 72 (art). No NCERT/Bihar Board text anywhere (50 shows page references only).

## Unsure

- 15: read as "mic-first ask box" because the kid app has no search screen.
- 32: the copy-check result card may have a read-aloud button on its card; it is not spoken by itself.
- 34: counted the photo-menu practice question as a partial picker.
- 81, 96: need a profiler / 200% run on the OPPO to judge; marked PARTLY from code alone.
- 26/27: counted DONE as scoped by batch 1; the in-app camera parts are effectively dropped by design.
