# UI batch 1 (the top 10 of the 116-point list), 18 Dec 2026

Checked on the OPPO (release and debug builds). Screenshots in this folder.

| Point | What was there | What batch 1 did | Seen on the phone |
|---|---|---|---|
| 8 tabs | no bottom bar; many routes off home | 4 tabs पढ़ो / जाँचो / बोलो / मेरा on the four tab screens (`TabScreens.kt`, `NavState.tab`); back from a tab goes home | yes: `home.png`, `check_tab.png`, `speak_tab.png`, `me_tab.png` |
| 9 copy check button | one of four equal tiles | a big green "कॉपी जाँचो" on home and first on the जाँचो tab | yes |
| 17 फिर सुनाओ | speaker on answers and lesson steps only | a speaker in the top bar of every kid screen (home, tabs, subject, chapter, chat, tasks); tap again to stop | yes (turns into stop while speaking) |
| 18 word highlight | none | the word the voice is saying glows (`Speaker.word`, `Karaoke.kt`) on chat answers | yes: `karaoke.png` (English); Hindi not yet seen |
| 65 Hindi font | Noto Sans Devanagari already bundled | nothing to do | — |
| 66 18sp, open lines | Hindi body 16sp | Hindi body 18sp / line 32sp, English 17sp | yes |
| 76/77 start in ~1 s | model already loaded off the main thread; Compose profiles in the APK | app's own start-path profile (`baseline-prof.txt`) | release cold start 0.6 s (median of 5; was 0.7 s; debug build 2.7 s) |
| 87/88 thinking, streaming | already there (dots + "इसी फ़ोन पर सोच रहा है…", text streams with a cursor) | nothing to do | yes |
| 89 errors with one button | kind words, close button only; two mic errors showed raw exception text | one button per note: "फिर फ़ोटो लो", "फिर कोशिश", "सेटिंग खोलो"; raw mic errors replaced | not triggered on the phone |
| 3 own permission screen | Android's box straight away | own explainer before mic, notification and contacts boxes; "सेटिंग खोलो" when Android will not ask again | not seen: the OPPO already has the mic allowed and refuses `pm revoke`; the reminder command went to book search |
| 26/27 camera guidance, auto-capture | system camera app, no guidance | spoken guide as the camera opens; when a photo can't be read, says why (dark or blurry, `PhotoQuality.kt`) | guide not heard on the phone yet |
| 30 marks on the photo | text report only | red/green boxes with ✗/✓ on the child's lines (`PhotoMarks.kt`), shown above the report | yes: `copy_marks.png` |

Not done in batch 1: an in-app camera with auto-capture (26/27) needs the CAMERA permission and CameraX, which the
app has avoided on purpose (PRODUCTION.md); it waits for the owner's OK. A generated (Macrobenchmark) baseline
profile needs a new Gradle module; the hand-written profile gave most of the gain.

Tests: 316 JVM tests pass (new: KaraokeTest, TabNavTest, PhotoMarksTest, PhotoQualityTest).
