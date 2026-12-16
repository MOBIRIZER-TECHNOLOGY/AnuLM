# Phone test, 2026-12-16 (OPPO CPH2681, Android 14, debug build)

The kid study app walked as a Class 6 child (Hindi first, then English), then four robustness tests.
Phone settings changed for a test were put back straight after it (record in the helper's scratch notes):
Wi-Fi 1 / mobile data 1, auto-rotate 1 / user rotation 0, as before.

## Robustness

| Test | How | Result |
|---|---|---|
| No internet | `svc wifi disable`, `svc data disable` (ping: network unreachable) | Whole study flow works offline: home, subject, chapter, Learn (wrong + hint, right + star), chapter chat answer from the Class 6 science pack, Practice marked. Model download screen (`--ez nomodel true`, files untouched): pressing Resume says at once "इंटरनेट नहीं मिल रहा। Wi-Fi या मोबाइल डेटा चालू करके फिर से दबाओ…" in a soft note, no hang, no "mobile data" label when there is no network. Restored: wifi_on 1, mobile_data 1, ping OK. |
| App killed in background | Learn step 2 of maths ch 4, HOME, `am kill`, reopen | Cold start (2.2 s) straight back on Learn step 2 with its star (back stack now kept in SavedStateHandle). |
| Force stop | `am force-stop`, reopen | Starts at home (as it should); chapter shows "4 में से 1 कदम"; "आगे सीखो" goes on at step 2 (finished steps are now saved one by one). Profile, stars, streak kept. |
| Rotation | `cmd window user-rotation lock 1` (`settings put system` is refused on this OPPO), then `lock 0` + `free` | Learn: step, hint and the typed answer ("dhruv") kept after turning both ways (the typed answer was wiped before the fix). Home, subject, chapter, progress, settings, practice, chat, animation all usable in landscape (they scroll). Restored: accelerometer_rotation 1, user_rotation 0. |
| Mic refused | `pm revoke` is refused on this OPPO, so not triggered; code path now shows a kind note with what to do instead | not run on the phone |

## Long session (15 min, continuous)

One app process for 15.6 min, no restart: 27 typed chat questions (English, Class 6 topics) in the kid
"ask anything" chat, and every fourth turn a Learn round (home, maths, chapter 1, Learn, one answer, back to
home, a fresh chat). Metrics about every 100 s (`dumpsys meminfo`, `dumpsys battery`, `dumpsys thermalservice`).
Script: the helper's `long.py`; the phone was on its charger (80 %).

| min | app PSS MB | battery °C | CPU °C | skin °C | thermal status |
|---|---|---|---|---|---|
| 0.0 | 702 | 30.8 | 35.5 | 33.4 | 0 |
| 1.7 | 721 | 30.7 | 34.7 | 32.9 | 0 |
| 3.4 | 685 | 31.1 | 36.3 | 33.4 | 0 |
| 5.2 | 752 | 31.0 | 36.9 | 33.3 | 0 |
| 6.9 | 730 | 31.3 | 35.4 | 33.2 | 0 |
| 8.6 | 738 | 31.3 | 36.3 | 33.0 | 0 |
| 10.4 | 768 | 31.1 | 35.1 | 33.2 | 0 |
| 12.1 | 749 | 30.9 | 35.5 | 33.0 | 0 |
| 13.8 | 730 | 31.0 | 36.2 | 33.8 | 0 |
| 15.6 | 753 | 31.0 | 35.6 | 33.4 | 0 |

- Memory: flat at 685-768 MB (the model is about 500 MB of it); no growth over the session, so no leak found.
  It rises from about 575 MB right after start to about 700-750 MB once the first answers have run, then stays.
- Heat: no throttling (thermal status 0 all through), CPU 35-37 °C, battery 31 °C.
- Answer time (send to answer finished, measured from outside with uiautomator polling, so about +1 s):
  27/27 answered, median 6.1 s (3.4-7.6 s); first half median 6.1 s, second half 6.15 s: no slowdown.
- Learn screen open (tap to first step shown): 2.3-2.4 s every round (9 rounds), including one uiautomator dump.
- App crashes: 0 (`logcat -b crash`, process ai.anulm.mobile).

## Open times (cold start, debug build)

- App start to first frame (`am start -W`): 2.2 to 5.5 s (debug build; the phone was sometimes asleep).
- Model ready in chat after a cold start: 2.6 to 11 s, "model loading" view shown meanwhile.
- Packs ready for a Learn screen after a cold start: about 5 s, up to 15 s on the first start after an install;
  the screen shows "तुम्हारी किताब तैयार हो रही है…" meanwhile.
- Learn screen from the chapter screen, app warm: 2.3 to 2.4 s measured by the script (includes one uiautomator dump, about 1-2 s).
- Sample sheet check: loading indicator, then 5/7. Demo page scan 2.4 s.

## Tests (final build, installed with `adb install -r`)

| Run | Result |
|---|---|
| `:app:testDebugUnitTest` | 215 tests, 0 failed (2 new: back stack saved and read back) |
| `:anulm-sdk:testDebugUnitTest` | 88 tests, 0 failed |
| Python `pytest -q tests` (run with the GPU hidden: `CUDA_VISIBLE_DEVICES=""`) | 418 passed, 35 skipped, 6 failed: the six `test_model.py` torch.compile tests, which fail with a Dynamo device error only because the GPU was hidden (the training run holds it); nothing in them touches the app |
| `--es study learn` | LEARN_RESULT pass=82 fail=0, 47 s |
| `--es study demo` | 5 subjects x 2 languages: 30 sample questions (28 grounded in the pack, 2 calculator), 10 page scans, 10 copy checks, 10 voice turns; 0 crashes, 223 s. Same counts as the 17:42 run before this pass (page-scan and voice answers show the book passage card with no model text, as before). |
| `--es study all` | every step DONE (page scan + 3 questions, copy ok/bad, practice, read-aloud check, 3 English + 2 Hindi live voice turns, Class 10 pack questions, 4 animations), 0 crashes, 88 s |
| `--es ragbench ragbench_queries.jsonl` | DONE; scores identical to the 17:38 run: hybrid chapter top-1 98.6 %, chunk top-3 97.2 %, right 97.2 %, 0/22 off-topic answered; embed median 82 ms |

Seen in the runs, not fixed here (model, not app): "आज क्रिकेट मैच कौन जीता?" gets a made-up FREE answer
instead of "I can't know today's news offline"; "… का एक उदाहरण दो" in a chapter chat returns the chapter's
passage rather than an example.

## Screens

`docs/screens/final/` (360 px wide, landscape 640 px) and `contact.png`: onboarding step 1, home (hi, en),
subject, chapter, Learn step with star, Practice marked, sample sheet check, progress, kid chat empty state
with suggested questions, chat answer with the AnuLM mark, animation, settings, offline download message,
Learn in landscape.
