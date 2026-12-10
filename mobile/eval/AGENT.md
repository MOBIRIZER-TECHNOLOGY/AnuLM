# Tool calling and the phone agent (2026-12-10)

AnuLM-Omni-400M was never trained to write tool calls or JSON. It was trained to name the intent
of a command: 60 MASSIVE labels (`alarm_set`, `calendar_set`, `email_sendemail`, `weather_query`, …)
after the prompt `प्रश्न: यह किस काम का आदेश है? {m}\nउत्तर:`. The agent builds on that skill and
never asks the model to make up an argument.

## How a message becomes actions

`mobile/agent/agent.py` is the reference; `Agent.kt` is its exact port (checked on 281 golden plans).

1. **Split** "X and Y" into parts when every part is a command ("set an alarm for 6 and remind me at
   9 pm…"). A later part that says "it" ("and add it to my notes") gets the earlier part's result.
2. **Rules** catch explicit commands: timer, alarm, reminder, SMS, email, call, note, torch, volume,
   time. They read the message with spoken numbers turned into digits (see 6).
   English call and SMS rules match only a command that starts with the verb ("Call…", "Please
   text…"), so "someone on a call is asking…" or "I got a message from 98…" is not one. A call or
   message that mentions an OTP, PIN, password, CVV or KYC is always answered with the safety card.
3. **Safety first.** A question that the knowledge pack answers with a checked safety card ("someone
   wants my OTP on a call, what should I do?") is answered, never acted on. A question that a rule
   happened to match ("Call 1800-180-1551 for what?") is answered too.
4. **Exact arithmetic**, as before ("125 times 8" → 1000).
5. **The model** names the intent. Decoding is held to the 60 label names (a few steps, 0.29 s
   median on the phone), so it cannot write anything else. The label maps to a tool. A model-chosen
   tool counts only for a command with its details present: a question is answered. A label for
   something needing the internet (weather, taxi, music) counts only when the message names that
   thing, and then the app says plainly that it can't do it offline.
6. **Arguments always come from rules**: times ("सुबह 7 बजे", "5:30", "9 pm"), durations ("आधे घंटे"),
   phone numbers (10-digit mobiles, 1800 toll-free, and named helplines: police 112, ambulance 108,
   cyber fraud 1930, …), email addresses, message text, note text. The model was never trained to
   write them, and a wrong phone number must not come from a guess.
   - **Spoken numbers** (`spoken()` in agent.py, `Spoken.kt`) become digits first, because speech
     recognition writes words. "six thirty" becomes 6:30, "nine eight seven six…" and "double nine…"
     become 98…, "fifteen percent of two thousand four hundred" becomes 15 % of 2400, and
     "साढ़े छह" / "पौने आठ" become 6:30 / 7:45.
   - Clock words: "noon", "midnight", "quarter to nine" (8:45), "half past six", "eight hundred am"
     (8 am), "दो पी.एम.", Roman Hindi "subah 6 baje" / "saade 6", and "दो बजे" (two, before बजे,
     घंटे or मिनट). "रात 12" is midnight and "रात 2" is 2 am.
   - A length of time with no clock time is read as from now: "in two hours", "अभी से दो घंटे",
     "डेढ़ घंटे बाद" set the alarm or reminder that far ahead. "पांच मिनट पहले" is not one.
   - Messages and notes keep the person's own words, and "लगा दो" stays a verb, not the number two.

## What runs, and who confirms

| Tool | How it runs |
|---|---|
| alarm, timer | Opens the Clock app filled in; the person confirms there. |
| reminder | Opens the calendar app filled in. With no calendar app, the app keeps the reminder itself (a notification, up to 10 minutes late, kept across a restart). |
| call | Opens the dialler with the number. **Never** places the call. |
| SMS | Opens Messages with the text drafted. **Never** sends it. |
| email | Opens the person's mail app with the address, subject and text drafted. They choose the account and press send. |
| torch, volume, time | Runs at once: nothing leaves the phone and nothing is lasting. |
| note, show notes | Runs at once, in app-private storage, with Undo. |
| calculator | Runs at once, exact. |

The app holds no CALL_PHONE, SEND_SMS, READ_CONTACTS or INTERNET permission. Whatever the model
outputs or someone types, the app cannot call, text or send anything by itself. Anything that
reaches another person or the phone's schedule waits for a tap, then for the phone's own screen.

## Results

Three test sets, each in English and Hindi:

| Set | Size | What it checks | Right tools |
|---|---|---|---|
| `agent/commands.jsonl` | 50 | Commands written while building the rules | 50/50 |
| `agent/heldout.jsonl` | 42 | Commands written afterwards, before any further tuning | 40/42 first run; 42/42 after fixes |
| `agent/questions.jsonl` | 128 | The app's eval questions: each must still be answered (7 are sums: calculator) | 113/128 first run; 128/128 after fixes |
| `agent/spoken.jsonl` | 47 | Commands as speech recognition writes them (number words, "to morrow", "reminding me"), Hindi spoken times and digits, email commands, and the clock and relative times found missing while building the tool-call data (g01–g18). Rows give the expected arguments too, not just the tool | 47/47 |
| `agent/safety.jsonl` | 14 | Talk about calls and messages that must not become one ("someone on a call is asking for my OTP"), plus polite commands that must | 14/14 |

- **The first held-out run** found three misses: "Put sugar and tea on the list", "save it as a
  note", and missing arguments for "half an hour", "call 1930" and "SMS 98…: text".
- **The questions run** found eight questions turned into actions:
  - "My phone battery…" matched the call rule.
  - The prefix `email_query` also caught `email_querycontact`, so "How do I make a strong password?"
    and the Aadhaar question became "can't do this offline".
  - "Why is the sky blue?" got `weather_query`.
  All were fixed, and the 128 questions are now golden rows, so a regression fails the unit test.
- **The safety set** came from a miss found by hand on the phone. "Someone on a call is asking for my
  OTP", with no question mark, became a call card (nothing was dialled). The rules were tightened,
  and the case and 13 like it are golden rows.
- **The model alone**, top label mapped to a tool with no rules, gets 43/50 on the first set. The
  rules matter.

**Spoken commands on the phone.**
- 14 English commands were spoken by Windows voices into WAV files, transcribed by the phone's own
  speech model, and planned (`agent/voice/`).
- Before the spoken-number step, 12 of 14 got the right tool, but every time, phone number and spoken
  sum was lost. After it, all 14 are right, with their arguments.
- Where the speech model dropped digits ("nine eight seven six five four one 0"), the SMS or call
  card opens with the number left for the person to type.
- Hindi voice commands have not been tested, because there was no Hindi voice to record them with.

**On the phone** (OPPO CPH2681, int8 model), all 281 golden messages were planned with the phone's
own model labels:

- **Plans:** 281/281 match the PC.
- **Labels:** the model was asked about 102 parts. On 12 the phone chose a different but neighbouring
  label from the PC (for example `qa_factoid` vs `qa_definition`), close calls under int8 rounding.
  No plan changed, because the plan depends only on which family the label is in.
- **Speed:** a label takes 0.29 s median (p90 0.39 s); rule-only plans take about 1 ms.

**Checked by hand on the phone:**
- action cards for: alarm, reminder, call (108 for "call the ambulance"), "can't do this offline"
  (weather), two-step "125 times 8 and add it to my notes" (note saved, listed, then undone), and a
  bad sum ("could not read the sum", and no empty note);
- the reminder button. The phone has Google Calendar and Outlook, so the calendar path ran. The app's
  own reminder path was checked separately (scheduled with AlarmManager, then cancelled).
- the notification permission prompt, answered "Don't allow".

**Not checked by hand:**
- torch and volume, because they would change the phone's state;
- the dialler, Messages and Clock screens themselves (not opened, so nothing was created). Each
  intent was checked to resolve to the phone's app.

## Limits

- **Contacts:** "call mom" opens an empty dialler. Reading contacts would need READ_CONTACTS, left
  out on purpose.
- **Arguments:** rules understand common phrasings only. When a detail is not understood, the card
  says so and the phone's own screen opens to fill it in.
- **Scope:** the model knows 60 MASSIVE intents. A new tool (for example UPI payments) needs rules
  and labels, and a payment would always be a hand-off.
- **Fine-tuning** to write tool calls directly would need training data and a GPU; the label
  approach needs neither and is checkable.

## Re-running

    python mobile/agent/agent.py               # PC: plans all five sets, writes the app's golden file
    gradlew testDebugUnitTest                  # JVM: Agent.kt against the golden plans (AgentTest)
    adb shell am start -n ai.anulm.mobile/.MainActivity --ez agent true   # phone, debug build
    adb pull /sdcard/Android/data/ai.anulm.mobile/files/agent.out.jsonl
