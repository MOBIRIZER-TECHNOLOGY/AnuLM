# Tool-call training data (Task A)

Built by `mobile/agent/toolcall_data.py`; deterministic (a rebuild gives byte-identical files).
The files are written to `data/omni/toolcall_{train,validation,test}.jsonl`, which is git-ignored.
This folder holds `stats.json` (counts) and `samples.md` (rows to read).

    python -X utf8 mobile/agent/toolcall_data.py      # pyarrow + huggingface_hub; fetches MASSIVE once

## What the model learns

One prompt, one line out:

    प्रश्न: फ़ोन टूल कॉल: wake me up at five am this week
    उत्तर: set_alarm {"time": "five am", "date": "this week"}

- **The tool**: one of 12 phone tools, plus `answer` (a question or chat: the answer path) and
  `unsupported` (needs the internet or another app).
- **The arguments**: each one is **copied word for word from the message**. The app's tested
  parsers then turn a copied "five am", "साढ़े छह बजे" or "nine eight seven…" into a value.
  - The only exceptions are two small enums: flashlight `state` (on/off) and volume `direction`
    (up/down/mute).
- **On the phone**, decoding can be held to the tool names, each tool's keys, and substrings of the
  message. The model then cannot invent a number, a time or a name. Safety checks stay in code.

| Tool | Arguments (spans) |
|---|---|
| set_alarm | time, date |
| set_timer | duration |
| set_reminder | text, time, date |
| call | number, contact |
| send_sms | number, contact, text |
| send_email | address, contact, subject, text |
| flashlight | state (on/off) |
| volume | direction (up/down/mute) |
| datetime, calculator, show_notes (list), add_note (text, list) | |
| answer, unsupported | none |

`contact` ("mom", "राहुल", "the police") is new. Today the app has no contacts access, so a
contact-only call opens the dialler empty. Helplines (police 112, ambulance 108) are mapped by name,
as now.

## Sources (all allow commercial use; nothing written by an AI model)

| Source | Licence | Rows (train / val / test) | What it gives |
|---|---|---|---|
| MASSIVE hi-IN + en-US (Amazon), with its human slot labels | CC BY 4.0 | 8,850 / 3,972 / 5,885 | Real commands with natural phrasing, the tool choice, and times, dates, events, people and list names. Its own splits are kept. |
| Generated here: 140 hand-written templates, Indian names, numbers, times and messages | ours | 4,851 / 335 / 437 | What MASSIVE lacks: phone numbers, timers, message and email text, the torch, Hinglish, and speech-style text (number words, no punctuation, "anulm …", "ज़रा …"). |
| Negatives inside both | | | Talk that is not a command ("I got a call from 98…"); OTP/PIN requests, which are always `answer` (the safety card); payments, cabs, music and weather, which are `unsupported`. |

**Languages (train):** English 7,026, Hindi (Devanagari) 5,859, Hinglish (Roman) 816.

**Tools (train):**
- `unsupported` 4,266 and `answer` 1,153;
- reminder 2,063, email 1,100, alarm 878, note 779, SMS 609, call 589, volume 530, show notes 458,
  timer 441, calculator 395, time 368, torch 72.

## How MASSIVE was mapped

- **`alarm_set` → set_alarm.**
- **`calendar_set` → set_reminder**, with the event name as its text.
- **`email_sendemail` → send_email**, or send_sms when it says text or message. Reading or deleting
  mail becomes `unsupported`.
- **`lists_createoradd` → add_note.** English items are taken by the app's own note rule. Hindi rows
  keep the list name only, because the rule misreads Hindi word order, and no item is better than a
  wrong one to copy.
- **`lists_query` → show_notes.**
- **`audio_volume_up` / `_down` / `_mute` → volume.** `audio_volume_other` ("change the volume")
  is dropped.
- **`datetime_query` → datetime.** With a place or time zone it becomes `unsupported`.
- **`qa_maths` → calculator.**
- **qa_factoid, qa_definition, general_\*, cooking_\* → answer.**
- **Everything else → unsupported:**
  - smart-home lights (the torch is not a smart bulb);
  - looking up or adding contacts;
  - queries and removals of alarms, calendar entries and lists;
  - music, weather, news, travel, food, social, stocks, currency and recommendations.
- **Clean-up:**
  - the wake word "olly" is removed;
  - messages that carry two different answers (MASSIVE noise such as "good night") are dropped;
  - train keeps at most 50 `answer` / `unsupported` rows per MASSIVE intent and language.

## Splits and leaks

- **MASSIVE** keeps its own train, validation and test splits.
- **Generated rows:** one template in five appears only in the test split, so the test checks new
  phrasings, not just new fillers.
- **No overlaps:**
  - no training message equals a validation or test message;
  - none equals any of the app's 281 golden messages (`commands`, `heldout`, `questions`, `safety`,
    `spoken`).
  - Every argument was checked to occur in its message.

## How much of the copied spans the app can read

Measured by `toolcall_data.py` with the app's own parsers (`spoken()`, `find_time`, `find_seconds`,
the phone-number finder):

| Span | Train | Test |
|---|---|---|
| Phone numbers | 100% | 100% |
| Durations | 100% | 100% |
| Times | 93% | 89% |

The parser gaps this data first showed (82% of times) were closed on 2026-12-10, with golden rows
g01–g18 in `spoken.jsonl`:
- "दो बजे", "दो पी.एम.", "noon", "midnight", "quarter to nine", "half past six";
- "eight hundred am", "three hundred and thirty pm";
- Roman Hindi "subah 6 baje", "saade 6", "2 ghante";
- relative times ("in two hours", "अभी से दो घंटे", "डेढ़ घंटे बाद").

What is left is mostly vague parts of the day with no hour ("दोपहर", "morning", "tonight") and
MASSIVE spans that are not times ("after church", "next three days"). As today, an alarm with no
readable time asks for one, and a reminder with no hour is set for the day (9:00).
