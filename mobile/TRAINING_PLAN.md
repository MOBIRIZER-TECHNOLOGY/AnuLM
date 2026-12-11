# AnuLM for Indian phone users: status and training plan (2026-12-10)

## 1. What works today (checked on the OPPO CPH2681)

| Feature | Status | Evidence |
|---|---|---|
| Text chat, English and Hindi | works | 128 eval questions; 118 fixed answers identical across builds |
| Checked answers (UPI, scams, Aadhaar…) | works | knowledge pack, safety cards with 1930 |
| **Voice input** | works, push to talk | hold the mic → on-device speech model → words in the input box → send |
| Photos: caption, question | works (weak) | VQA 10.8 % |
| Phone actions (agent) | works, 12 tools | timer, alarm, reminder, call, SMS, email, note, show notes, torch, volume, time, calculator; 281/281 plans; spoken numbers and times understood |
| Answers read aloud | works offline (English); Hindi needs the phone's Hindi voice installed | speaker button; automatic after a spoken question |
| Store bundle | works | install-time asset pack, API 36 |

## 2. What is partial or missing

**Voice commands (14 spoken English commands, Windows TTS voices, phone speech model):**
- The right tool was picked for 12 of 14.
- Spoken numbers are lost:
  - "six thirty" left the alarm time empty;
  - "nine eight seven six…" left the phone number empty, and the speech model also dropped digits;
  - "fifteen percent of two thousand four hundred" was not calculated.
- "Remind me" was heard as "reminding me" and missed.
- Hindi voice commands are untested: this PC has no Hindi text-to-speech voice. Hindi speech recognition has 42 % word error.

**Not built at all:**
- the app speaking its answers back (no text-to-speech);
- translation;
- writing an email or message;
- summarising an SMS;
- languages beyond Hindi and English.

**Function calling:** the model only picks an intent label, and hand-written rules fill in the arguments. The model was never trained to produce a tool call.

**Probe of today's model** (`agent/voice/omni_probe.json`, the app's own prompt):

| Ask | What it did |
|---|---|
| "Translate into Hindi: Where is the nearest hospital?" | mixed English and Hindi, wrong |
| Hindi → English | rewrote the Hindi instead |
| "Write a short email to my manager asking for leave on Monday" | fluent but wrong: says they quit |
| Hindi email to the landlord | answered with the intent label `email_sendemail` |
| "Return JSON for set_alarm…" | wrote broken Python |
| Summarise an electricity-bill SMS | wrong amount (Rs 1200 for Rs 1,240) |

These skills were never in its training mix, and the probe confirms it.

## 3. Quick wins with no training: done 2026-12-10

All three are in the app, in `agent.py` and its Kotlin port, and tested on the OPPO (`eval/AGENT.md`,
`PRODUCTION.md`). Hindi voice commands are still untested.

1. **Spoken numbers to digits** before the rules run:
   - English: "six thirty", "nine eight seven…", "double five", "o";
   - Hindi: "साढ़े छह", "नौ आठ सात…".
   - The 14 voice commands become a golden test set.
2. **Answers spoken aloud** with Android's own on-device text-to-speech (Hindi and English voices ship with most phones; no internet).
3. **Email hand-off**: a `mailto:` card that opens the user's mail app with the recipient and subject filled in, like SMS today. The body is written by the user until phase 4.
4. A **Hindi voice-command test set** recorded by a person (25–50 clips) to replace the missing Hindi voice.

## 4. Training plan

The base model stays AnuLM-Omni-400M. It gets one continued multitask fine-tune that adds new tasks and **keeps the old tasks in the mix**, so chat, speech and intents don't regress: the 2026-10-30 lesson, use `--accum 4`. Everything runs on the RTX 5070 Ti (16 GB, free). The last seven-task Omni fine-tune took about 80 minutes of training; the larger translation data makes this one hours, not days.

### Task A: tool calls (function calling)

**Trained 2026-12-11** (`ckpt_omni_tools.pt`, `mobile/eval/OMNI_TOOLS.md`):
- every release gate passes;
- right tool 80.8% by the model, 84.0% with rules first (rules alone 44.5%);
- exact call 61.2%;
- on the phone, 45/65 commands that no rule recognises.

The app uses it when `anulm.json` has `"toolcall": true`; decoding is constrained (`ToolCall.kt`).

**Data: built 2026-12-10** (`mobile/agent/toolcall_data.py`, `mobile/agent/toolcall/README.md`).
- Rows: 13,701 train, 4,307 validation, 6,322 test.
- Sources: MASSIVE hi-IN and en-US, plus generated Indian examples. Nothing was written by an AI
  model.
- The arguments are copied spans, which the app's parsers turn into values. The output format below
  is final.
- Next: close the parser gaps the data showed, then add the task to the Omni training mix.

**Output format:** one compact line the phone can parse:

    set_alarm {"time": "six thirty", "date": "tomorrow"}      (arguments copied from the message)

**Data (licence: commercial use OK):**
- **MASSIVE slot annotations, hi-IN and en-US** (CC BY 4.0, human-written, about 11.5k training rows each), e.g. "wake me up at [time : five am]". Converted to our 11 tools plus an `answer` / `unsupported` class. The model already knows MASSIVE's intents, so this teaches the arguments.
- **Generated from our own tool schema:**
  - Indian names, 10-digit and toll-free numbers;
  - 12- and 24-hour times, "साढ़े", "पौने";
  - Hinglish;
  - spoken-number forms, plus ASR-style errors taken from real phone transcripts.
- **Negatives:** talk about calls and messages that is not a command, and the 14-row safety set, grown to about 500.
- Later: MASSIVE's other Indian languages (mr, ta, te, bn, kn, ml, gu…), same format.

**On the phone:**
- decoding is constrained to the tool grammar: a tool name from the list, JSON keys from its schema;
- the existing rules become validators;
- the safety check stays in code, never in the model.

**Gate:** exact tool and arguments on held-out MASSIVE and our 234 golden plans plus the voice set. It must beat today's rules on arguments and stay 100 % on safety.

### Task B: translation, Hindi ↔ English

- **Data:** BPCC (AI4Bharat, the IndicTrans2 corpus). Its mined and back-translated parts are listed CC0, and its human seed sets (BPCC-H-Wiki, BPCC-H-Daily) CC BY 4.0. Check the per-subset table on the gated Hugging Face page before use.
- **Not used:** Samanantar and IIT Bombay as used for `ckpt_translate`, whose terms are non-commercial, so AnuLM-Translate-400M cannot ship in the app.
- **Prompt:** `Translate to Hindi: …` / `अंग्रेज़ी में अनुवाद करें: …`. Short, everyday sentences first: SMS, notices, directions.
- **Gate:** chrF on FLORES-200 devtest and IN22-Conv (eval only). Target ≥ 40 both ways (the research-only translator scores 41.5 / 43.4).

### Task C: writing an email or message, and summarising an SMS

- **The hard part is data:** no open, commercial-use Hindi email corpus exists.
- **Seed:** 300–500 human-written examples covering leave, rent, school, bank complaint, a reply to a meeting request and a delivery query, in Hindi, English and Hinglish, with a subject and a body of 3–6 lines. Plus about 200 bill, bank, OTP and delivery SMS with one-line summaries.
- **Grow the seed with templates and slots.** Keep the Dolly / oasst2 writing tasks that chat already uses.
- **Gate:**
  - human rating of 50 held-out asks on a 1–3 scale: right intent, right facts, polite;
  - summaries must keep every amount and date (checked automatically).

### Order of work

1. Quick wins (section 3), then the voice golden set: no training.
2. Task A data and training, with constrained decoding on the phone. This has the biggest effect on "agent" quality.
3. Task B: BPCC fetch (licence check first), translation added to the mix, a FLORES gate.
4. Task C: once the seed set exists.
5. Re-export the int8 phone model. All gates on the phone: 234 plans, 118 answers, word error rate, speed, memory.

### Realistic limits of a 400M model

- **Can do well:** structured tool calls with constrained decoding, and short hi↔en translation.
- **Will be template-like:** emails.
- **Will improve slowly:** other Indian languages, until the base sees more text in them (the 1B base run is stopped at 487k steps).

## 5. Decisions for you

1. **Training data written by an AI model.** Glaive function-calling v2 is Apache 2.0 but model-generated, and the Omni release left out AI-written data on purpose. Human data only, or allow it?
2. **Who writes the Task C seed** (300–500 emails and messages)?
3. **Languages beyond Hindi and English** now, or after Hindi and English are solid?

Sources for licences:
- [BPCC on Hugging Face](https://huggingface.co/datasets/ai4bharat/BPCC)
- [IndicTrans2 paper](https://arxiv.org/abs/2305.16307)
- [glaive-function-calling-v2 licence commit](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/commit/e7f4b64)
- [xLAM 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (gated; its licence was not confirmed).

2026-12-11 (later): a round-2 tool model (count-down and Hinglish data) improved the model alone but failed the chat and VQA gates. The gaps were closed with planner rules instead (see eval/OMNI_TOOLS.md).
