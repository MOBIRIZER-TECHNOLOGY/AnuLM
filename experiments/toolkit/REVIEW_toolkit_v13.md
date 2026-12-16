# REVIEW: multistep_toolkit_v13 (send_email, notification -> set_reminder, one-step calculator)

Builder: `experiments/toolkit/build_toolkit_v13.py` (seed 131, templates + word lists only; no Ollama or
other model rewording). Output: `data/omni/multistep_toolkit_v13.jsonl` (git-ignored).
Rebuild: `$P -X utf8 experiments/toolkit/build_toolkit_v13.py`. It prints the leak check and fails on any hit.

## What it fixes (phone check `mobile/eval/model_tools.jsonl`, eval set: read only by the leak check)

1. Doable email commands refused as `unsupported` -> `send_email` in many phrasings.
2. A Hindi notification for a game refused -> `set_reminder` for अधिसूचना / सूचना / नोटिफिकेशन /
   याद दिलाना / रिमाइंडर / "notification laga do" / "yaad dila dena" / alert.
3. A sum in words got calculator twice -> one `calculator` call, then `done` after the result.

## Counts

1,758 rows, 1,152 traces, 1,152 unique messages; en / hi / hi-latn 586 rows each.

| kind | traces per lang | rows per lang | rows |
|---|---|---|---|
| email (`send_email`, step 1 only, see below) | 150 | 150 | 450 |
| reminder (call, done) | 95 | 190 | 570 |
| calc (calculator, done; 14 per lang step 1 only) | 85 | 156 | 468 |
| contrast: unsupported | 36 | 36 | 108 |
| contrast: calc_then (calculator, add_note/send_sms, done) | 18 | 54 | 162 |

The contrast kinds are 270 rows (15.4%). By answer: done 552, send_email 450, calculator 309,
set_reminder 285, unsupported 108, add_note 36, send_sms 18.

- Email: 205 use a new address (`address`), 245 a person or relation (`contact`), 151 a subject,
  237 a body text. Some have only a contact or only an address ("send Kabir an email", "email x@y.com").
- Reminders: game 84, study 75, festival 67, medicine 59 traces. 75 have no time ("reminder saved"),
  97 have a date ("kal", "this Saturday", "रविवार को").
- Calc: sum, difference, product and quotient, with digits and number words (en words; the Hindi words
  the phone reads: बारह, पंद्रह, पच्चीस, सौ ...). 213 full traces. Each value is the phone's own
  computation (`multistep.step_result`) and the build checks that it equals the true value. A wording
  the phone cannot compute is never given a result row: 42 such traces ("add A and B",
  "subtract B from A", "multiply A by B", "A में से B घटाओ", "A को B से गुणा करो", "A aur B jod do",
  "A me se B ghatao") are step 1 only (`src` has `calc-nophone`).

## Design decisions to check

- **send_email has no result in the phone loop.** `mobile/agent/multistep.py` `step_result` and
  `MultiStep.kt` `stepResult` return null for send_email. So a loop that writes it stops with "cannot run",
  and the app plans a single email through the single-step call (`planOne` -> toolCall), which uses the
  same prompt. So email traces are step 1 only. A `done` row would need a result string the phone never
  writes. If the app gets an email result (for example "email draft opened"), add the done rows then.
- `unsupported` rows are step 1 only, as in `toolcall_train.jsonl`. v10's multistep data has none.
- Arguments are spans copied from the message (the build asserts this). A result value is copied into
  the add_note/send_sms `text`, as in v10. Reminder `text` leaves out a leading "the"/"my". The build
  asserts that each reminder result is the time I meant (for example "शाम 4:15 बजे" -> 16:15, and
  "kal" -> "tomorrow").
- Contrasts that stay unsupported are the kinds toolcall_train/v10 treat that way: playing a game
  ("आओ मेरे साथ लूडो की एक बाज़ी खेलो"), UPI payment, cab, food order, live score or breaking-news
  notifications, weather now, music, AC/lights, social posts, and reading the inbox. Two contrast pairs
  are deliberate: "play ludo" is unsupported but "ludo game ki notification" is set_reminder, and
  "notify me of breaking news" is unsupported but "notify me about the match at 6 pm" is set_reminder.

## 20 sampled rows, re-read (random.Random(2026))

| # | lang | message (+ results) -> answer | ok? |
|---|---|---|---|
| 1 | en | send me a reminder notification for the Hindi essay at 4 pm tomorrow / reminder saved 16:00 tomorrow -> done | yes |
| 2 | en | can you email my tutor about the science project -> send_email contact "my tutor", subject "the science project" | yes |
| 3 | hl | kabaddi match ki notification laga do raat 8:30 baje -> set_reminder text "kabaddi match", time "raat 8:30 baje" | yes |
| 4 | hi | 631 जमा 442 कितना होता है -> calculator | yes |
| 5 | hl | parson history ki taiyari hai, reminder laga do / reminder saved -> done | yes (no time, so no HH:MM) |
| 6 | hi | ज़रा पूजा को ईमेल पर लिख दो कि फीस जमा हो गई है -> send_email contact पूजा, text | yes, natural |
| 7 | en | 983 minus three hundred fifty three / 630 -> done | yes |
| 8 | hl | Ankit ko fees ki receipt ke baare mein mail kar do -> send_email contact, subject | yes |
| 9 | hi | बस अड्डे के लिए कैब बुक करो -> unsupported | yes |
| 10 | hl | thirty four guna 19 kitna hai / 646 -> done | yes (spoken mix) |
| 11 | hl | 17 guna 23 karke answer note mein save kar do / 391 -> add_note text "391" | yes |
| 12 | hl | Aarav ko mail kar do -> send_email contact "Aarav" | yes |
| 13 | hl | rahul@school.edu.in ko ek mail bhejna hai -> send_email address | yes |
| 14 | en | please write to Riya by email that the fees are paid -> contact, text | yes |
| 15 | en | what is 794 plus 893, then text the result to Riya / 1687 / sms draft opened -> done | yes |
| 16 | en | work out forty five multiplied by 49 -> calculator | yes |
| 17 | en | email arjun@school.edu.in -> send_email address | yes |
| 18 | hl | vikas99@rediffmail.com ko ek mail bhejna hai -> send_email address | yes |
| 19 | hi | 63 भाग 3 कितना होगा -> calculator | yes |
| 20 | hl | 382 plus 584 kitna hota hai / 966 -> done | yes |

All 20 have the right tool and arguments, and the sums are right. While reviewing earlier samples I
fixed: "for the my medicine" and "about the Raksha Bandhan" (article clash; English events now carry
their own determiner), "रात 9 बजे पर चाहिए" (now "रात 9 बजे चाहिए"), "कल दवाई है" (no medicine in the
"{date} {ev} है" templates), and "write to it that please share the notes".

## Leak check (in the builder; any hit fails the build)

1,152 messages checked against 29,607 strings from 46 files: `mobile/eval/**/*.jsonl` (model_tools
included), `data/omni/multistep_test`, `multistep_reworded_test`, `multistep_reworded_fresh_s41`,
`multiquery_eval_*`, every `data/omni/*_test*.jsonl`, `experiments/reasoning/reasoning_set.jsonl` and
`golden/`. A message fails on an exact match, a normalised edit similarity above 0.8, or a shared 6-word run.

- Final build: **0 hits**. The highest similarity is 0.800 (not above 0.8): "what is the difference
  between 929 and 338" against an intent-test question about bake and broil. They share only the frame.
- The first builds hit 158 times. 130 of those came from a bug in normalisation (`\w` dropped Devanagari
  vowel signs, so Hindi words broke into fragments that matched anything). After the fix, 28 hits were
  real and the templates were changed: "that I will be late today", "मैं घर पहुँच गया हूँ", "and save
  the answer in my", "what is N divided by M", "X में अभी मौसम कैसा है", "बैठक के बारे में एक
  ईमेल", and two exact matches with intent_test ("चलो लूडो/शतरंज खेलते हैं").
- On purpose, no template copies the wording of the failing items (m15, m32, m45, m18, m19): there is no
  "add new email address and send email", no "X के लिए एक अधिसूचना सेट करें", no
  "sum of the two numbers", and no "माँ को ईमेल करें और पूछें".
- `.claude/hooks/guard.py --selftest`: 35/35 as expected.

## Finding: the old data teaches over-refusal for email and notifications

- `multistep_train_v10.jsonl` (48,555 rows) has **no** send_email row and **no** unsupported row. Its
  answers cover only 10 tools. Email reaches the adapter only through the single-step replay.
- `toolcall_train.jsonl` (weight 0.10 in every mode) has 4,344 `unsupported` rows out of 15,992 (27%),
  against 1,276 send_email rows. The unsupported rows include:
  - `email_sendemail` 52 (25 en, 27 hi). Several are doable sends: "send email to family member and
    read it first", "open email to send to dad", "क्रिकेट खेल के बारे में राम को ईमेल भेजें …",
    "संपर्क करने के लिए एक नया ईमेल खोलें".
  - `email_addcontact` 98 ("add work email address", "save new email addresses to my contacts"). This
    is close to the failed "add new email address and send email".
  - `email_query` 97 and `email_querycontact` 100.
  - `play_game` 88, many with खेल/गेम.
  - `news_query` rows worded as notifications: "notify me of breaking news …", "मौसम पर … एक
    अधिसूचना जोड़ें", "… सूचनाएं प्रदान करें".
  So "email" and "खेल + अधिसूचना" both lean toward unsupported. The 52 email_sendemail rows should be
  relabelled to send_email (or dropped) in a later toolcall_train rebuild. This set does not change them.
- v10 has only 94 one-step "calculator, then done" traces (from `--one-step`). Nearly every other
  calculator trace goes on to a second tool, which fits "calculator twice" on a single sum.

## Phone-side gaps found (not changed here)

- The phone's calculator parser (`agent.words_to_ops` / `Agent.kt`) cannot compute "add A and B",
  "subtract B from A", "multiply/divide A by B", "A में से B घटाओ", "A को B से गुणा/भाग",
  "A aur B jod do", "A aur B ka total", Roman-Hindi number words, Hindi words outside `HI_NUM` (तेईस),
  or English compounds before "and" ("twenty three and nineteen" -> "20 3 and 19").
- The loop has no result for send_email.

## Suggested run mode (not added to run_agent_multistep.sh)

```bash
elif [ "$MODE" = v13 ]; then
  # v12 + the toolkit set (experiments/toolkit/build_toolkit_v13.py, REVIEW_toolkit_v13.md): send_email
  # instead of unsupported, notification wording -> set_reminder, one calculator then done. 1,758 rows
  # as a separate small task, so v10's 48k rows keep their share; multistep 0.47 -> 0.44.
  MULTI=data/omni/multistep_train_v10.jsonl; MW=0.44; CW=0.10; AW=0.02; LR=2e-4; LIMITS=""
  REASON="--task reasoning=text:data/reasoning/calc_v12/train.jsonl:0.18:8 --held reasoning=data/reasoning/calc_v12/validation.jsonl --task toolkit=text:data/omni/multistep_toolkit_v13.jsonl:0.03:8"
  OUT=ckpt_agent_multistep_v13.pt; STEPS=2400; EXTRA="--eval-every 100 --log-every 25 --resume"
```

At 0.03 the trainer sees about 0.03 × 2,400 × 8 × 8 ≈ 4,600 toolkit samples, about 2.6 passes over
the set. That is enough to move these behaviours without overfitting 1,152 messages. Before release,
check the phone's model_tools m15-m19, m32 and m45 (eval only: do not tune on them), and the
multi-step and multi-query scores, for regressions on unsupported and two-step commands.
