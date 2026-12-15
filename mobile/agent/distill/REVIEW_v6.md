# Review of the v6 agent training data (compose_extra_v6.py, seed 61), 2026-12-15

Reviewed by Claude Code. The owner handed dataset review to Claude on 2026-12-15. Rule applied: the
clean-dataset rule for agent traces (AGENT_DISTILL_PLAN.md, "A person reviews the new words"). Only
reviewed wording; no held-out template, joining word or REF; no test or fresh message and no near-duplicate
of one; every row parses with the phone's parsers and the phone's constrained decoder can write it; correct
gold (tools, order, arguments); no duplicates; no single message frame dominates. CPU only. Nothing was
pushed and nothing tracked was deleted.

Files: `mobile/agent/distill/compose_extra_v6.py` (fixed; rebuilt with the same seed, and the output is the
same on every run with PYTHONHASHSEED=0), `data/omni/multistep_train_extra_v6_s61.jsonl`,
`data/omni/multistep_train_v6.jsonl` (both are gitignored). The pre-review files are kept as
`data/omni/multistep_train_extra_v6_s61.before_review.jsonl` and `data/omni/multistep_train_v6.before_review.jsonl`.
These are the files the v6 model and the running v7 job were trained on. The v7 job read its data at
start, so the rebuild does not affect it. Check scripts and their outputs are in `logs/agent_distill/v6_review/`:
validate.py, near_measure.py, old_probe.py, held_check.py, join_count.py, polite_scan.py, time_scan.py,
dur_scan.py, balance.py, sample.py, sample300*.txt and final_checks.txt.

## Result (final, after pass 2)

| | before | after pass 1 | **final (pass 2)** |
|---|---|---|---|
| extra traces / rows | 5,134 / 15,402 | 3,823 / 11,469 | **4,140 / 12,420** |
| v6 traces / rows | 12,747 / 35,741 | 11,359 / 31,579 | **10,749 / 30,104** |
| v3 traces in v6 | 7,613 | 7,536 | **6,609** |

`multistep_train_v6.jsonl` **changed**: 7,465 of its old traces are kept, 5,282 are gone and 3,284 are
new (rows: 20,252 identical, 15,489 removed, 9,852 new). `multistep_train_v3.jsonl` itself is unchanged.

Final v6 by kind and language (v3 part + extra):

| kind | lang | v3 | extra | v6 |
|---|---|---|---|---|
| answer-copy | en | 1095 | 341 | 1408 |
| answer-copy | hi | 311 | 173 | 461 |
| answer-copy | hi-latn | 543 | 210 | 706 |
| one-step | en | 1086 | 0 | 990 |
| one-step | hi | 837 | 0 | 741 |
| one-step | hi-latn | 577 | 0 | 412 |
| two-action | en | 1290 | 863 | 2001 |
| two-action | hi | 1358 | 1201 | 2309 |
| two-action | hi-latn | 516 | 1352 | 1721 |

Pass 1 (sections 1-6 below) is the first review. Pass 2 (the section after them) carries out the
coordinator's decisions: the T_EXTRA sign-off, the v3 part cleaned the same way, and the two source bugs
fixed test-first. Counts in sections 1-6 are those of pass 1 unless marked.

## What was found and fixed

### 1. Near-duplicate rule too weak (contamination)
- Old rule (normalised text equal, or difflib >= 0.90). Probe: 50 test messages with " please" added
  were caught **15/50** times.
- New rule (`Near`, `mask()`). It drops the words that do not change the request (please, can/could/will
  you, hey anulm, now, quickly, just, joining words, articles, ज़रा/कृपया/प्लीज़/ना/अभी, zara/na/abhi). It
  folds the nukta and Devanagari digits. It masks every number (spoken digit strings count as one number)
  and every contact from the word lists. Then it applies four tests: masked text equal; one message's
  tokens inside the other's (at most 2 tokens and 20% left over); token-set Jaccard >= 0.85; difflib >= 0.90
  on the masked text.
- Probes (200 random test/fresh messages each): " please" appended, "please"/"can you"/"ज़रा" prepended,
  " abhi" appended, case/punctuation, a number changed, a contact changed, a number changed plus
  " please", the last word dropped. Every probe catches **200/200**. On the original 50-message probe the
  rule catches **50/50**.
- Checked against every test-side set: multistep_test, multistep_reworded_test, multistep_fresh_s41,
  multistep_reworded_fresh_s41, and multistep_reworded_test.before_review (test rewordings dropped in their
  review; they are still test-side). The old code took only the first four.
- Another session added two eval sets during this review: `multiquery_eval_reviewed.jsonl` and
  `multiquery_eval_new_wording.jsonl` (11:06). They are built from the same reviewed training templates on
  purpose and mark `near_train` themselves. Near against them would flag 1,015 extra and 835 v3 traces as
  masked-equal, so they are kept out by **exact message** only. 1 extra trace matched exactly; it was a
  same-request duplicate too, so the output is unchanged. If those sets change, rerun the generator.
- Hits: **35 extra traces** (the old rule found 0). Examples: `please set an alarm for 11 o'clock on
  Friday, then call Harpreet` ~ test `Please set an alarm for three o'clock on Friday and call Rahul`;
  `could you call Fatima, then put dal on the grocery list` ~ `call my wife now and put dal in my grocery
  list`. **59 v3 traces** were also hits (old rule: 0), for example `Switch on the flashlight, and then call
  Rahul.` ~ test `Switch on flashlight and call Rahul`. All are left out of v6. After the rebuild, extra and
  v6 have 0 hits. The rule is strict: some hits differ by on/off or by command order. It drops them anyway.

### 2. Ungrammatical joins (the "could you 40 plus 2400" quirk), counted in the old extra file
- en: "please"/"can you"/"could you" before a command that does not start with a verb: **176**
  (`could you 40 plus 2400, then …`, `can you torch off and …`, `please it's too dark, …`,
  `could you five mins countdown please, …`).
- en: two modals, where a template's own "Can you" got another one: **9** (`could you can you call the
  cyber helpline …`).
- "please" twice (prefix plus suffix, or prefix plus template): en 43, Hinglish 43, hi 28.
- A clause template after a joining word (`… and then it's too dark, turn on the phone light`,
  `… और फिर अंधेरा है, टॉर्च ऑन करो`): en 25, hi 52.
- Fixes: a new `polite()` wrapper keeps compose_traces.polite's words and random draws, and only takes back
  "please"/"can you"/"could you" before a non-verb start or before a template's own "can you"/"please", and
  a closing "please"/"प्लीज़" when the message already has one. t71 and t75 (`It's too dark, …`,
  `अंधेरा है, …`) are allowed as the first command only. After: **0** of every kind. The only "please twice"
  left (8) comes from two templates' own words (`Please set an alarm …, then two hours countdown please`).

### 3. Held-out wording, checked by code (held_check.py: src tags and a regex of every held-out template over the text)
- Held-out T templates (i % 5 == 4, 31 of them), the held-out joining words (` and also `, ` और साथ में `,
  ` aur saath mein `) and REF_HELD {4, 7, 10}: **0** by src tag and **0** by text, before and after. The
  regex search finds 12 traces after the fix. All 12 are false positives: `phone light … now` against
  `Phone {contact} now`, and polite + t1 `can you wake me up at …` against `Can you wake me {date} at {time}`.
- **New finding:** several T_EXTRA templates reword a held-out template of the same language and tool. The
  rule is in `near_held()`: their content words, cut to 3 letters, contain the held-out template's, or
  overlap it with Jaccard >= 0.6. These are x2, x4 and x5 (`Begin counting down {dur}`, `Can you start
  counting down from {dur}`, `Do a {dur} count down for the dal`) against held t14 `Count down {dur}`;
  x14 `alarm lagao {date} {time} ka` against held t9; x16 `timer lagao {dur} ka` against held t19; and
  x17/x19 (`… yaad dila dena`) against held t29 `{date} {time} {rtext} yaad dilana`. They were in **436**
  extra traces (en 87, Hinglish 326; 36 messages contained "count down" literally). They are now left out.
  T templates (owner-reviewed): none flagged.
- x18 `{date} {rtext} ka reminder laga do` fills the infinitive (`bill bharna ka reminder`), which is
  ungrammatical. It was in **79** traces and is now left out.

### 4. Gold correctness
- **Every row, by program** (validate.py):
  - trace structure;
  - each question rebuilt from the message and the phone's `step_result`;
  - each answer parsed with `multistep.parse` to a known tool, allowed keys and valid enums;
  - every argument is a span, and every non-text argument a span of the message itself;
  - the canonical answer form;
  - the phone's constrained decoder can write every answer;
  - script: no Devanagari in en or Hinglish, no Latin in hi;
  - the gold arguments rebuild the message from the trace's own templates, joining word and politeness
    words (so the tools, the order and every argument are exactly the filled slots);
  - every calculator result equals the sum computed independently from the text;
  - every answer-copy SMS or note carries result 1.

  Before: only **12** problems, Hindi messages that mix Devanagari and ASCII digits
  (`५ मिनट … ७५८२२९०६४० …`). After: **0**.
- **Times and durations** (time_scan.py, dur_scan.py, and flaw() in the generator). `toolcall_data.a_time`
  puts any day-part before any hour, so the result line taught a wrong or senseless time. Examples:
  `दोपहर 9 बजे` -> 21:00, `shaam 1:20 baje` -> 13:20, `subah 1:30 baje` -> 01:30, `raat 5:10 baje` -> 05:10,
  `5:00 tonight` -> 05:00, `twelve thirty in the morning` -> 12:30. Two day-parts also appeared:
  `subah dopahar 7 baje` (x11 `subah {time} …` with a time that has its own day-part), `आज रात शाम 7 बजे`,
  `six am tonight`. And the phone reads `one and a half hours` as 1800 s (find_seconds).
  - In the old extra file: **313** time traces (noon word outside 12-16: 79; evening outside 15-21: 68;
    two day-parts: 63; morning outside 4-11: 42; night outside 19-3: 40; tonight outside 18-0: 20;
    am/pm: 1) and 5 wrong timers.
  - In the rebuilt pool, flaw() drops **402**: 387 times, 5 timers and 10 mixed-digit messages.
  - A bare hour (`4 o'clock`, `चार बजे` -> 04:00) is not filtered. It is a known open item in the plan.
- **Hand check of 300 traces**: 50 per stratum (en/hi/Hinglish x two-action/answer-copy, sample.py, seed
  2026), about 900 rows. They were read on the build before the last two filters, and 143 further traces
  from the final build were also read.
  - Tools, order, arguments and contacts were right in all of them. The arithmetic was right (for example
    125 x 2400 = 300000, 18% of 64 = 11.52).
  - Hindi and Hinglish grammar and script were fine, apart from the issues below.
  - Found by hand: the day-part times above (8 of the 300, for example `शाम 12:40 बजे` -> 12:40,
    `आज रात शाम 7 बजे`, `shaam 12 baje`) and `one and a half hours` -> 1800 s. Both led to the stricter
    flaw().
  - Wording left as it is because the reviewed templates and word lists produce it:
    `save a note that happy birthday`, `message Sunita that call me when you are free`,
    `reminder: … at …` after a joining word.

### 5. Duplicates
- Exact duplicate messages inside extra or against v3: 0 before and after (merge_train).
- The same request with other politeness or joining words (`dup_key`: filler words dropped, numbers and
  contacts kept): **472** in the old extra file (334 inside extra, 138 against v3). The rebuild drops 447;
  after: **0**. Example: `volume badhao aur Ravi ko call karo` vs `volume badhao, phir Ravi ko call karo`.

### 6. Balance
- Hindi answer-copy has a single training calculator sentence (t98; t99 is held out). Its two message
  frames were **193 + 191** extra traces (12% of the Hindi extra each, plus 87 + 83 in v3).
  MAX_FRAME = 150 now caps any frame (numbers and contacts masked) at 150 traces in v3 + extra. That drops
  416 traces, mostly Hindi `… गुणा … कितना होता है …` and Hinglish `… plus … kitna hota hai …` (v3 already
  has 164/159 of those, so the extra adds none).
- After: the largest extra frame is 99 traces (Hinglish `… ka … percent kitna hoga aur answer … ko message
  kar do`, 7% of the Hinglish extra). In v6 every frame is at most 150, except the two v3 Hinglish
  plus-frames at 164/159, which v3 already had.
- Template shares after: the largest are Hinglish t30 (17% of Hinglish extra traces; it is now the only
  Hinglish reminder template), Hinglish x41 (14%) and hi t98 (12%).

## Pass 2 (2026-12-15): decisions carried out

### T_EXTRA sign-off
- The owner delegated dataset review to Claude, so this review counts as the sign-off for
  `toolcall_data.T_EXTRA` (written with Claude Code on 2026-12-11; it had no person's sign-off).
  Signed off by Claude Code on 2026-12-15, at the coordinator's decision. It is recorded in
  AGENT_DISTILL_PLAN.md (Phase 2a).
- **Kept**: x0, x1, x3, x6, x7, x8, x9, x10, x11, x12, x13, x15, x20-x27, x31-x36, x41-x44. Each was read in
  use. x40 `{a} guna {b} kitna hai` is kept, but the phone's calculator cannot parse it, so no trace ever
  uses it.
- **Excluded** from agent traces: x2, x4, x5, x14, x16, x17, x19, which reword a held-out template
  (`near_held()`), and x18 (ungrammatical).
- The final extra file has 2,280 T_EXTRA template sides (en 165, hi 181, Hinglish 1,934) against 5,276
  from T.

### Source bugs fixed (test-first)
- `agent.find_seconds` and its Kotlin twin `Agent.findSeconds` read "one and a half hours" as 1800 s:
  `spoken()` writes it as "1 a half hours", and "half" was taken alone. Both now read "N (and) a half
  hours/minutes" and "an hour and a half".
  - Tests were written first and failed first: `tests/test_agent_durations.py` (16 phrasings) and
    `AgentTest.durationsWithHalf`.
  - Parity: on all 1,396 golden queries (agent_golden.jsonl and multistep_results.jsonl) the old and
    new find_seconds give the same answer. `multistep.py --golden` was rerun and its output is
    byte-identical. agent_golden.jsonl needs the intent model to rebuild, so it was not rerun; none of its
    queries reads differently.
- `toolcall_data.a_time` put any day-part with any hour. Now a day-part is only used with an hour that
  the phone (`agent.find_time`) reads inside it (`DAYPART_HOURS`: morning 4-11, noon 12-16, evening
  15-21, night 19-3); otherwise another fitting day-part is drawn, or none. English "in the
  morning/evening" works the same way. When the drawn day-part already fits, the random draws and output
  are unchanged.
  - Test written first: `tests/test_a_time.py` (3 x 3,000 times; it failed with 1,773 clashes before the
    fix and passes after). A second test checks that all four day-parts still occur.
  - Note: `compose_multiquery.py` (the other task) also uses `toolcall_data.fill`. Its outputs change if it
    is rerun; I did not touch it.
- With the fixed a_time, flaw() drops **135** extra traces, down from 402 in pass 1. What is left comes
  from templates and dates, not from a_time: two day-parts 81 (mostly x11 `subah {time} …` or a date
  meeting a time), "tonight" with a morning hour 23, the date and time repeating a day-part 12
  (`आज रात रात 9 बजे`, a new check), am/pm 2, other 10, mixed digits 7.

### Further fixes found in pass 2's hand check (60 new time-bearing traces read)
- `आज रात रात 9 बजे` (the date and the time say the same day-part): now a flaw (12 extra, 7 v3).
- `कृपया अंधेरा है, टॉर्च ऑन करो` (a politeness word before a clause): polite() no longer adds ज़रा/कृपया
  there; 0 left.
- Otherwise the 60 were right (`shaam 8:30 baje` -> 20:30, `रात 12 बजे` -> 00:00, `दोपहर 4 बजे` -> 16:00,
  `डेढ़ घंटे` -> 5400 s). `subah subah 6 baje` (x11 with a morning time) is idiomatic and is kept.

### The v3 part of v6 cleaned too (multistep_train_v3.jsonl untouched)
- Near-duplicates of test/fresh messages: 59.
- stale(): 23. These are 17 with `168.`, 1 undecodable, and 5 whose `one and a half hours` timer result
  the fixed parser now writes as 5400 s, not 1800.
- flaw(): 295 (night word 61, evening 50, two day-parts 47, morning 37, noon 59, mixed digits 18,
  tonight 15, date and time repeating a day-part 7, am/pm 1).
- The same request already earlier in v3 (dup_key): 627.
- Kept: **6,609 of 7,613**. In the final v6: 0 flaws, 0 same-request duplicates, 0 near-duplicates, every
  message frame at most 150.

### Final checks (logs/agent_distill/v6_review/final_checks.txt)
- Every row of the extra passes validate.py: replay, parse, spans, decoder, script, template re-make and
  sums.
- v6 (v3 part): replay and decoder clean. The only remaining note is 16 MASSIVE one-step rows with Latin
  words in Hindi (`google कैलेंडर`, `j.`), listed below.
- No held-out template, joining word or REF, by source tag or by text.
- Near: 0 hits in extra and in v6; the probes are 200/200 on all 10 edit kinds.
- No ungrammatical politeness, no wrong timers.
- The rebuild gives byte-identical output on repeat runs (PYTHONHASHSEED=0).
- Tests: Python 95 passed. That is 57 under pytest (test_agent_durations, test_a_time, test_multistep_loop,
  test_compose_extra, test_merge_train, test_tool_calls) and 38 in test_toolcall_decode and
  test_eval_multistep, run with the torch Python. Android unit tests: 76 passed, 0 failed.

### Still open
- Label noise in v3's MASSIVE one-step traces (from toolcall_train.jsonl): `j.` -> set_reminder, `nice` ->
  set_reminder, `open calendar` -> set_reminder, `stop` -> volume mute, `volume control` -> volume mute.
  The MASSIVE part of toolcall_train needs its own review.
- A bare hour ("4 o'clock", "चार बजे") is read as morning (an open plan item).
- "this Sunday" is dropped by find_time (an open plan item).
