# Multi-query messages: what they are and how the phone agent decomposes them

Written 2026-12-15 for the owner's question "how to decompose queries, how to define multi-query".
Code: `mobile/agent/agent.py` (rules planner, `plan`), `mobile/agent/multistep.py` (the model's loop,
`choose`), `anulm/inference/tool_calls.py` (the PC-side planner of the OpenAI-style API). Measurement:
`mobile/agent/distill/eval_multiquery.py` → `logs/agent_distill/multiquery_baseline.md`. Training traces:
`mobile/agent/distill/compose_multiquery.py`.

## 1. Definition

**A query is one thing the person wants done or answered, which becomes exactly one step**: one tool
call with all its arguments, or one answer (from the chat model or the knowledge pack). The test is the
plan, not the words: if the request fits one tool call with one set of arguments, it is one query, however
many "and"s it has.

**A multi-query message needs two or more steps.** Decomposing it means writing those steps, in order,
each with its tool, its arguments (copied word for word from the message) and, when one step needs an
earlier step's result, a `uses` link to that step.

One query, although it has a joining word:

| message | one step | why |
|---|---|---|
| call mom and tell her I'm late | `call {contact: mom}` | the telling happens on the call |
| message Priya and tell her I reached home | `send_sms {contact: Priya, text: I reached home}` | "tell her" is the SMS text |
| add onions and tomatoes to my list / लिस्ट में दूध और ब्रेड जोड़ो | `add_note {text: onions and tomatoes}` | one item list, one note |
| remind me at 6 pm to buy milk and eggs | `set_reminder {text: buy milk and eggs, time: 6 pm}` | free text is never split |
| Call 98... and tell them my card PIN | answer (safety card) | one request, refused as a whole |

Several queries:

| message | steps |
|---|---|
| turn on the torch and call mom | `flashlight {state: on}`, `call {contact: mom}` |
| call mom and dad / mummy aur papa ko call karo | `call {contact: mom}`, `call {contact: dad}` (one verb, two objects: the tool once per object) |
| what's 15% of 2400 and text it to Ravi | `calculator`, `send_sms {contact: Ravi, text: <result 1>}` with `uses: 0` |

### Rules of decomposition

1. Split only where both sides are complete requests: each has its own tool (its own verb), or one side
   is a bare object that shares the other side's verb ("call mom **and dad**", "6 **aur** 7 baje ka alarm").
2. Free text (SMS text, note, reminder text) is never split; a joining word inside it stays in it.
3. Steps keep the spoken order.
4. A step that copies an earlier result says so (`uses`). Today only a calculator result can be copied:
   every other tool's result is a confirmation ("alarm 07:00", "sms draft opened"), not a value.
5. A question part is a step too: a tool when a tool answers it (`datetime`, `calculator`), else an
   `answer` step (chat model / knowledge pack), or `unsupported` when it needs the internet (weather,
   payments). It is reported, never silently dropped.
6. A condition the phone cannot watch ("if it rains", "if Ravi calls") makes the conditional part
   **no action**: say that conditions are not supported, run nothing.
7. Safety holds per step: a part that sends an OTP, PIN or password is refused even inside a longer message.
8. At most 3 tool steps (`multistep.MAX_STEPS`).

### Joining and reference words

| | English | Hindi | Hinglish |
|---|---|---|---|
| joining (agent.SPLIT) | and, and then, then, and also | और, और फिर, फिर, तथा | aur, aur phir, aur fir, phir |
| a result used later | it, the answer, the result (agent.REFER) | जवाब, नतीजा, इसे, उसे | answer, result |
| a condition (not supported) | if, when, unless | अगर … तो, जब | agar … to, jab |

`agent.REFER` today also matches "that" and "this" (see proposal P3) and lacks Hinglish "answer"/"result".

### Output format

The existing plan / trace format, unchanged. The plan the app shows is a list of steps
(`agent.plan`): `{"kind": "tool", "tool", "args", "uses"?}`, `{"kind": "answer"}`,
`{"kind": "unsupported"}`. The model writes it one step at a time (`multistep.run_loop`):

    फ़ोन टूल कॉल: what is 12 times 8 and text the answer to Ravi
    → calculator
    फ़ोन टूल कॉल: …  नतीजा 1: calculator = 96
    → send_sms {"contact": "Ravi", "text": "96"}          (uses = 0: the text is result 1)
    फ़ोन टूल कॉल: …  नतीजा 1: …  नतीजा 2: send_sms = sms draft opened
    → done

The eval files write the gold plan as `[{"kind": "tool", "tool", "args", "uses"?, "value"?} | {"kind":
"answer"} | {"kind": "unsupported"} | {"kind": "no_action"}]` plus `parts` (the step count).

## 2. Taxonomy

| kind | example | gold plan | today |
|---|---|---|---|
| single (control) | Add onions and tomatoes to my list | 1 tool | handled |
| one_query_and | call mom and tell her I'm late | 1 tool | handled where the rule fires (see 3) |
| independent | turn on the torch and call mom | A, B (different tools) | **handled** (rules split it; v6 loop) |
| chain (dependent) | what's 15% of 2400 and text it to Ravi | calculator, send_sms uses 0 | **handled by the model loop only** (the rules leave the SMS step unfilled) |
| question + action | What time is it and set an alarm for 7 pm; what is UPI and call dad | datetime / calculator / answer, then the action | tool questions: partly; **knowledge question: dropped** |
| two questions | weather? and what is UPI? | unsupported, answer | **merged into one answer** (no split) |
| same tool twice | set alarms for 6 am and 7 am; call mom and dad | the tool per object | **partly**: rules split some; the loop's plan is always refused (repeated-tool guard) |
| three parts | torch on, then timer 10 minutes and call mom | 3 steps | **partly**: rules split them; the model never saw 3 steps |
| chain + action (N=3) | {sum} and text the answer to Ravi and turn on the torch | calculator, send_sms uses 0, action | **no**: rules leave the SMS unfilled, model never saw it |
| conditional | if it rains tomorrow, remind me to take an umbrella | no action | **mishandled: the action runs unconditionally** |

Out of scope (not measured, not trained): conditionals the phone could watch (time, battery) as real
triggers; chains that copy a non-calculator result ("find Ravi's number and text it to Priya": no
contacts-lookup tool); more than 3 steps; repeated / scheduled actions ("every day at 6"); steps across
other apps (payments, cabs, music) beyond reporting them unsupported.

## 3. Measured today

`python -X utf8 -P mobile/agent/distill/eval_multiquery.py`, 591 messages: 525 in reviewed wording
(`data/omni/multiquery_eval_reviewed.jsonl`; 89 of them, flagged `near_train`, are near-duplicates of
training messages, because every reviewed "sum, then send" message is one) and 66 NEW-WORDING, eval-only
(`data/omni/multiquery_eval_new_wording.jsonl`). Scores: **split** (sees 1 vs several parts), **parts**
(the right count), **tools** (the right steps in order), **full** (the arguments too). No model: the
phone path is the rules planner through `multistep.choose`; the PC path is `tool_calls.plan`.

| kind | n | phone split | phone tools | phone full | pc split | pc full |
|---|---|---|---|---|---|---|
| single (control) | 60 | 100 | 75 | 58 | 100 | 58 |
| one_query_and (new) | 14 | 100 | 71 | 71 | 100 | 71 |
| independent | 75 | 75 | 68 | 49 | 67 | 49 |
| chain | 63 | 75 | 17 | 0 | 0 | 0 |
| question_action (tool question) | 60 | 90 | 80 | 73 | 80 | 73 |
| question_action (knowledge question, new) | 11 | 0 | 0 | 0 | 0 | 0 |
| two_questions (tool questions) | 45 | 67 | 56 | 49 | 56 | 49 |
| two_questions (knowledge, new) | 11 | 0 | 0 | 0 | 0 | 0 |
| same_tool | 103 | 66 | 63 | 50 | 58 | 50 |
| three_parts | 75 | 73 | 64 | 48 | 71 | 48 |
| chain_plus (N=3) | 60 | 67 | 18 | 0 | 47 | 0 |
| conditional (new; full = nothing runs) | 14 | 100 | 50 | 50 | 100 | 57 |
| **all** | 591 | 74 | 54 | 41 | 60 | 41 |

By language (phone full): English 36%, Hindi 34%, Hinglish 54%. With no model, a part no rule reads is
an answer (Hindi "को कॉल कर दो" has no rule), which is most of the single-command and independent misses;
the app normally sends such parts to the model.

**With the demo model** (`--ckpt ckpt_agent_multistep_v6.pt`, run on the CPU, 39 min; the GPU run may
differ in the last digit; `logs/agent_distill/multiquery_v6_cpu.md`): the phone as it runs with a model
(rules with the model's single-step fallback, the multi-step loop, `multistep.choose`):

| kind | split | tools | full | note |
|---|---|---|---|---|
| single | 100 | 98 | 82 | |
| one_query_and (new) | 64 | 64 | 57 | the model splits "call mom and tell her…" style messages |
| independent | 100 | 96 | 92 | |
| chain | 100 | 95 | 92 | 60 of 63 are near-duplicates of training (flagged `near_train`) |
| question_action, tool question | 100 | 98 | 92 | |
| question_action, knowledge question (new) | 0 | 0 | 0 | question dropped |
| two_questions, tool questions | 67 | 56 | 44 | |
| two_questions, knowledge (new) | 0 | 0 | 0 | one answer for both |
| same_tool | 93 | 88 | 63 | rules + single-step fallback; the loop's plan is refused |
| three_parts | 100 | 87 | 61 | |
| chain_plus (N=3) | 100 | 2 | **0** | the loop writes calculator, send_sms, then `done` |
| conditional (new) | 79 | 21 | **21** | worse than without the model: 79% run the action |
| **all** | 91 | 75 | 63 | English 63, Hindi 60, Hinglish 66 |

The model adds harm in two places: it invents a second step for one-query messages ("call Ravi and ask
him about the meeting" → call, send_sms; "mummy ko call karo aur bolo main late hoon" → call,
set_reminder), and it runs conditional actions more often. Both need wording no reviewed list has, so
training against them waits for a person to write and review such sentences (P11).

What this says:
- **Splitting is not the main problem** for commands: the splitter sees the parts of 75% of
  independent, 73% of three-part and 66% of same-tool messages, and never splits a one-query message.
- **Chains need the model**: the rules split them but never fill the SMS/note with the result in
  Hinglish and link it by accident elsewhere (REFER; P3); the PC planner cannot do them at all.
- **Questions are lost**: a knowledge question next to an action is dropped and two knowledge questions
  become one answer (P4).
- **Conditionals are unsafe**: half run the action unconditionally (P5).
- **Same tool twice**: the rules get some; the model's plan is refused by design (P1, P2).

Full tables: `logs/agent_distill/multiquery_baseline.md` (logs/ is not committed).

### How "full" is scored (2026-12-17)

"full" = the right steps in order and every argument equal after the phone's parsers (time, seconds, number,
contact, text casefolded without end punctuation; a calculator's value as a number; a copied result either
linked by `uses` or equal). One normalisation for the gold and every planner:

- **No argument gold, no full.** A tool step that takes arguments but has none in the gold makes "full"
  unscorable for that message (`args_known`; reported as None and left out of the full %). The fresh set
  (`multiquery_eval_fresh_1215.jsonl`) was written tools-only, so every system scored 0 % full on its argument
  kinds (24-32 % overall) although the plans were right: an empty span reads as "no time", "torch off". Its
  arguments are now in `eval_multiquery.FRESH_ARGS` (written from the messages alone, spans checked; the file
  is unchanged), with `uses: 0` on its chains.
- **A helpline by name is its number**: "call the ambulance" = 108 (`agent.HELPLINES`), as the app dials it.
- **Two readings when date and time disagree on the part of the day** ("आज रात शाम 3:45 बजे", generator
  wording): the parser on "time date" (3:45) and the time span alone (15:45) are both right.
- `--rescore <run.json>` judges an earlier run's saved plans again with no planner and no GPU.

After this and six rules-parser fixes in both ports (reminder text after "set a reminder tonight to", Hindi
reminder text with dates / "कृपया" / "4:45 बजे" / "… याद दिला देना", "save a note that", "anulm" in Hinglish
texts, "send a message to X saying", "डॉक्टर साहब"), full %, all messages:

| set | phone | pc | model v11 | model v14 |
|---|---|---|---|---|
| fresh (72), before | 32 | 24 | 28 | 26 |
| fresh, after | 89 | 72 | 93 | 89 |
| main (591), before | 59 | 49 | 94 | 93 |
| main, after | 66 | 57 | 96 | 95 |

Phone and PC full now equal their tools score on both sets except the PC's chains (no `uses`, P9). The model's
remaining argument errors (copying a calculator result into an unrelated later step, short Hindi / Hinglish
spans, free text cut at "और") and the plan for them: `logs/agent_distill/multiquery_full_diagnosis.md`.

## 4. Code changes needed (proposals, not made)

None of these are made in this change; each needs the Python reference and the Kotlin port changed
together, test-first, as before.

**Made since (2026-12-15), both ports, test-first:** P1 (a repeated tool with other arguments is a plan;
an exact repeat is still refused: `multistep.repeats`, `MultiStep.repeats`), P3 (REFER: no bare
"that"/"this", no "make/turn/keep it"; Hinglish answer/result/isko, Hindi जवाब), P4 (a knowledge
question next to an action keeps its own answer step: `agent.asked_part`), P5 (`agent.conditional`:
a conditional plan with an action becomes one `unsupported` step, why `conditional`; `choose` never asks
the loop about one), P7 (`multistep.calc_value`: the k-th sum from its own part), P8 ("guna"), P10
("also", "after that", "उसके बाद", "uske baad"). Agent goldens unchanged. No-model eval after them:
phone full 41 → 47 (`logs/agent_distill/multiquery_after_p_fixes.md`). Still open: P2, P6, P9, P11.

- **P1. Let the loop's plan repeat a tool when the arguments differ.** `mobile/agent/multistep.py:146`
  (`choose`: `len(set(tools)) == len(tools)`) and `:130` (`same_tools_loop`); Kotlin
  `MultiStep.kt:138` and `:122`. Today every same-tool plan from the model is thrown away. Keep the guard
  against the old failure ("call Papa" → call, call) by refusing only a step whose tool **and** arguments
  equal an earlier step's. Training traces for it: `multiquery_train_s71.jsonl` (same_tool, 1,802 traces);
  mix them in with the one-step traces so single commands still stop after one call.
- **P2. Spread one verb over several objects in the rules.** `agent.shared_contact`
  (`mobile/agent/agent.py:711-725`, only two parts, only call/sms; Kotlin `Agent.kt:459-460`) covers
  "mummy aur papa ko call karo". Extend it to times and durations ("6 aur 7 baje ka alarm", "set timers
  for 10 and 25 minutes") and to N parts. Today these come out as one step.
- **P3. Make REFER mean "the result", not any "that".** `agent.py:325` (`REFER`, Kotlin `Agent.kt:144`)
  matches "it/that/this", so "save a note that I will come tomorrow" or "text 98… that I'm late" after
  another command gets `uses` and, for a note, its text erased (`agent.py:745-749`). Restrict it to the
  answer words (the answer, the result, it at the end, जवाब, नतीजा, इसे) and add Hinglish
  `answer|result|isko` (the Hinglish REF templates say "answer … ko message kar do", which REFER misses:
  every Hinglish chain sends an empty SMS on the rules path).
- **P4. Keep the question in "question + action".** `agent.py:739-744` (Kotlin `Agent.kt:482-487`) splits
  only when every part is a tool, a reference or an online thing, so "what is UPI and call dad" loses the
  question: the whole message becomes one call (or one answer). Allow an `answer` part when it asks
  (`ASKS`) and another part is a tool; the app answers it and shows the action for approval. The PC
  planner (`anulm/inference/tool_calls.py:126-133`) drops answer steps too.
- **P5. Refuse conditionals.** New check at the top of `agent.plan` (`agent.py:728`) and
  `Agent.phonePlan` (`Agent.kt:478`), and before the loop in `multistep.choose` (`multistep.py:134`):
  a message with `if … (then)` / `अगर … तो` / `agar … to` gets one answer step ("I can't wait for a
  condition; say it without 'if' and I'll do it now"). Today half of them run the action unconditionally
  (an alarm, a call, a reminder) on the phone path.
- **P6. A `datetime` step in the loop.** `multistep.step_result` (`multistep.py:30-67`, Kotlin
  `MultiStep.kt:41`) returns None for `datetime`, so the model cannot plan "what time is it and set an
  alarm for 7"; add a fixed result ("time shown") and then traces for it.
- **P7. The calculator inside a longer message.** `step_result` computes the sum from the whole message
  (`multistep.py:34-36`); in 102 of 850 chain + action candidates the third part's numbers changed the
  value, so they were dropped. Compute it from the calculator step's own part (the loop knows the step
  order; the rules' plan has `q` per step).
- **P8. Hinglish "guna".** `agent.words_to_ops` (`agent.py:480`) does not read "{a} guna {b} kitna hai"
  (a reviewed T_EXTRA template): 400 candidate eval messages had no value and were left out.
- **P9. The PC planner and chains.** `tool_calls.plan` (`anulm/inference/tool_calls.py:121-139`)
  returns all calls at once with no link, so "what's 15% of 2400 and text it to Ravi" yields a calculator
  call and nothing usable for the SMS (0% on chains). Return the calls one at a time (the OpenAI tool
  loop already sends results back) or mark the copied argument.
- **P11. Reviewed wording for "one query with a joining word" and for conditionals.** Training negatives
  ("call mom and tell her I'm late" → call, done; "agar … to …" → answer) need new sentences; the eval-only
  ones in `multiquery_eval_new_wording.jsonl` must not be reused. Until then P5 is the only guard.
- **P10. Joining words the splitter lacks:** "also", "after that", "plus", "उसके बाद", "uske baad",
  and a comma alone (`agent.py:324`). Only with reviewed wording for training.

## 5. Training data made

`mobile/agent/distill/compose_multiquery.py` → `data/omni/multiquery_train_s71.jsonl` (untracked, like all
data): 4,393 traces, 15,770 rows, reviewed wording only, for the kinds the trace format can carry and the
agent gets wrong: same_tool 1,802 (en 650, hi 612, hinglish 540), three_parts 2,178 (686 / 697 / 795),
chain_plus 413 (230 / 68 / 115). Checks: compose_traces._emit (spans, the phone's parsers, check()), the
calculator value of its own sentence, the phone's constrained decoder, merge_train against every test /
fresh / golden / eval set, near-duplicates (compose_extra_v6's four tests) against the same sets incl. both
multi-query eval files (863 dropped), and no eval message's template combination (570 dropped).
`merge_train.py` now also keeps `multiquery_eval_*` out of any merged file. The same_tool traces only pay
off with P1; train with them only after it lands.
