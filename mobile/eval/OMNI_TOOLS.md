# Overnight 2026-12-10/11: AnuLM-Omni learns to write its own tool calls

**In one line:** the same 400M Omni model now writes phone tool calls itself. It passes every
release gate of the model it replaces, and it runs on the OPPO. Picking the right tool, rules plus
model, went from 44.5% to 84.0%. Nothing is committed.

## 1. What was done

| Step | Result |
|---|---|
| Research: how others build mobile/edge agents | `C:\workspace\AnuLM\reports\Agentic AI on mobile and edge.md` (4 research tracks, roadmap, evaluation bar) |
| Training | `ckpt_omni_tools.pt`: the released Omni continued on its 7 tasks + the new tool-call task, 1,500 steps × 8 batches, 4.7 h on the RTX 5070 Ti (`logs/omni_tools/run.sh`, `train.log`) |
| Constrained decoding | `anulm/inference/toolcall_decode.py` and its Kotlin port `ToolCall.kt`. Only a known tool name, only that tool's slots, and argument values must be whole words copied from the message |
| API | `/v1/chat/completions` with `ANULM_MODEL_TOOLS=1`: rules first, then the model's constrained call, which is converted to typed arguments; the response says `anulm.chosen_by` |
| App | `Agent.kt` uses the model's call instead of the intent label when no rule fires, only if the model's `anulm.json` says `"toolcall": true`. The old model keeps the old behaviour |
| Phone | the new model (`mobile/out/anulm_omni_tools.pte`, 497 MB) is **installed on the OPPO now** |

## 2. Tool calls (600 held-out commands, `mobile/agent/eval_toolcall.py`)

| | right tool | tool + every argument exact | arguments exact (right-tool rows) |
|---|---|---|---|
| Released Omni (never trained on it) | 0% | 0% | - |
| Phone rules alone | 44.5% | - | - |
| Step 300 of 1,500 | 71.5% | 39.5% | 36.9% |
| **Final, plain decoding** | 80.7% | 61.3% | 59.2% |
| **Final, constrained (shipped)** | 80.8% | 61.2% | 62.6% |
| **As the app runs it: rules, then model** | **84.0%** | | |

By language, constrained:

| Language | Right tool | Exact call | Rules, then model |
|---|---|---|---|
| English | 83.2% | 65.0% | 83.2% |
| Hindi | 82.5% | 62.2% | 90.0% |
| Hinglish (Latin script) | 56.5% | 30.4% | |

Hinglish has only 46 rows in the test set.

Constrained decoding:
- does not change which tool is chosen;
- raises exact arguments, Hindi 48.9% → 56.4%;
- means the model can no longer invent an argument. Before, "aadhe ghante" could become "one hour"; now every value is a span of the message.

## 3. Nothing else got worse: release gates (`mobile/eval/OMNI_TOOLS_GATES.md`; recipe `experiments/run_omni_tools.sh`, gates `experiments/omni_tools_gates.py`)

| Measure | Released Omni | Omni + tools | Gate |
|---|---|---|---|
| English speech (word error rate, WER) | 8.6% | 8.6% | ≤ 9.0 ✓ |
| Hindi WER, FLEURS | 41.5% | 41.4% | ≤ 43.0 ✓ |
| Hindi WER, Kathbath / MUCS | 31.5 / 54.3% | 30.6 / 51.8% | (better) |
| Hindi WER, mean of three | 42.4% | 41.3% | ≤ 50.9 ✓ |
| Chat held-out loss | 3.254 | 3.292 | ≤ 3.30 ✓ **(close to the limit)** |
| Reading, SQuAD F1 | 34.8 | 33.6 | ≥ 30 ✓ |
| Banking77 intents | 86.0% | 86.7% | ≥ 80 ✓ |
| Photo questions (VQA) | 10.8% | 10.8% | ≥ 10 ✓ |

## 4. On the phone (OPPO CPH2681, locked screen, new model)

| Check | Result |
|---|---|
| Unit tests (JVM) | 11/11 (new: the tool grammar) |
| Smoke questions | 14/14 + 1 known gap (email writing) |
| Golden plans replayed by the phone | 280/281. c50 "…add it to my notes": the new model's intent label for that phrase changed (`calendar_set` instead of `lists_createoradd`). It is on the old intent path, not the tool-call path |
| Speech | WER English 12.9%, Hindi 43.1% (before: 13.5 / 44.5); silence and hiss give no text |
| Photos | 23/23 including 50 MP; slowest 3.9 s |
| **65 commands no rule recognises** (`mobile/eval/model_tools.jsonl`) | **45/65 right tool** through the model; median 0.6 s, max 1.4 s per command |

**Where the phone model fails** (20 of 65):
- "count down N minutes": 0/5. It becomes a reminder or a question; the training data has few "count down" timers.
- "can you …" commands: answered as questions ("can you phone Shreya now").
- SMS vs email confusion. "Create a list" is answered rather than turned into a note.
- Math word problems are marked "unsupported".

## 5. Decisions for you

1. **Keep the new model on the phone?** It passes every gate and check above. To go back:
   ```
   adb push mobile/out/anulm_omni_mm.pte /sdcard/Android/data/ai.anulm.mobile/files/anulm.pte
   adb push mobile/out/anulm_omni_mm.json /sdcard/Android/data/ai.anulm.mobile/files/anulm.json
   ```
2. **Commit.** All the work is uncommitted in AnuLM-clean, branch `restructure`.

## 6. Next (from the research report and tonight's failures)

- **Data fixes, cheap:**
  - add "count down", "can you <command>", "create a list" and SMS-vs-email pairs to `toolcall_data.py`;
  - grow Hinglish (only ~6% of rows);
  - retrain ~1,500 steps (5 h).
- **Chat is at 3.292 against the 3.30 gate.** The next run needs the chat share kept up, or the distill option.
- **Normalised arguments** (the research's recommendation): emit `hour: 6` rather than the span "six thirty". This would need new data; spans plus the existing parsers work today.
- **"No tool" safety:** the research suggests 10–50% irrelevance rows. We have answer/unsupported rows, but no adversarial ones such as scam SMS text in the message. Build the 50-case injection set.
- **Custom tools in the API:** the model knows only the 12 phone tools. An app-defined tool needs function-name masking in training (Hammer's trick).

## 2026-12-11 follow-up: count-down timers and Hinglish

**Fix: rules** (`mobile/agent/agent.py` and its port `Agent.kt`, same patterns). Rules run before the model on the phone and in the API, so no new model is needed.
- `count down` (two words) is a timer.
- Hinglish forms of every tool: "… pe call lagao", "… ko call karo", "… yaad dilana", "… ko message bhejo ki …", "… ko email karo ki …", "list mein … add karo", "note kar lo", "notes dikhao", "torch band", "awaaz kam", "kitne baje hain".
- Message, reminder and note text are now extracted from Hinglish sentences.
- A reported call ("98765 43210 se call aaya tha", "I got a message from …") is never acted on.
- New golden set `mobile/agent/hinglish.jsonl` (22 rows): golden plans 303/303, and none of the 281 older plans changed. App unit tests 11/11; API tests (`tests/test_tool_calls.py`) 17/17.

**Test set, 600 rows, constrained decoding, round-1 model**

| | rules before | rules now | rules then model, before | rules then model, now |
|---|---|---|---|---|
| all | 44.5 | 50.8 | 84.0 | **90.3** |
| Hinglish | 56.5 | 100 | 56.5 | **100** |
| set_timer | – | – | – | **100** |

**On the phone** (same `.pte`, new app build): plans 302/303. The one mismatch is c50, the same known case as before. On the 65 commands no rule used to catch (`model_tools.jsonl`), 47/65 now pick the right tool, up from 41 by the same scoring. All 5 count-down commands set timers, and "7078951346 pe call lagao na" dials.

**Round-2 model: not kept.** `experiments/run_omni_tools2.sh` trained 600 more steps on the rebuilt data, which added train-only count-down and Hinglish templates (the test split is unchanged).
- The model alone improved: tool 80.8 → 86.5, exact 61.2 → 68.5, Hinglish tool 56.5 → 71.7, call 23.4 → 68.1.
- With the new rules in front of it, the full system does not improve: rules then model scores 89.8 against round 1's 90.3.
- It fails two release gates: chat 3.314 (gate ≤ 3.30) and VQA 9.6 (gate ≥ 10). Gates are in `logs/omni_tools2/gates/GATES.md`.
- The phone keeps `ckpt_omni_tools.pt`.

**Still open (model side):**
- "can you phone Shreya now": "can you" reads as a question, so the app answers instead of calling.
- "create a list".
- SMS-by-name phrasing ("tell X by sms").
- Hindi percent questions phrased without a calculator word.
- "is it afternoon yet".
