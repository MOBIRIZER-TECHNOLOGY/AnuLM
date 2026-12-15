# Overnight log, 2026-12-15

Running log of the agent work on the GPU PC. Local commits only, nothing pushed, the phone untouched.

## Where it starts

| model | chat, 109 clean questions vs released | 292 test commands | fresh unseen commands (target 70%) |
|---|---|---|---|
| released Omni | 0 | n/a | n/a |
| phone today (omni_tools) = one-file, adapter off | +1.28% (95% 1.00 to 1.55; limit 1.42) | 40.8% (phone planner) | 36.9% |
| v3 = one-file, adapter on | +1.53% | 79.1% | 74.6% |
| v4 (not kept) | +1.51% | 72.9% | 69.5% |

The one-file model (301d4cd, `mobile/out/anulm_omni_onefile.pte`, 508 MB) runs chat with the adapter
off and tool calls with it on, so the chat gate holds by construction and the adapter is free to train
for tool calls alone. Goal set for the agent: above 85% on fresh commands.

## Log

- 05:40 v5 started: `run_agent_multistep.sh v5`, adapter-only (no chat limit), tool tasks 0.55 of the
  mix, learning rate 2e-4, 1,500 steps; then the test and fresh sets (`logs/agent_multistep/v5_chain.log`).
- 05:45 Miss analysis of v3 (`logs/agent_distill/v6_miss_analysis.md`): misses split about evenly between
  "calculate and write it down" commands (no Hindi or Hinglish note traces in training at all) and
  two-action commands (second action first, wrong tool, Hindi "unsupported" for the torch). In 21 of
  80 logged misses the model alone was right but the route took the phone rules' worse arguments.
- 05:45 v6 data: v3 + 5,134 traces from reviewed wording only (`data/omni/multistep_train_v6.jsonl`,
  uncommitted until the owner's review), decontaminated against test and fresh sets (0 matches).
  v6 training queued to start when v5 ends. A route fix (take the model's plan when its tools match
  the phone plan's) is being built test-first in both ports; estimated +2.5 to +3 points.
- Only new wording (needs the owner's review) can teach Hindi/Hinglish "note the answer" and Hindi
  "फ्लैशलाइट": proposals in the analysis, not generated.
- 05:48 Route fix committed (93e3e87): on the phone route the model's loop plan is taken when its tools
  equal the phone plan's, every step parses and no value is empty; both ports, 44 Python and 75 Android
  tests pass. The evaluator now logs every miss and every trace; `rescore_route.py` gives the old-rule
  and new-rule scores from one run, so v5 and v6 are reported both ways.
