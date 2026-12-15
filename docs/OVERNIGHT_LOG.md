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

- 05:50 v5 started: `run_agent_multistep.sh v5`, adapter-only (no chat limit), tool tasks 0.55 of the
  mix, learning rate 2e-4, 1,500 steps; then the test and fresh sets (`logs/agent_multistep/v5_chain.log`).
