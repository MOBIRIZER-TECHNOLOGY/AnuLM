# AnuLM as the mind, LangGraph as the agent

`mind_graph.py` loads AnuLM in the same process (no API server) and puts it at the centre of a
LangGraph agent:

- **Function calling.** AnuLM picks the tool and its arguments: the phone planner first (the
  Android app's own code), then the model's own tool call for what the rules miss. LangGraph's
  `ToolNode` runs the 12 phone tools on a simulated phone.
- **Agents calling agents.** The phone agent and the knowledge agent are LangGraph subgraphs; the
  mind sends each message to one of them, and a skill calls them step by step.
- **Skills.** `skills/*.md`: a name, a description, trigger phrases and plain sentences. Every
  sentence goes back to AnuLM, which chooses what to do with it. Add a file to add a skill.

```powershell
# from the repo root, in the env with torch and langgraph (~/.venvs/train)
~\.venvs\train\Scripts\python examples\langgraph_mind\mind_graph.py
~\.venvs\train\Scripts\python examples\langgraph_mind\mind_graph.py "good night" "kal 6 baje alarm laga do"
~\.venvs\train\Scripts\python examples\langgraph_mind\mind_graph.py --no-model     # rules only
~\.venvs\train\Scripts\python -m pytest -q examples\langgraph_mind
```

The tools are simulations: replace the bodies in `mind_graph.py` to act on a real device. The
older `examples/langgraph_agent` does the same tool loop through the OpenAI-compatible API.
