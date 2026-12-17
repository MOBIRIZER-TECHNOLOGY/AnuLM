# AnuLM full stack on the phone: plan and status (17 Dec 2026)

Goal (Pawan): one offline stack anyone can use — model, agent and tool calls, local vector search, and
semantic and episodic memory — all on the phone, packaged so another app can use it, with the study app as
the first app on it.

## Pieces

| Piece | Where | Today |
|---|---|---|
| Model runtime | `anulm-sdk` `AnuLMEngine.kt` (ExecuTorch `.pte`, one file + switchable adapter, `AdapterGate`) | done; model downloaded with sha256 check (`ModelDownloader`) |
| Agent loop and tools | `anulm-sdk` `Tools.kt` (`ToolRegistry`: Allow / Ask / Never), `graph/` (`StateGraph`, `AgentGraph`, `RagGraph`: our own LangGraph-style graphs); app `Agent.kt`, `MultiStep.kt` | done; our own code, no LangGraph dependency |
| Tool-call format | `anulm-sdk` `decode/ToolCallGrammar.kt`, app `ToolCall.kt`, PC `anulm/inference/toolcall_decode.py` (constrained decoding: known tool, its slots, values copied from the message) | done; an audit of every call path is running |
| Local vector index | `anulm-sdk` `rag/` (`Pack`, `PackStore` on SQLite, RRF fusion), app `StudyPack.searchHybrid`, `Embedder.kt` (EmbeddingGemma 300M q4, ONNX Runtime, on the phone, downloaded with sha256) | done for book chunks (`vectors.f16` in every pack) |
| Answer-bank search by meaning | `qa_vectors.f16` in every Class 6 pack, `AnswerBank.byMeaning` | **new today**: 19 of 24 own rewordings found, 0 wrong |
| Semantic memory (facts) | `anulm-sdk` `memory/MemoryStore.kt` (Kind.FACT), app `StudyMemory.kt` | **new today**: "याद रखना कि …", answered back by meaning or words; forget one / forget all |
| Episodic memory (what happened) | `MemoryStore` (Kind.EPISODE), written by Learn and practice sessions | **new today**: study diary, "मैंने कल क्या पढ़ा?"; past chats were already searchable (`Memory.searchChats`) |
| Past chats as episodes | `StudyMemory.chatted` / `pastChats` (one EPISODE per chat: its first question), `search_chats` tool and the tutor's own reply both read it | **done 17 Dec**: by date ("what did I ask today?", "मैंने आज क्या पूछा?") and by meaning or words ("did we talk about magnets?"); a deleted chat takes its line with it; 88 old chats backfilled on the OPPO |
| Privacy | app-private files, `allowBackup=false`, nothing uploaded | memory screen to view and delete items: done (37c50d8) |

## Order

1. (done) Memory store in the SDK + the study app's first slice (facts, diary, forget), JVM-tested.
2. (done) Phone check of the slice on the OPPO.
3. (done) A "My memory" screen: list facts and diary lines, delete one, delete all.
4. (done 17 Dec) Past chats into the same store as episodes (one line per chat: date + first question), searched
   by date and meaning. Open: a Hindi question about an English chat ("पौधों" vs "plants") is not found yet.
5. SDK packaging: `AnuLM.create(context)` that wires engine + tools + packs + memory, and a sample app module
   that uses only the SDK (the proof that another app can use it).
6. Memory in the agent graph: a `recall` node before planning (facts the question needs), a `remember`
   tool the model can call (behind the Ask gate).
