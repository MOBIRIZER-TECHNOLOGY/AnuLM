# AnuLM Android SDK (`:anulm-sdk`)

On-device AnuLM for Android apps: the runtime, tools behind Allow / Ask / Never gates, and an on-demand
model download. Package `ai.anulm.sdk`, minSdk 26, arm64-v8a. Local only for now: not published to any
Maven repository, and the model is not uploaded anywhere (see "Not done yet").

## What is in it

| Part | Classes | What it does |
|---|---|---|
| Runtime | `AnuLMEngine`, `BpeTokenizer` (+ `assets/tokenizer.json`), `AdapterGate`, `Mel`, `Vision`, `RepeatGuard` | Loads the exported `.pte` (ExecuTorch 1.5.1, memory-mapped), text generation, the one-file adapter switch, speech (log-mel) and photo (SigLIP) inputs |
| Tools | `ToolRegistry`, `Tool`, `Param`, `Policy`, `Call`, `Outcome`, `PolicyStore` | Tools the model may call; the gate is checked in code on every call |
| Download | `ModelDownloader`, `ModelManifest`, `ModelFile`, `DownloadException` | Resumable, checksum-checked, free-space-checked download of the model files |
| Retrieval | `PackStores`, `PackStore`, `SearchMode`, `Filter`, `QueryEmbedder`, `NativeSqlite` (`libanulm_sqlite.so`: SQLite 3.55 FTS5 + sqlite-vec 0.1.9) | One SQLite store per study pack, built on the phone; keyword / vector / hybrid (RRF) search with filters ([docs/SDK_RAG_SPEC.md](../../../docs/SDK_RAG_SPEC.md)) |
| Workflows | `StateGraph`, `Graph`, `RunResult`, `AgentGraph`, `RagGraph` | LangGraph-style graphs; tool nodes behind the Allow / Ask / Never gate (Ask interrupts and resumes); the standard retrieve -> answer -> check RAG graph |

### Tools

```kotlin
val tools = ToolRegistry(myPolicyStore)          // the person's choices; MemoryPolicyStore by default
tools.register(Tool("set_alarm", "Set an alarm", listOf(Param("time", required = true)), Policy.ASK)) { args ->
    ToolResult.ok("Alarm set for ${args["time"]}")
}
when (val o = tools.invoke(call, confirm = { c -> showDialogAndWait(c) })) {
    is Outcome.Ran -> o.result
    is Outcome.Declined -> "You said no"
    is Outcome.Refused -> "Not allowed: ${o.reason}"   // POLICY_NEVER, UNKNOWN_TOOL, BAD_ARGUMENTS, HANDLER_FAILED
}
```

- `NEVER`: the handler is never called. `ASK`: only after `confirm` returns true; an exception or no answer is no.
  `ALLOW`: runs. Unknown tools are `NEVER`.
- Unknown tools, missing required arguments and undeclared arguments are refused before the gate is asked.
- The model only produces a `Call`; handlers are reachable only through `invoke`.

### Download

```kotlin
val m = ModelManifest.parse(assets.open("model_manifest.json").bufferedReader().readText())
val dl = ModelDownloader(freeBytes = { StatFs(it.path).availableBytes })
if (!dl.ready(m, dir)) dl.download(m, dir, progress = { done, total -> ... }, cancelled = { paused })
```

- The manifest ships inside the app (names, urls, SHA-256, sizes), so checksums come from the APK.
- `<name>.part` files resume with HTTP Range (start over if the server ignores Range); free space for what is
  missing plus a margin is checked before any byte; SHA-256 is checked before the rename; `<name>.sha256`
  records what was checked, so a new model of the same size is fetched again.
- https only (plain http only to 127.0.0.1 / localhost / 10.0.2.2 for local tests); redirects followed, never
  https to http; placeholder urls (`REPLACE_ME`) are refused.

## The app as first user

- The app depends on `:anulm-sdk` for the runtime and the download.
- **Offline mode**: the APK ships without the model (46.6 MB). With no model, the first screen offers
  "Download the model (508 MB)", Pause / Resume (also after the app is killed), a mobile-data warning, and
  "Choose model file". Tested on the emulator against `tools/serve_model.py` through `adb reverse`.
- The app's agent still enforces its own Allow / Ask / Off rules (`AgentPrefs`, `ChatViewModel`).

## Tests

`gradlew :anulm-sdk:testDebugUnitTest` (JVM): 33 tests, including a local socket HTTP server for resume, cut
connections, pause, redirects, checksum and space, and the tool gates.

## Not done yet (next steps)

1. **Route the app's tools through `ToolRegistry`**: register the app's 13 tools, back `PolicyStore` with
   `AgentPrefs` (Off = NEVER), and make "do all" / the plan card the `confirm` for ASK, so the gate is the SDK's
   in one place.
2. **Download in the background** (WorkManager, a notification with progress), so it survives the app being
   closed; today it resumes when the app is opened again.
3. **A model server**: the manifest's url is a placeholder. Choosing Hugging Face (public or private) or
   another host, and uploading the model, waits for the owner's decision.
4. **Publishing the SDK** (an AAR on a Maven repository), its public API review, and a sample app.
5. A facade (`AnuLM.open(dir)`: tokenizer + engine + prompts in one call) once the app's `Assistant` moves in.
