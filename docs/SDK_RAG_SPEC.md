# AnuLM SDK: on-device retrieval and graph workflows

Date 2026-12-16. Package `ai.anulm.sdk.rag` (pack store, search), `ai.anulm.sdk.graph` (workflow engine) and
`ai.anulm.sdk.decode` (constrained decoding for tool calls) in `mobile/android/anulm-sdk`. Everything runs on the
phone, offline. Store schema 2 (Hindi-safe words, pinned pack embeddings, a store shipped in the pack) and the
token grammar for tool calls are described in their own sections below; the scores table is from schema 1
(keyword search on these 72 questions is unchanged by schema 2: same words for text without joiners).

## Scores (OPPO CPH2681, Android 14; class 10 maths pack, 102 chunks)

72 student paraphrases (`edtech/packs/vectors/student_queries.jsonl`) plus 22 off-topic questions, filter
class 10 + maths. Settings are today's, unchanged: RRF k 60, depth 20 per list, min cosine 0.40, keys weight 2.
Nothing was tuned on these questions. "answered / right" follows the app: the first accepted hit of the top 3
(two shared words and at least half of them, or cosine >= 0.40), and whether its chapter is right.

| mode | chapter top-1 | chapter top-3 | chunk top-1 | answered / right | off-topic answered | ms per query (median / p95) |
|---|---|---|---|---|---|---|
| keyword, app rule (2 shared words) | 88.9 | 93.1 | 73.6 | 63.9 / 61.1 | 0 / 22 | 1.8 / 8.3 |
| keyword (FTS5, 1 shared word) | 93.1 | 100 | 75.0 | 63.9 / 61.1 | 0 / 22 | 1.1 / 1.4 |
| vector (sqlite-vec, 256d) | 95.8 | 98.6 | 81.9 | 98.6 / 94.4 | 0 / 22 | 95 / 250 |
| **hybrid (RRF)** | **98.6** | **100** | **83.3** | **98.6 / 97.2** | **0 / 22** | **96 / 251** |

- Per-query time for vector and hybrid is the question's EmbeddingGemma vector (median 93 ms, p95 248 ms on
  the phone CPU, 4 threads) plus the search (median 2.1 ms vector, 2.8 ms hybrid). Keyword search alone is 1-2 ms.
  EmbeddingGemma load: 2.9 s (first use). Two phone runs gave the same scores; the table is the second
  (`edtech/packs/sqlite/out/ragbench_oppo.json`).
- **Store build** (102 chunks, 256d): **~210-230 ms** once the app has settled (pack read and sha256 check 12 ms,
  writing the three tables ~220 ms); **1.6-2.7 s** when it runs at app launch, next to the main model loading.
  Opening an existing store: 14 ms. Store file 1,470,464 B. PC builder: 45 ms.
- PC (same store code, `edtech/packs/sqlite/score_store.py`, out/pc_scores.json): keyword 88.9/93.1 and
  93.1/100, vector 95.8/100, hybrid 98.6/100, answered/right hybrid 98.6/97.2, vector 98.6/94.4, 0/22 off-topic.
  These equal the earlier in-memory bench (`edtech/packs/vectors/out/bench.json`) on chapter top-1/top-3 for
  every mode, and on answered/right for keyword and hybrid.
- Phone vs PC: the phone-built store is identical to the PC-built one (schema, meta, every chunk, FTS row and
  vector: `pack_store.py compare`). Keyword rankings are identical for all 94 questions. Vector top-1 matches on
  91/94 and top-3 on 76/94: the query vectors differ a little between ONNX Runtime on ARM (1.32) and the PC
  (1.30): the phone's and PC's query vectors have cosine 0.997-0.999 (256d median 0.9988), so only near-ties
  swap; chapter scores agree except vector chapter top-3 (98.6 phone, 100 PC: one question).

## API (Kotlin)

```kotlin
// Open (copies the store shipped in the pack, or builds it, on first use; off the main thread)
object PackStores {
    fun open(context: Context, packBytes: ByteArray, embedderSha256: String? = null): Opened   // noBackupFilesDir/anulm_rag/<pack sha256>.sqlite
    fun open(dir: File, packBytes: ByteArray, embedderSha256: String? = null): Opened
    fun open(dir: File, packBytes: ByteArray, embedderSha256: String?, usePrebuilt: Boolean, opener: (File) -> SqlDb): Opened
    fun adopt(db: SqlDb, pack: Pack): Boolean          // take a store built elsewhere when its meta fits the pack
    fun prune(context: Context, keepSha256: Set<String>)
    enum class Source { EXISTING, PREBUILT, BUILT }
    class Opened(val store: PackStore, val built: Boolean, val buildMs: Double, val file: File,
                 val source: Source, val note: String?)   // note: vectors not usable (pack problem, other model)
}
object EmbedDrift {                                      // start-up check: phone embedder vs the pack's PC vectors
    fun check(store: PackStore, embedder: QueryEmbedder, samples: Int = 5, minCosine: Double = 0.98): Report
    class Report(val samples: List<Sample>, val minCosine: Double, val threshold: Double, val note: String?) { val ok: Boolean; val summary: String }
}
class PackStore(val db: SqlDb) : AutoCloseable {
    val info: Info        // packId, packSha256, chunks, dims, modelSha256, promptQuery, minCosine, rrfK, depth, ...
    fun search(query: String, mode: SearchMode = SearchMode.HYBRID, filter: Filter = Filter.NONE,
               embedder: QueryEmbedder? = null, queryVector: FloatArray? = null,
               options: SearchOptions = SearchOptions()): SearchResult
    companion object { fun build(db: SqlDb, pack: Pack, builtBy: String = "anulm-sdk"); fun ddl(dims: Int): List<String> }
}
enum class SearchMode { KEYWORD, VECTOR, HYBRID }
data class Filter(val classNo: Int? = null, val subject: String? = null, val language: String? = null, val chapter: String? = null)
data class SearchOptions(val k: Int = 3, val depth: Int? = null /* pack: 20 */, val rrfK: Int? = null /* pack: 60 */,
                         val minShared: Int = 1, val minCosine: Double? = null /* pack: 0.40 */, val keyWeight: Double = 2.0)
data class SearchResult(val query: String, val asked: SearchMode, val used: SearchMode, val hits: List<Hit>,
                        val queryWords: Int, val note: String?, val embedMs: Double, val searchMs: Double) {
    val fellBack: Boolean; val accepted: List<Hit>
}
data class Hit(val id: String, val text: String, val chapterNo: Int?, val chapter: String, val topic: String,
               val language: String, val source: String, val page: String?, val score: Double,
               val keywordRank: Int?, val vectorRank: Int?, val cosine: Double, val shared: Int, val accepted: Boolean)
interface QueryEmbedder { val modelSha256: String; fun embed(text: String): FloatArray }   // the app implements it
object Rules { fun rrf(rankings: List<List<Long>>, k: Int = 60); fun accept(shared, queryWords, cosine, minCosine); fun truncate(v, dims) }
```

Search order: the `Filter` is part of both SQL queries (FTS5 join on `chunks`, and the vec0 KNN metadata
constraint), so filtered-out chunks never take a place in either list. Then FTS5 BM25 (depth 20) and vec0 KNN
(depth 20), fused by RRF. VECTOR or HYBRID without a usable vector (no embedder, it throws, another model's
sha256, the pack has no vectors) runs KEYWORD: `used = KEYWORD`, `fellBack = true`, and `note` says why
("word search only: embedder failed: ..."). The embedder gets the pack's query prompt
(`task: search result | query: {query}`); its vector is cut to the pack's 256 dims and normalised.

## Schema (SQL; `PackStore.ddl`, `pack_store.py ddl`, schema 2)

```sql
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
  -- schema (2), pack_id, pack_version, pack_sha256, chunks, class, subject, language, dims, model_sha256,
  -- prompt_query, min_cosine, rrf_k, depth, text_norm (pagetext-v2), built_by,
  -- prompt_doc, embed_model, prompt_version, sources ("chunks.jsonl:<sha256> vectors.f16:<sha256>"), tokenize
CREATE TABLE chunks(id TEXT PRIMARY KEY, text TEXT NOT NULL, class INTEGER NOT NULL, subject TEXT NOT NULL,
  chapter TEXT NOT NULL, page TEXT, language TEXT NOT NULL, source TEXT NOT NULL, chapter_no INTEGER,
  topic TEXT NOT NULL, keys TEXT NOT NULL);                     -- rowid = place in the pack, from 1
CREATE VIRTUAL TABLE chunks_fts USING fts5(id UNINDEXED, words, keys,
  tokenize = "unicode61 remove_diacritics 2 categories 'L* N* Co M*'");   -- rowid = chunks.rowid
CREATE VIRTUAL TABLE chunks_vec USING vec0(id TEXT PRIMARY KEY, embedding float[256] distance_metric=cosine,
  class INTEGER, subject TEXT, language TEXT, chapter TEXT);  -- only when the pack has vectors
```

- `words` / `keys` hold normalised search words (TextNorm pagetext-v2: zero-width joiner / non-joiner removed,
  Unicode NFC, then the app's PageText.words rule: lower case, stop words out, Hindi vowel signs and virama
  removed, so OCR's "नयिम" finds नियम); `keys` = keys + topic + chapter, weighted 2 in `bm25(chunks_fts, 0, 1, 2)`.
  The tokenizer keeps marks inside words; queries go through the same rule. A store of another schema or word
  rule is deleted and made again on open.
- Class and subject come from the pack manifest; unknown class is 0 and unknown text '' (vec0 metadata
  columns take no NULL). Vectors are the pack's float16 values stored as float32.
- Keyword search SQL:
  `SELECT c.rowid, bm25(chunks_fts, 0.0, 1.0, 2.0) AS s, chunks_fts.words, chunks_fts.keys FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ? AND c.class = ? ... ORDER BY s, c.rowid LIMIT 20`
- Vector search SQL:
  `WITH knn AS (SELECT id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = 20 AND class = ? ...) SELECT c.rowid, knn.distance FROM knn JOIN chunks c ON c.id = knn.id ORDER BY knn.distance, c.rowid`
- PC builder: `python -X utf8 edtech/packs/sqlite/pack_store.py build <pack> <out.sqlite>` (same DDL, rows and
  search); `compare <a> <b>` checks two stores row by row.

## Hindi-safe words (store schema 2)

- FTS5 tokenizer `unicode61 remove_diacritics 2 categories 'L* N* Co M*'` (`PackStore.TOKENIZE`): the mark
  categories (Mn, Mc: vowel signs, virama, nukta) count as word characters, so a Hindi word is never split at a
  matra or halant (the default `unicode61` splits "त्रिभुज" so that "भुज" alone matches it; tested in
  `test_pack_store.py`). `remove_diacritics 2` folds Latin accents only.
- `TextNorm.clean` (pagetext-v2), at indexing and at query time, on the phone and in `pack_store.py`: remove
  U+200D / U+200C (zero-width joiner / non-joiner, which keyboards put after a virama for a half form and which cut
  a word in two before), then Unicode NFC (a nukta letter typed as one code point, ज़ U+095B, and as ज + ़ give
  one word). Then the old word rule (lower case, stop words, vowel signs and virama removed for OCR typos).
- Old stores (schema 1, pagetext-v1) are deleted and rebuilt on open. For text without joiners or precomposed
  nukta letters (all five class 6 packs and the class 10 pack, the 72 student questions) the words are identical
  to schema 1, so the scores table above is unchanged.

Keyword search only, k 3, 32 Hindi questions on 6 packs (20 pack questions from the packs' questions.jsonl, 12
written for this; none from an eval set; `edtech/packs/sqlite/hindi_queries.jsonl`), each as written ("clean")
and as a phone keyboard / OCR gives it ("typed": nukta letters as one code point, a ZWJ / ZWNJ after a joining
virama; 30 of 32 change). `hindi_fts_bench.py` on the PC and DevRagBench `hindi*` on the OPPO give the same
numbers on both (same SQLite FTS5); % of 32:

| words + tokenizer | set | chapter top-1 | chapter top-3 | chunk top-1 | chunk top-3 | OPPO query ms (median) |
|---|---|---|---|---|---|---|
| raw text, plain `unicode61` | clean | 100 | 100 | 75.0 | 93.8 | 1.3 |
| raw text, plain `unicode61` | typed | 96.9 | 100 | 71.9 | 93.8 | 1.4 |
| schema 1 (pagetext-v1, marks kept) | clean | 96.9 | 100 | 68.8 | 90.6 | 2.1 |
| schema 1 (pagetext-v1, marks kept) | typed | **78.1** | **87.5** | **59.4** | **71.9** | 1.4 |
| schema 2 (pagetext-v2) | clean | 96.9 | 100 | 68.8 | 90.6 | 0.9 |
| schema 2 (pagetext-v2) | typed | **96.9** | **100** | **68.8** | **90.6** | 1.0 |

Schema 2 makes typed questions score as clean ones (+18.8 chapter top-1, +18.7 chunk top-3 over schema 1). On clean
text it changes nothing: schema 1 already kept marks inside words. Plain `unicode61` on raw text is a little
better on clean phrase-like questions (both sides break at the same matras, and it keeps "a" / "an" which the
word rule drops), but it cannot match OCR spellings (नयिम / नियम), which is why the word rule stays.

## Pack embeddings made on the PC

- Chunk vectors are made once, on the PC (`edtech/packs/vectors/embed.py vectors`, EmbeddingGemma q4, document
  prompt `title: {chapter}: {topic} | text: {text}`, 256 dims, float16). The phone embeds only the student's
  question. Checked: `PackStores.open`, `PackStore.build` and `Pack.read` have no embedder at all; in the app the
  only embedder calls are the question (`Assistant.kt` `e.query(q)`, the StudyPack search) and DevRagBench's
  questions and drift check. No chunk is embedded on the phone anywhere else.
- The manifest pins the vectors: `embedding.model` + `revision`, `model_sha256` of every model file, `dims`,
  `count`, `dtype` float16, `prompt_doc`, `prompt_query`, and `prompt_version` (new in embed.py's output; the pack
  builders `class10_maths_hi/build_pack.py` and `class6_build.py` still have to copy it into the manifest). The
  SDK uses the vectors only when `model_sha256["onnx/model_q4.onnx"]` is a sha256 and every vector is finite with
  length 1 (float16 rounding allowed); otherwise the pack is keyword-only and `Pack.vectorNote` /
  `Opened.note` say why. A query vector from another model is refused at search time (words only, with a note)
  and `PackStores.open(..., embedderSha256)` flags it at open.
- The store keeps the pins in meta (`model_sha256`, `embed_model`, `prompt_doc`, `prompt_version`, `sources` =
  the sha256 of chunks.jsonl and vectors.f16).
- **Store shipped in the pack**: `python -X utf8 edtech/packs/sqlite/pack_store.py embed-store <in.pack> <out.pack>`
  adds `store.sqlite` (the PC build, same schema) to the pack, listed in `files` with its sha256 and described by
  `manifest.store` {file, schema, text_norm, tokenize, sqlite_vec}. `PackStores.open` copies it when the schema
  and word rule are this SDK's and its meta rows equal the ones the pack gives (`PackStore.meta`: same sources,
  settings and pins); then only `pack_sha256` and `built_by` ("pc+prebuilt") are set. Anything else: built from
  chunks + vectors as before (`Opened.source` says which: EXISTING, PREBUILT, BUILT). The class 10 pack grows
  from 95,025 B to 231,776 B with its store (the 1.47 MB store zips to about 137 KB).

Open the class 10 maths pack (102 chunks, 256-dim vectors, 1.47 MB store) on the OPPO, empty folder each time,
5 runs per round, 2 rounds (DevRagBench `store*`, `edtech/packs/sqlite/out/store_open_oppo.json`):

| first open | median ms (round 1 / round 2) | range ms | open again (store exists) |
|---|---|---|---|
| store shipped in the pack (PREBUILT) | 202 / 66 | 55 - 373 | 1.4 - 10 ms |
| built from chunks + vectors (BUILT) | 375 / 378 | 314 - 1057 | 1.4 - 4.4 ms |

Both stores have the same meta (apart from built_by) and give the same keyword top 3 on 4 test questions.
The win is small for a 102-chunk pack (about 0.2-0.3 s once per pack version) and grows with pack size; the cost
is 137 KB more download per pack.

## Embedder drift check

`EmbedDrift.check(store, embedder, samples = 5, minCosine = 0.98)`: after the embedder has loaded, embeds 5
chunk texts spread over the pack (first, last, between) with the pack's document prompt, cuts them to the pack's
dims and compares with the stored vectors. `ok` when every cosine is >= 0.98; otherwise `summary` says to check
the embedder and the pack (the app should log it and may search by words). It does not run (note) for a pack
without vectors, without `prompt_doc` (schema 1 stores), or for an embedder of another model.

```kotlin
val d = EmbedDrift.check(store, embedder)            // off the main thread, once per pack after the embedder loads
if (!d.ok) Log.w("RAG", d.summary)
```

On the OPPO (EmbeddingGemma q4 via GemmaQueryEmbedder, class 10 pack made on the PC): load 2.98 s, check 3.05 s for
5 chunks (0.49 - 0.95 s each), cosines 0.9985 - 0.9989, ok. Run it once per pack version in the background, not on
every start.

## Constrained decoding for tool calls (`ai.anulm.sdk.decode`)

```kotlin
interface TokenConstraint { fun allowed(prefix: ByteArray): IntArray; fun done(prefix: ByteArray): Boolean }
interface GrammarState { fun next(b: Int): GrammarState?; val done: Boolean }     // a byte grammar, immutable
class TokenVocab(bytes: Array<ByteArray>, eosId: Int, special: Set<Int>) {        // TokenVocab.of(BpeTokenizer)
    fun allowedFrom(start: GrammarState): IntArray }
class GrammarConstraint(vocab: TokenVocab, start: GrammarState) : TokenConstraint
class ToolCallGrammar(tools: List<Spec>, bare: List<String>) {
    companion object { fun from(registry: ToolRegistry, bare: List<String> = emptyList(), argsNeeded: Set<String> = emptySet()) }
    class Context(message: String = "", results: List<String> = emptyList())
    fun constraint(vocab: TokenVocab, ctx: Context = Context()): GrammarConstraint
    fun state(prefix: ByteArray, ctx: Context = Context()): String      // "bad" | "open" | "done"
    fun parse(text: String, ctx: Context = Context()): Call?
}
object ConstrainedDecoding { fun greedy(model: Model, vocab: TokenVocab, c: TokenConstraint, prompt: IntArray, maxNew: Int): Result }
// AnuLMEngine
val vocab: TokenVocab
fun generateConstrained(promptIds: IntArray, maxNew: Int, constraint: TokenConstraint): ConstrainedDecoding.Result
     // Result(ids, text, complete, stoppedBy: eos|done|dead_end|max_new, modelSteps, forced, maskMs, prefillMs, decodeMs)
// Tools.kt: Param(name, description, required, type: ArgType = Text); ArgType.Text | Number | OneOf(values) | Copied(fromResults)
```

- The format is the app's (ToolCall.kt, what the model was trained on): `" name"` alone (a tool without
  arguments, or a bare word such as `answer`, `unsupported`, `done`), or
  `" name {\"key\": \"value\", \"key2\": \"value2\"}"`. Only registered tools whose policy is ALLOW or ASK can be
  named (NEVER tools cannot be written at all), each key once and only the tool's own, required keys before `}`,
  values by `ArgType`: text without a quote (not blank, no control characters), a number `-?d+(.d+)?`, one of an
  enum's values, or whole words copied from the message (or a tool result for `Copied(fromResults = true)`).
  A prefix with no valid continuation is refused at once (`", "` when no key is left), so decoding cannot get stuck.
- Masking is over the whole 32,768-token vocabulary: the tokens are kept sorted by bytes, and one walk feeds each
  token's bytes through the grammar, reusing the shared start with the previous token and skipping every token
  that starts with a refused prefix (a token trie walked as a list). Multi-token names and values work as the
  model splits them. Allowed sets are cached per grammar state. On the PC JVM six allowed sets on the real
  vocabulary take 24 ms in all (free text allows 31,034 tokens, a copied value 14); they equal a brute-force check.
- The greedy loop takes the best-scoring allowed token (ties: lowest id, as torch.argmax); a token that is the
  only choice is not scored but fed to the model together with the next one, and when only the end is allowed
  it stops without another model step.
- In the app: `ToolCall.registry(off)` / `ToolCall.grammar(multiStep, off)` build the grammar from the app's
  tools (copied values, free flashlight / volume slots, tools the person turned off are NEVER);
  `ToolCall.decode(engine, prompt, msg, results, off)` uses it when `ToolCall.tokenGrammar` (default true) and
  falls back to the byte grammar (`constrainedGreedy` over the top 256 tokens, today's path) when the token
  grammar does not give a complete call. `ToolCallGrammarTest` (app) checks the SDK grammar says the same as
  `ToolCall.state` on 740 prefixes of 21 calls (the one intended difference: `", "` with no key left).

```kotlin
val tools = ToolRegistry().apply {
    register(Tool("set_alarm", "Set an alarm", listOf(Param("time", required = true, type = ArgType.Copied())), Policy.ASK)) { a -> ToolResult.ok("alarm ${a["time"]}") }
    register(Tool("flashlight", "Torch", listOf(Param("state", required = true, type = ArgType.OneOf(listOf("on", "off")))), Policy.ALLOW)) { ToolResult.ok("ok") }
    register(Tool("send_sms", "Send an SMS", listOf(Param("contact", required = true)), Policy.NEVER)) { ToolResult.ok("") }
}
val grammar = ToolCallGrammar.from(tools, bare = listOf("answer"))          // send_sms cannot be written
val msg = "kal 6 baje ka alarm lagao"
val r = engine.withAdapter(true) {
    engine.generateConstrained(engine.tok.encode("Question: फ़ोन टूल कॉल: $msg\nAnswer:"), 48,
        grammar.constraint(engine.vocab, ToolCallGrammar.Context(msg)))
}
val call = if (r.complete) grammar.parse(r.text, ToolCallGrammar.Context(msg)) else null   // else: parse + repair, or ask again
if (call != null && call.tool != "answer") tools.invoke(call) { askPerson(it) }             // the gate still decides
```

30 tool commands written for this (`mobile/android/anulm-sdk/bench/toolbench_commands.jsonl`; checked against
mobile/eval, data/omni test / eval / train sets, mobile/agent sets and agent_golden: no exact overlap), OPPO,
model v11 adapter, greedy, max 48 new tokens, DevRagBench `tool*` (`bench/out/toolbench_oppo.json`). Valid = a
complete call by the app's grammar (known tool, its own keys once, values copied from the message):

| decoding | valid | named a tool | ms per call (median / p95 / max) |
|---|---|---|---|
| free (no grammar, parsed after) | 93.3 % (28/30) | 23 | 753 / 1236 / 1997 |
| byte grammar, top 256 tokens (the app today) | 100 % | 25 | 762 / 1222 / 2080 |
| token grammar, whole vocabulary (`generateConstrained`) | 100 % | 25 | **703 / 1114 / 1631** |
| token grammar, call / send_sms / send_email off | 100 % | 21 (never an off tool) | 615 / 1103 / 1519 |

- Free decoding's two failures: a repeated `"text"` key, and a time value not in the message ("eight baje").
- Token and byte grammar wrote the same call on 29 of 30 (one copied value ended one word earlier). The token
  grammar is about 8 % faster than the byte grammar: forced tokens are fed together with the next step and it
  stops without a model step when only the end is allowed. Masking costs 15 ms per call (median; 64 ms when a
  value is free text, as flashlight / volume, since 31k tokens are allowed there). The vocabulary is sorted once
  per engine: 534 ms.
- Valid is not right: the grammar fixes the form, the model still picks the tool and the words. Wrong but valid
  here: volume up / down swapped (2), "open my notes" as add_note, a phone number as `answer`, "what time is it"
  as set_reminder, "tell Neha ..." as set_reminder, and a `number` value "raha" in send_sms. These are model
  errors for the next adapter's training set, not decoding errors.

## Graph engine (`ai.anulm.sdk.graph`, pure Kotlin)

```kotlin
const val START = "__start__"; const val END = "__end__"
class StateGraph<S> {
    fun addNode(name: String, fn: suspend (S) -> S): StateGraph<S>
    fun addToolNode(name: String, tools: ToolRegistry, call: (S) -> Call?, apply: (S, Outcome) -> S): StateGraph<S>
    fun addEdge(from: String, to: String): StateGraph<S>
    fun addConditionalEdges(from: String, targets: Set<String>, route: (S) -> String): StateGraph<S>
    fun compile(maxSteps: Int = 25): Graph<S>            // checks targets exist, every node has a way out
}
class Graph<S> { suspend fun run(initial: S): RunResult<S>; suspend fun resume(at: RunResult.Interrupted<S>, approved: Boolean): RunResult<S> }
sealed class RunResult<S> { Done; Interrupted(node, call, reason = "waiting for approval"); StepLimit(maxSteps); Failed(node, error) }
```

- A tool node runs through `ToolRegistry` (Tools.kt): ALLOW runs; NEVER is refused and the handler is never
  called; ASK returns `Interrupted` before anything runs, and `resume(at, approved)` runs it (yes) or declines
  it (no). The gate is checked again at resume, so a tool switched to NEVER meanwhile is refused. Calls with an
  unknown tool or wrong arguments are refused without asking (`ToolRegistry.check`, new).
- Steps count across interrupt and resume; a node or route that throws gives `Failed` with the state before it.
- `AgentGraph.build(planner, tools)`: plan -> (tool -> plan)* -> END. `Planner` is AnuLM in the app (Agent.kt's
  prompt and parser behind `fun interface Planner { suspend fun plan(state: AgentState): PlanStep }`).
- `RagGraph.build(retriever, answerer, check = WordSupport())`: retrieve -> answer -> check -> END.
  `check` marks an answer that the accepted book text does not support (or that has no accepted book text)
  as `"पक्का नहीं: ..."` (question in Devanagari) or `"Not sure: ..."`. `WordSupport`: at least half of the
  answer's non-number search words are in the hits' text; an answer of fewer than 3 such words (e.g. a number)
  passes when there is an accepted hit. It is a simple lexical check; `SupportCheck` can be replaced.

## Example (app)

```kotlin
// Once, on the assistant's worker thread:
val opened = PackStores.open(context, context.assets.open("packs/class10_maths_hi_v2.pack").use { it.readBytes() })
val store = opened.store
val embedder: QueryEmbedder? = GemmaQueryEmbedder.open(context)     // null: words only, said in each result

// Plain search:
val r = store.search("AP ka 10th term kaise nikale", SearchMode.HYBRID, Filter(classNo = 10, subject = "maths"), embedder)
val best = r.accepted.firstOrNull()            // null: not in the book -> say so, do not guess
if (r.fellBack) Log.i("Search", r.note!!)      // e.g. "word search only: no embedder ..."

// The RAG graph with AnuLM writing the answer:
val rag = RagGraph.build(
    retriever = RagGraph.storeRetriever(store, embedder),
    answerer = { q, hits -> engine.generate(promptWithBookText(q, hits)) },
)
when (val out = rag.run(RagState(question, Filter(classNo = 10, subject = "maths")))) {
    is RunResult.Done -> show(out.state.final!!, sources = out.state.hits)   // "पक्का नहीं: ..." when unsupported
    else -> show(fallbackAnswer)
}

// An agent with gated tools:
val agent = AgentGraph.build(planner = { s -> anulmPlan(s) }, tools = toolRegistry)
var res = agent.run(AgentState("6 baje alarm lagao"))
if (res is RunResult.Interrupted) res = agent.resume(res, approved = askPerson(res.call))   // never auto-approve
```

## Native library and licences

- `libanulm_sqlite.so` (arm64-v8a), built by the SDK's CMake (`anulm-sdk/src/main/cpp/CMakeLists.txt`,
  NDK 27.1.12297006, CMake 3.22.1): SQLite 3.55.0 amalgamation with FTS5, sqlite-vec v0.1.9 compiled in
  (`SQLITE_CORE`, NEON on), and a 120-line JNI layer (`anulm_sqlite_jni.c`; UTF-8 byte arrays, no modified
  UTF-8). No run-time extension loading (`SQLITE_OMIT_LOAD_EXTENSION`), temp store in memory, 16 KB pages.
  **1,469,832 B in the APK** (stored uncompressed; stripped at link). Android's system SQLite is not used.
- Vendored sources (unmodified; `cpp/VENDORED.txt` has URLs and hashes): `sqlite/sqlite3.c` 9,796,105 B and
  `sqlite3.h` 699,967 B; `sqlite-vec/sqlite-vec.c` 320,026 B and `sqlite-vec.h` 830 B.
- JVM tests use `org.xerial:sqlite-jdbc:3.55.0.0` (Apache-2.0, test only) and the PyPI wheel's `vec0.dll`.

Notes for `edtech/licences.json` (that file was not edited):

| name | version | source | sha256 | licence |
|---|---|---|---|---|
| sqlite-vec (amalgamation) | v0.1.9 (commit e9f598ab) | https://github.com/asg017/sqlite-vec/releases/download/v0.1.9/sqlite-vec-0.1.9-amalgamation.tar.gz | `3acd67cb4aff080c7050926fd3cf8227905fe5b7ee3829d8ee5024ab1283cf61` (= GitHub asset digest) | MIT OR Apache-2.0; we take MIT, text in VENDORED.txt; "Copyright (c) 2024 Alex Garcia" must ship in the app's licences screen |
| sqlite-vec (PyPI, PC tools) | 0.1.9 | https://pypi.org/project/sqlite-vec/0.1.9/ (`sqlite_vec-0.1.9-py3-none-win_amd64.whl`) | `4a28dc12fa4b53d7b1dced22da2488fade444e96b5d16fd2d698cd670675cf32` | MIT OR Apache-2.0 |
| SQLite amalgamation | 3.55.0 | https://sqlite.org/2026/sqlite-amalgamation-3550000.zip | `c3408626159420e3096ff78825648787eb92e3e1250ecbae1ea096cfeb1fd782` (sha3-256 `d1ae05ff…4214` as on sqlite.org) | public domain |
| sqlite-jdbc (tests only) | 3.55.0.0 | Maven Central `org.xerial:sqlite-jdbc` | (Gradle-verified) | Apache-2.0 |

No model was downloaded. EmbeddingGemma is the one already on the phone and PC.

## Tests

- SDK JVM: `GraphTest` 13 (linear run, conditional routing, loops, step limit, bad route, throwing node,
  compile checks, ALLOW runs, NEVER blocks, ASK interrupt + resume yes / no, policy changed while waiting,
  bad calls refused without asking, step limit across resume), `RagGraphTest` 5, `RulesTest` 9 (RRF, accept
  rule, filter SQL, truncation, float16, word rule, FTS query quoting), `PackStoreJdbcTest` 8 (the real pack
  through the store code over JDBC + sqlite-vec: tables joined by id, keyword, vector self-match, hybrid, filter
  on both lists, embedder missing / throwing / other model, query prompt, min shared words).
- SDK JVM, schema 2 and decoding (88 SDK tests in all, 0 failures): `RulesTest` +1 (joiners, NFC);
  `PrebuiltStoreTest` 8 (manifest pins read, unpinned / broken vectors not used, other-model embedder flagged,
  shipped store copied then reused and equal to a phone build, mismatched or old-schema shipped store rebuilt,
  drift check ok / refused, document prompt); `ToolCallGrammarTest` 11 (NEVER tools cannot be written, keys,
  enums, numbers, copied values, multi-token names, token masks equal a brute-force check, greedy over a fake
  model, forced tokens fed together, dead ends refused, the real 32k vocabulary).
- App JVM: `ToolCallGrammarTest` 3 (the SDK grammar agrees with ToolCall.state on 740 prefixes; parse; off tools).
- Python: `edtech/packs/sqlite/test_pack_store.py` 10 (schema, counts, word rule v2, searches, filter, rebuild
  identical, pins in meta, the tokenizer does not split at matras, unpinned vectors not used, shipped store equal);
  needs `pip install sqlite-vec==0.1.9 pytest` in the Python used.
- Phone: `DevRagBench` (debug only): `--es ragbench ragbench_queries.jsonl`; writes `ragbench_out.json` and
  the phone-built `ragbench_store.sqlite`, compared with the PC build (identical). `--es ragbench
  hindi_fts_queries.jsonl` / `store_<pack>.pack` / `toolbench_commands.jsonl` run the three benches above and
  write `<file>.out.json` next to the input.

## Open points

1. Phone and PC query vectors differ slightly (ONNX Runtime 1.32 arm64 vs 1.30 x86; cosine >= 0.997). Rankings of
   the vector list differ on some near-ties; chapter-level scores are within one question.
2. `WordSupport` is lexical. A worked answer with new words (or a translation into English of Hindi book
   text) can be marked "Not sure" even when right; a meaning check (cosine of answer and hit with the same
   embedder) would be better and fits the `SupportCheck` interface.
3. vec0 keeps vectors in 1,024-row chunks, so a 102-chunk store is 1.47 MB on disk (mostly empty chunk
   space); fine for packs, worth `chunk_size=` for many small packs.
4. The app still uses StudyPack's in-memory search; wiring the SDK store in is the owner's next step.
5. Build the store after the main model has loaded (or in a background job after a pack install): at app
   launch it took 1.6-2.7 s instead of ~0.2 s.
6. The app's tool calls still go through Assistant.kt's own `constrainedGreedy` calls; `ToolCall.decode` (token
   grammar, byte grammar as fallback, flag `ToolCall.tokenGrammar`) is ready but Assistant.kt has to call it and
   pass the tools turned off in AgentPrefs.
7. StudyPack / PageText (the app's in-memory search) still use the v1 word rule: typed Hindi with joiners or
   precomposed nukta letters loses there until they call `TextNorm.clean` (or the SDK store replaces them).
8. The pack builders (`class10_maths_hi/build_pack.py`, `class6_build.py`) should copy `prompt_version` from
   embed.py into the manifest; until then `prompt_version` in meta is empty (the drift check still works).
9. The constrained grammar makes every call well formed, not right: the remaining errors are the model's (see
   the tool table).
