# AnuLM SDK: on-device retrieval and graph workflows

Date 2026-12-16. Package `ai.anulm.sdk.rag` (pack store, search) and `ai.anulm.sdk.graph` (workflow engine)
in `mobile/android/anulm-sdk`. Everything runs on the phone, offline.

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
// Open (builds on first use; off the main thread)
object PackStores {
    fun open(context: Context, packBytes: ByteArray): Opened          // noBackupFilesDir/anulm_rag/<pack sha256>.sqlite
    fun open(dir: File, packBytes: ByteArray): Opened
    fun prune(context: Context, keepSha256: Set<String>)
    class Opened(val store: PackStore, val built: Boolean, val buildMs: Double, val file: File)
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

## Schema (SQL; `PackStore.ddl`, `pack_store.py ddl`, schema 1)

```sql
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
  -- schema, pack_id, pack_version, pack_sha256, chunks, class, subject, language, dims, model_sha256,
  -- prompt_query, min_cosine, rrf_k, depth, text_norm (pagetext-v1), built_by
CREATE TABLE chunks(id TEXT PRIMARY KEY, text TEXT NOT NULL, class INTEGER NOT NULL, subject TEXT NOT NULL,
  chapter TEXT NOT NULL, page TEXT, language TEXT NOT NULL, source TEXT NOT NULL, chapter_no INTEGER,
  topic TEXT NOT NULL, keys TEXT NOT NULL);                     -- rowid = place in the pack, from 1
CREATE VIRTUAL TABLE chunks_fts USING fts5(id UNINDEXED, words, keys,
  tokenize = "unicode61 remove_diacritics 0 categories 'L* N* Co M*'");   -- rowid = chunks.rowid
CREATE VIRTUAL TABLE chunks_vec USING vec0(id TEXT PRIMARY KEY, embedding float[256] distance_metric=cosine,
  class INTEGER, subject TEXT, language TEXT, chapter TEXT);  -- only when the pack has vectors
```

- `words` / `keys` hold normalised search words (the app's PageText.words rule: lower case, stop words out,
  Hindi vowel signs and virama removed, so OCR's "नयिम" finds नियम); `keys` = keys + topic + chapter, weighted 2
  in `bm25(chunks_fts, 0, 1, 2)`. The tokenizer keeps marks inside words; queries go through the same rule.
- Class and subject come from the pack manifest; unknown class is 0 and unknown text '' (vec0 metadata
  columns take no NULL). Vectors are the pack's float16 values stored as float32.
- Keyword search SQL:
  `SELECT c.rowid, bm25(chunks_fts, 0.0, 1.0, 2.0) AS s, chunks_fts.words, chunks_fts.keys FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ? AND c.class = ? ... ORDER BY s, c.rowid LIMIT 20`
- Vector search SQL:
  `WITH knn AS (SELECT id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = 20 AND class = ? ...) SELECT c.rowid, knn.distance FROM knn JOIN chunks c ON c.id = knn.id ORDER BY knn.distance, c.rowid`
- PC builder: `python -X utf8 edtech/packs/sqlite/pack_store.py build <pack> <out.sqlite>` (same DDL, rows and
  search); `compare <a> <b>` checks two stores row by row.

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
- Python: `edtech/packs/sqlite/test_pack_store.py` 7 (schema, counts, word rule, searches, filter, rebuild
  identical); needs `pip install sqlite-vec==0.1.9 pytest` in the Python used.
- Phone: `DevRagBench` (debug only): `--es ragbench ragbench_queries.jsonl`; writes `ragbench_out.json` and
  the phone-built `ragbench_store.sqlite`, compared with the PC build (identical).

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
