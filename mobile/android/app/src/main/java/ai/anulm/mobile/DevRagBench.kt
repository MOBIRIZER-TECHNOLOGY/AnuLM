package ai.anulm.mobile

import ai.anulm.sdk.graph.RagGraph
import ai.anulm.sdk.graph.RagState
import ai.anulm.sdk.rag.EmbedDrift
import ai.anulm.sdk.rag.Filter
import ai.anulm.sdk.rag.Hit
import ai.anulm.sdk.rag.NativeSqlite
import ai.anulm.sdk.rag.PackStore
import ai.anulm.sdk.rag.PackStores
import ai.anulm.sdk.rag.QueryEmbedder
import ai.anulm.sdk.rag.SearchMode
import ai.anulm.sdk.rag.SearchOptions
import ai.anulm.sdk.rag.SearchResult
import android.content.Context
import android.util.Log
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Debug only: scores the SDK's pack store (SQLite FTS5 + sqlite-vec) on the phone, keyword vs vector vs hybrid.
 *
 *   adb push edtech/packs/sqlite/out/ragbench_queries.jsonl /sdcard/Android/data/ai.anulm.mobile/files/
 *   adb shell am start -n ai.anulm.mobile/.MainActivity --es ragbench ragbench_queries.jsonl
 *   (wait for "DevRagBench: DONE" in logcat) adb pull .../files/ragbench_out.json
 *
 * Input: one JSON per line {"q", "chapter_no" (null: off-topic), "chunk"}. Settings are the pack's own (fusion k 60,
 * depth 20, min_cosine 0.40), unchanged; the filter is class 10 + maths. Writes ragbench_out.json (scores, latency,
 * store build time, every query's top 3 per mode) and ragbench_store.sqlite (the phone-built store, to compare
 * with the PC builder: edtech/packs/sqlite/pack_store.py compare) to the app's external files folder.
 */
object DevRagBench {
    private const val TAG = "DevRagBench"
    private const val PACK = "packs/class10_maths_hi_v2.pack"
    private val MODES = listOf(Triple("keyword_min2", SearchMode.KEYWORD, 2), Triple("keyword", SearchMode.KEYWORD, 1),
        Triple("vector", SearchMode.VECTOR, 1), Triple("hybrid", SearchMode.HYBRID, 1))

    /**
     * [file] picks the bench by its name: `hindi*` the keyword search on Hindi questions, schema 1 against schema 2
     * ([hindiBench]); `store*` a pack with a store built on the PC: open times shipped vs built, and the embedder
     * drift check ([storeBench]); `tool*` tool calls with and without the token grammar ([toolBench]); anything
     * else the retrieval bench below. Output: `<file>.out.json` (ragbench_out.json for the retrieval bench).
     */
    fun run(ctx: Context, file: String) {
        val dir = ctx.getExternalFilesDir(null)!!
        val out = JSONObject()
        val name = when {
            file.startsWith("hindi") || file.startsWith("store") || file.startsWith("tool") -> "$file.out.json"
            else -> "ragbench_out.json"
        }
        try {
            when {
                file.startsWith("hindi") -> hindiBench(ctx, dir, file, out)
                file.startsWith("store") -> storeBench(ctx, dir, file, out)
                file.startsWith("tool") -> toolBench(ctx, dir, file, out)
                else -> report(ctx, dir, file, out)
            }
        } catch (e: Throwable) {
            Log.e(TAG, "failed", e)
            out.put("error", e.toString())
        }
        File(dir, name).writeText(out.toString(1))
        Log.i(TAG, "DONE")
    }

    // ---------------------------------------------------------------- Hindi keyword search, schema 1 vs 2

    /**
     * edtech/packs/sqlite/hindi_fts_bench.py on the phone: rows {q, typed, pack, chapter_no, chunk}; each question
     * (as written, and in its typed form) is searched in its own pack's words, keyword only, k 3, with
     * `default` (raw text, plain unicode61), `schema1` (pagetext-v1, the old tokenizer) and `schema2` (pagetext-v2,
     * the store's tokenizer now). The same SQLite FTS5 as the store, on the phone.
     */
    private fun hindiBench(ctx: Context, dir: File, file: String, out: JSONObject) {
        val rows = File(dir, file).readLines().filter { it.isNotBlank() }.map { JSONObject(it) }
        out.put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}, Android ${android.os.Build.VERSION.RELEASE}")
        val packs = rows.map { it.getString("pack") }.distinct().associateWith { p ->
            ai.anulm.sdk.rag.Pack.read(ctx.assets.open("packs/$p.pack").use { it.readBytes() }) }
        val raw = { t: String -> t.lowercase().split(Regex("\\s+")).filter { it.isNotEmpty() } }
        val configs = listOf(
            Triple("default", "unicode61", Pair(raw, raw)),
            Triple("schema1", "unicode61 remove_diacritics 0 categories 'L* N* Co M*'",
                Pair({ t: String -> ai.anulm.sdk.rag.TextNorm.words(t, clean = false) }, { q: String -> ai.anulm.sdk.rag.TextNorm.queryWords(q, clean = false) })),
            Triple("schema2", ai.anulm.sdk.rag.PackStore.TOKENIZE,
                Pair({ t: String -> ai.anulm.sdk.rag.TextNorm.words(t) }, { q: String -> ai.anulm.sdk.rag.TextNorm.queryWords(q) })))
        val scores = JSONObject(); val top = JSONObject(); val ms = JSONObject()
        val scratch = File(ctx.cacheDir, "hindibench").apply { deleteRecursively(); mkdirs() }
        for ((name, tok, fns) in configs) {
            val (wfn, qfn) = fns
            val dbs = packs.mapValues { (p, pack) ->
                NativeSqlite.open(File(scratch, "$name-$p.sqlite")).also { db ->
                    db.exec("CREATE TABLE chunks(id TEXT PRIMARY KEY, chapter_no INTEGER)")
                    db.exec("CREATE VIRTUAL TABLE chunks_fts USING fts5(id UNINDEXED, words, keys, tokenize = \"$tok\")")
                    db.transaction {
                        pack.chunks.forEachIndexed { i, c ->
                            db.execute("INSERT INTO chunks(rowid, id, chapter_no) VALUES (?,?,?)", listOf(i + 1L, c.id, c.chapterNo))
                            db.execute("INSERT INTO chunks_fts(rowid, id, words, keys) VALUES (?,?,?,?)", listOf(i + 1L, c.id,
                                wfn(c.text).joinToString(" "), wfn(c.keys + " " + c.topic + " " + c.chapter).joinToString(" ")))
                        }
                    }
                }
            }
            for (set in listOf("q", "typed")) {
                val times = ArrayList<Double>()
                val res = rows.map { r ->
                    val t0 = System.nanoTime()
                    val match = ai.anulm.sdk.rag.TextNorm.ftsQuery(qfn(r.getString(set)))
                    val hits = if (match == null) emptyList() else runCatching {
                        dbs.getValue(r.getString("pack")).query("SELECT c.id, c.chapter_no, bm25(chunks_fts, 0.0, 1.0, 2.0) AS s FROM chunks_fts " +
                            "JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ? ORDER BY s, c.rowid LIMIT 3", listOf(match)) {
                            it.string(0)!! to (if (it.isNull(1)) null else it.int(1)) }
                    }.getOrDefault(emptyList())
                    times += (System.nanoTime() - t0) / 1e6
                    hits
                }
                val key = "$name/" + (if (set == "q") "clean" else "typed")
                scores.put(key, scoreKeyword(rows, res))
                top.put(key, JSONArray(res.map { it.firstOrNull()?.first }))
                ms.put(key, stats(times))
            }
            dbs.values.forEach { it.close() }
        }
        scratch.deleteRecursively()
        out.put("scores", scores); out.put("top1", top); out.put("query_ms", ms)
    }

    private fun scoreKeyword(rows: List<JSONObject>, res: List<List<Pair<String, Int?>>>): JSONObject {
        var t1 = 0; var t3 = 0; var k1 = 0; var k3 = 0; var none = 0
        rows.forEachIndexed { i, r ->
            val h = res[i]; val ch = r.getInt("chapter_no"); val chunk = r.getString("chunk")
            if (h.isEmpty()) none++
            if (h.firstOrNull()?.second == ch) t1++
            if (h.take(3).any { it.second == ch }) t3++
            if (h.firstOrNull()?.first == chunk) k1++
            if (h.take(3).any { it.first == chunk }) k3++
        }
        fun pct(x: Int) = Math.round(1000.0 * x / rows.size) / 10.0
        return JSONObject().put("n", rows.size).put("chapter_top1", pct(t1)).put("chapter_top3", pct(t3))
            .put("chunk_top1", pct(k1)).put("chunk_top3", pct(k3)).put("no_hit", none)
    }

    // ---------------------------------------------------------------- store shipped in the pack vs built; drift check

    /**
     * [file]: a pack in the app's files folder with the PC-built store inside (pack_store.py embed-store). Times
     * PackStores.open five times each, in empty folders: the shipped store copied (PREBUILT), the store built from
     * chunks + vectors (BUILT), and the existing store opened again; then the embedder drift check on that store.
     */
    private fun storeBench(ctx: Context, dir: File, file: String, out: JSONObject) {
        val bytes = File(dir, file).readBytes()
        out.put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}, Android ${android.os.Build.VERSION.RELEASE}")
        out.put("pack_bytes", bytes.size)
        val opener = { f: File -> NativeSqlite.open(f) as ai.anulm.sdk.rag.SqlDb }
        val runs = JSONObject()
        for ((name, pre) in listOf("prebuilt" to true, "built" to false, "prebuilt2" to true, "built2" to false)) {
            val times = JSONArray(); val again = JSONArray(); var source = ""; var size = 0L
            repeat(5) {
                val d = File(ctx.cacheDir, "storebench").apply { deleteRecursively(); mkdirs() }
                val t0 = System.nanoTime()
                val o = PackStores.open(d, bytes, null, pre, opener)
                times.put((System.nanoTime() - t0) / 1e6)
                source = o.source.name; size = o.file.length()
                o.store.close()
                val t1 = System.nanoTime()
                PackStores.open(d, bytes, null, pre, opener).store.close()
                again.put((System.nanoTime() - t1) / 1e6)
            }
            runs.put(name, JSONObject().put("source", source).put("open_ms", times).put("reopen_ms", again).put("store_bytes", size))
        }
        out.put("open", runs)
        // the two stores give the same keyword search
        val a = PackStores.open(File(ctx.cacheDir, "sb_a").apply { deleteRecursively() }, bytes, null, true, opener)
        val b = PackStores.open(File(ctx.cacheDir, "sb_b").apply { deleteRecursively() }, bytes, null, false, opener)
        val qs = listOf("गोले का आयतन", "AP ka 10th term kaise nikale", "स्पर्श रेखा की लंबाई", "प्रायिकता पासा")
        out.put("same_keyword_top3", qs.count { q ->
            a.store.search(q, SearchMode.KEYWORD).hits.map { it.id } == b.store.search(q, SearchMode.KEYWORD).hits.map { it.id } })
        out.put("meta_same", PackStore.readMeta(a.store.db) - "built_by" == PackStore.readMeta(b.store.db) - "built_by")
        b.store.close()
        // drift check: EmbeddingGemma on the phone vs the pack's PC-made vectors
        val tl = System.nanoTime()
        val emb = GemmaQueryEmbedder.open(ctx)
        out.put("embedder_load_ms", (System.nanoTime() - tl) / 1e6)
        if (emb != null) {
            val t = System.nanoTime()
            val d = EmbedDrift.check(a.store, emb, samples = 5)
            out.put("drift", JSONObject().put("ok", d.ok).put("min_cosine", d.minCosine).put("summary", d.summary)
                .put("ms", (System.nanoTime() - t) / 1e6)
                .put("samples", JSONArray(d.samples.map { JSONObject().put("id", it.id).put("cosine", it.cosine).put("ms", it.ms) })))
            emb.close()
        } else out.put("drift", "no embedder on the phone")
        a.store.close()
        listOf("storebench", "sb_a", "sb_b").forEach { File(ctx.cacheDir, it).deleteRecursively() }
    }

    // ---------------------------------------------------------------- tool calls: token grammar vs byte grammar vs free

    /**
     * [file]: one command per line ({"q"}). Each goes through the model's tool-call prompt (ToolCall.prompt) with
     * the adapter on, four ways: `free` (plain greedy, no grammar, then parsed), `byte` (the app's byte grammar
     * over the top 256 tokens, today's path), `token` (the SDK's token grammar over the whole vocabulary), and
     * `token_off` (token grammar with call / send_sms / send_email turned off). Valid = a complete call by the app's
     * grammar (ToolCall.state "done": a known tool, its own keys, values copied from the message).
     */
    private fun toolBench(ctx: Context, dir: File, file: String, out: JSONObject) {
        val rows = File(dir, file).readLines().filter { it.isNotBlank() }.map { JSONObject(it).getString("q") }
        out.put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}, Android ${android.os.Build.VERSION.RELEASE}")
        val f = ModelStore.find(ctx) ?: error("no model on the phone")
        val meta = File(f.parentFile, "anulm.json").takeIf { it.exists() }?.let { JSONObject(it.readText()) }
        out.put("model", JSONObject().put("file", f.name).put("toolcall", meta?.optBoolean("toolcall")).put("adapter", meta?.optBoolean("adapter"))
            .put("adapter_source", meta?.optJSONObject("adapter_info")?.optString("source")))
        val tok = ai.anulm.sdk.BpeTokenizer(ctx.assets.open("tokenizer.json").bufferedReader().readText())
        val tl = System.nanoTime()
        val engine = ai.anulm.sdk.AnuLMEngine(f.absolutePath, tok, adapter = meta?.optBoolean("adapter") == true)
        out.put("engine_load_ms", (System.nanoTime() - tl) / 1e6)
        val tv = System.nanoTime()
        engine.vocab
        out.put("vocab_build_ms", (System.nanoTime() - tv) / 1e6)
        val off = setOf("call", "send_sms", "send_email")
        fun valid(text: String, q: String) = ToolCall.state((" " + text.trim()).toByteArray(), q.trim().toByteArray()) == "done"
        fun free(q: String): String {
            val (ids, _) = engine.generate(tok.encode(ToolCall.prompt(q)), maxNew = 48, temperature = 0f, repPenalty = 1f) { gen ->
                String(tok.bytes(gen), Charsets.UTF_8).contains('\n') }
            return String(tok.bytes(ids), Charsets.UTF_8).substringBefore('\n').trim()
        }
        fun byte(q: String): String {
            val m = q.trim().toByteArray()
            return engine.constrainedGreedy(tok.encode(ToolCall.prompt(q)), 48) { ToolCall.state(it, m) }
        }
        fun token(q: String, offTools: Set<String>): ai.anulm.sdk.decode.ConstrainedDecoding.Result =
            engine.generateConstrained(tok.encode(ToolCall.prompt(q)), 48,
                ToolCall.grammar(false, offTools).constraint(engine.vocab, ai.anulm.sdk.decode.ToolCallGrammar.Context(q.trim())))
        // warm up each path once
        engine.withAdapter(true) { free("torch on karo"); byte("torch on karo"); token("torch on karo", emptySet()) }
        val modes = listOf("free", "byte", "token", "token_off")
        val per = JSONArray()
        val ms = modes.associateWith { ArrayList<Double>() }
        val ok = modes.associateWith { 0 }.toMutableMap()
        val tools = modes.associateWith { 0 }.toMutableMap()
        var offNamed = 0; var agree = 0; var incomplete = 0
        val steps = ArrayList<Int>(); val forced = ArrayList<Int>(); val maskMs = ArrayList<Double>()
        for (q in rows) {
            val o = JSONObject().put("q", q)
            engine.withAdapter(true) {
                for (mode in modes) {
                    val t0 = System.nanoTime()
                    var res: ai.anulm.sdk.decode.ConstrainedDecoding.Result? = null
                    val text = when (mode) {
                        "free" -> free(q)
                        "byte" -> byte(q)
                        else -> token(q, if (mode == "token_off") off else emptySet()).also { res = it }.text.trim()
                    }
                    ms.getValue(mode) += (System.nanoTime() - t0) / 1e6
                    val v = valid(text, q)
                    if (v) ok[mode] = ok.getValue(mode) + 1
                    val name = text.substringBefore(' ')
                    if (v && name !in setOf("answer", "unsupported")) tools[mode] = tools.getValue(mode) + 1
                    if (mode == "token_off" && name in off) offNamed++
                    o.put(mode, text)
                    res?.let { r ->
                        if (mode == "token") {
                            if (!r.complete) incomplete++
                            steps += r.modelSteps; forced += r.forced; maskMs += r.maskMs
                            o.put("token_stop", r.stoppedBy).put("token_steps", r.modelSteps).put("token_forced", r.forced)
                                .put("token_tokens", r.ids.size).put("mask_ms", r.maskMs)
                        }
                    }
                }
            }
            if (o.getString("token") == o.getString("byte")) agree++
            per.put(o)
        }
        engine.close()
        val n = rows.size
        out.put("n", n)
        out.put("valid", JSONObject(modes.associateWith { 100.0 * ok.getValue(it) / n }))
        out.put("tool_calls", JSONObject(modes.associateWith { tools.getValue(it) }))
        out.put("ms_per_call", JSONObject(modes.associateWith { stats(ms.getValue(it)) }))
        out.put("token_vs_byte_same_text", agree)
        out.put("token_incomplete", incomplete)
        out.put("token_off_named_off_tool", offNamed)
        out.put("token_model_steps", stats(steps.map { it.toDouble() }))
        out.put("token_forced", stats(forced.map { it.toDouble() }))
        out.put("token_mask_ms_per_call", stats(maskMs))
        out.put("rows", per)
    }

    private fun report(ctx: Context, dir: File, file: String, out: JSONObject) {
        val rows = File(dir, file).readLines().filter { it.isNotBlank() }.map { JSONObject(it) }
        val bytes = ctx.assets.open(PACK).use { it.readBytes() }
        out.put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}, Android ${android.os.Build.VERSION.RELEASE}")
        out.put("native_loaded", NativeSqlite.available())

        // Cold build, timed, in a scratch folder (the app's own store is left as it is) ...
        val scratch = File(ctx.cacheDir, "ragbench_store").apply { deleteRecursively() }
        val builds = JSONArray()
        repeat(3) {
            scratch.deleteRecursively()
            PackStores.open(scratch, bytes).let { o -> builds.put(o.buildMs); o.store.close() }
        }
        out.put("build_ms_runs", builds)
        // ... then the standard store (noBackupFilesDir/anulm_rag/<sha>.sqlite): built now or reused.
        val t0 = System.nanoTime()
        val opened = PackStores.open(ctx, bytes)
        out.put("open_standard", JSONObject().put("built", opened.built).put("ms", (System.nanoTime() - t0) / 1e6)
            .put("file", opened.file.path).put("bytes", opened.file.length()))
        opened.file.copyTo(File(dir, "ragbench_store.sqlite"), overwrite = true)
        val store = opened.store
        val sv = store.db.query("SELECT sqlite_version(), vec_version()") { it.string(0) + " / " + it.string(1) }.single()
        out.put("sqlite_vec", sv)
        val info = store.info
        out.put("store", JSONObject().put("pack_id", info.packId).put("pack_sha256", info.packSha256).put("chunks", info.chunks)
            .put("dims", info.dims).put("min_cosine", info.minCosine).put("rrf_k", info.rrfK).put("depth", info.depth))

        // EmbeddingGemma through the app's Embedder, as the SDK's QueryEmbedder.
        val tl = System.nanoTime()
        val emb = GemmaQueryEmbedder.open(ctx)
        out.put("embedder_load_ms", (System.nanoTime() - tl) / 1e6)
        out.put("embedder", if (emb != null) "EmbeddingGemma q4 (ONNX Runtime)" else "missing: vector modes fall back to words")
        val filter = Filter(classNo = 10, subject = "maths")

        // One vector per question (timed), reused by the vector and hybrid modes.
        val vecs = ArrayList<FloatArray?>()
        val embedMs = ArrayList<Double>()
        if (emb != null) emb.embed(info.promptQuery.replace("{query}", "warm up"))
        for (r in rows) {
            val t = System.nanoTime()
            vecs += emb?.let { runCatching { it.embed(info.promptQuery.replace("{query}", r.getString("q"))) }.getOrNull() }
            embedMs += (System.nanoTime() - t) / 1e6
        }
        out.put("embed_ms", stats(embedMs))

        val results = LinkedHashMap<String, List<SearchResult>>()
        val scores = JSONObject()
        val top3 = JSONObject()
        for ((name, mode, minShared) in MODES) {
            val res = ArrayList<SearchResult>(); val ms = ArrayList<Double>()
            rows.forEachIndexed { i, r ->
                val t = System.nanoTime()
                res += store.search(r.getString("q"), mode, filter, queryVector = if (mode == SearchMode.KEYWORD) null else vecs[i],
                    options = SearchOptions(k = 3, minShared = minShared))
                ms += (System.nanoTime() - t) / 1e6
            }
            results[name] = res
            val s = score(rows, res)
            s.put("search_ms", stats(ms))
            // per query as the app would spend it: the question's embedding plus the search
            s.put("query_ms", stats(if (mode == SearchMode.KEYWORD) ms else ms.indices.map { ms[it] + embedMs[it] }))
            s.put("used", JSONArray(res.map { it.used.name }.distinct()))
            scores.put(name, s)
            top3.put(name, JSONArray(res.map { x -> JSONArray(x.hits.map { it.id }) }))
        }
        out.put("scores", scores)
        out.put("top3", top3)

        // Fallbacks: no embedder, and one that throws.
        val noEmb = store.search("गोले का आयतन", SearchMode.HYBRID, filter)
        val broken = object : QueryEmbedder {
            override val modelSha256 = info.modelSha256
            override fun embed(text: String): FloatArray = throw IllegalStateException("test failure")
        }
        val thrown = store.search("गोले का आयतन", SearchMode.HYBRID, filter, broken)
        out.put("fallback", JSONArray(listOf(noEmb, thrown).map { x ->
            JSONObject().put("used", x.used.name).put("note", x.note).put("top", x.hits.firstOrNull()?.chapterNo) }))

        // The RAG graph on two questions, with a stand-in answerer (the first accepted hit's first sentence).
        val graph = RagGraph.build(RagGraph.storeRetriever(store, emb), { _, hits: List<Hit> ->
            hits.firstOrNull()?.text?.substringBefore("।")?.take(160) ?: "मुझे नहीं पता" })
        val rag = JSONArray()
        for (q in listOf("गोले का आयतन कैसे निकालें", "what is the capital of India")) runBlocking {
            val r = graph.run(RagState(q, filter))
            rag.put(JSONObject().put("q", q).put("result", r.javaClass.simpleName).put("final", r.state.final)
                .put("supported", r.state.supported).put("used", r.state.search?.used?.name)
                .put("trace", JSONArray(r.trace.map { "${it.node} %.1fms".format(it.ms) })))
        }
        out.put("rag_graph", rag)
        emb?.close()
        store.close()

        // The query vectors (768 float32 LE per question, input order), to compare with the PC's EmbeddingGemma.
        java.io.DataOutputStream(File(dir, "ragbench_qvecs.f32").outputStream().buffered()).use { o ->
            for (v in vecs) for (x in (v ?: FloatArray(768))) o.writeInt(Integer.reverseBytes(java.lang.Float.floatToRawIntBits(x)))
        }

        // Build again once the app has settled, by phase: read and check the pack, then write the store.
        val phases = JSONArray()
        repeat(3) {
            val d = File(ctx.cacheDir, "ragbench_store2").apply { deleteRecursively(); mkdirs() }
            val t0 = System.nanoTime()
            val pack = ai.anulm.sdk.rag.Pack.read(bytes)
            val t1 = System.nanoTime()
            NativeSqlite.open(File(d, "s.sqlite")).use { db ->
                db.exec("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF")
                ai.anulm.sdk.rag.PackStore.build(db, pack)
            }
            val t2 = System.nanoTime()
            phases.put(JSONObject().put("read_pack_ms", (t1 - t0) / 1e6).put("write_store_ms", (t2 - t1) / 1e6))
            d.deleteRecursively()
        }
        out.put("build_phases_settled", phases)
    }

    /** The same numbers as score_store.py: chapter / chunk top-1 and top-3, answered and right (first accepted hit
     *  of the top 3), off-topic answered. */
    private fun score(rows: List<JSONObject>, res: List<SearchResult>): JSONObject {
        var t1 = 0; var t3 = 0; var k1 = 0; var k3 = 0; var ans = 0; var right = 0; var n = 0; var off = 0; var offAns = 0
        rows.forEachIndexed { i, r ->
            val hits = res[i].hits.take(3)
            if (r.isNull("chapter_no")) {
                off++; if (hits.any { it.accepted }) offAns++
                return@forEachIndexed
            }
            n++
            val ch = r.getInt("chapter_no"); val chunk = r.optString("chunk")
            if (hits.firstOrNull()?.chapterNo == ch) t1++
            if (hits.any { it.chapterNo == ch }) t3++
            if (hits.firstOrNull()?.id == chunk) k1++
            if (hits.any { it.id == chunk }) k3++
            val first = hits.firstOrNull { it.accepted }
            if (first != null) { ans++; if (first.chapterNo == ch) right++ }
        }
        fun pct(x: Int) = 100.0 * x / n
        return JSONObject().put("n", n).put("chapter_top1", pct(t1)).put("chapter_top3", pct(t3)).put("chunk_top1", pct(k1))
            .put("chunk_top3", pct(k3)).put("answered", pct(ans)).put("right", pct(right))
            .put("offtopic_answered", offAns).put("offtopic_n", off)
    }

    private fun stats(xs: List<Double>): JSONObject {
        if (xs.isEmpty()) return JSONObject()
        val s = xs.sorted()
        return JSONObject().put("median", s[s.size / 2]).put("p95", s[((s.size - 1) * 0.95).toInt()])
            .put("mean", s.average()).put("max", s.last())
    }
}
