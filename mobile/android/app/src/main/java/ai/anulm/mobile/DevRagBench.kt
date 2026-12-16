package ai.anulm.mobile

import ai.anulm.sdk.graph.RagGraph
import ai.anulm.sdk.graph.RagState
import ai.anulm.sdk.rag.Filter
import ai.anulm.sdk.rag.Hit
import ai.anulm.sdk.rag.NativeSqlite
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

    fun run(ctx: Context, file: String) {
        val dir = ctx.getExternalFilesDir(null)!!
        val out = JSONObject()
        try {
            report(ctx, dir, file, out)
        } catch (e: Throwable) {
            Log.e(TAG, "failed", e)
            out.put("error", e.toString())
        }
        File(dir, "ragbench_out.json").writeText(out.toString(1))
        Log.i(TAG, "DONE")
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
