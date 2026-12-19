package ai.anulm.sdk.rag

/**
 * Start-up drift check: are the phone's embedder and the pack's PC-made vectors still the same model and
 * maths? Embeds a few chunk texts on the phone, exactly as embed.py did on the PC (the pack's document prompt,
 * "title: {chapter}: {topic} | text: {text}", cut to the pack's dims and normalised) and compares with the
 * stored vectors. Below [minCosine] (0.98) the query vectors would not match the chunk vectors well: the app
 * should log it, and may search by words only. This is the only place the phone embeds chunk text, a handful of
 * them, once; search never does.
 *
 *     val d = EmbedDrift.check(store, embedder)            // after the embedder has loaded, off the main thread
 *     if (!d.ok) AnuLog.w(AnuLog.RAG, d.summary)
 */
object EmbedDrift {
    const val MIN_COSINE = 0.98

    class Sample(val id: String, val cosine: Double, val ms: Double)

    class Report(val samples: List<Sample>, val minCosine: Double, val threshold: Double, val note: String?) {
        /** True when every sample is at least [threshold] (and the check could run). */
        val ok: Boolean get() = note == null && samples.isNotEmpty() && minCosine >= threshold
        val summary: String get() = note ?: ("embedder drift check: min cosine %.4f over %d chunks (%s)".format(
            java.util.Locale.ROOT, minCosine, samples.size, if (ok) "ok" else "below $threshold: check the embedder and the pack"))
    }

    /** The document text embed.py embedded for a chunk ([prompt] from the store meta `prompt_doc`). */
    fun docText(prompt: String, chapter: String, topic: String, text: String): String {
        // embed.py doc_text: title = f"{chapter}: {topic}".strip(": ") or "none"
        val title = "$chapter: $topic".trim(':', ' ').ifEmpty { "none" }
        return prompt.replace("{chapter}: {topic}", title).replace("{title}", title).replace("{text}", text)
    }

    /** Checks [samples] chunks spread evenly over the store (first, last and between). Never throws. */
    fun check(store: PackStore, embedder: QueryEmbedder, samples: Int = 5, minCosine: Double = MIN_COSINE): Report {
        val info = store.info
        fun fail(why: String) = Report(emptyList(), Double.NaN, minCosine, "embedder drift check not run: $why")
        if (!info.hasVectors) return fail("the pack has no vectors")
        if (info.promptDoc.isEmpty()) return fail("the store does not say how chunks were embedded (prompt_doc)")
        if (!embedder.modelSha256.equals(info.modelSha256, ignoreCase = true)) return fail("the embedder is another model than the pack's vectors")
        val n = info.chunks
        val m = minOf(samples, n)
        val picks = if (m <= 1) listOf(1L) else (0 until m).map { 1L + it.toLong() * (n - 1) / (m - 1) }.distinct()
        val out = ArrayList<Sample>()
        for (rowid in picks) {
            val row = store.db.query("SELECT c.id, c.chapter, c.topic, c.text, v.embedding FROM chunks c JOIN chunks_vec v ON v.id = c.id WHERE c.rowid = ?",
                listOf(rowid)) { r -> listOf(r.string(0)!!, r.string(1).orEmpty(), r.string(2).orEmpty(), r.string(3)!!) to r.blob(4)!! }
                .singleOrNull() ?: continue
            val (c, blob) = row
            val t0 = System.nanoTime()
            val full = try { embedder.embed(docText(info.promptDoc, c[1], c[2], c[3])) } catch (e: Exception) {
                return Report(out, Double.NaN, minCosine, "embedder drift check failed: ${e.message ?: e.javaClass.simpleName}")
            }
            val ms = (System.nanoTime() - t0) / 1e6
            if (full.size < info.dims) return fail("the embedder gives ${full.size} numbers, the pack has ${info.dims}")
            val a = Rules.truncate(full, info.dims)
            val b = Rules.fromF32Blob(blob)
            var dot = 0.0; var nb = 0.0
            for (i in a.indices) { dot += a[i].toDouble() * b[i]; nb += b[i].toDouble() * b[i] }
            out += Sample(c[0], dot / kotlin.math.sqrt(nb).coerceAtLeast(1e-12), ms)
        }
        if (out.isEmpty()) return fail("no chunk vectors found")
        return Report(out, out.minOf { it.cosine }, minCosine, null)
    }
}
