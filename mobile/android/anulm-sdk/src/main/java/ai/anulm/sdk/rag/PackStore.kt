package ai.anulm.sdk.rag

/**
 * One SQLite store per study pack: the chunks, an FTS5 word index and a sqlite-vec vector table, joined by the
 * chunk id (and by rowid = the chunk's place in the pack, from 1). Built once from the pack ([build]); the PC
 * builder edtech/packs/sqlite/pack_store.py writes the same schema ([SCHEMA_VERSION], [ddl]).
 *
 * Search ([search]): the [Filter] first, then FTS5 (BM25) and the vector KNN, fused by reciprocal rank fusion;
 * or one of them alone. Without a usable query vector it falls back to FTS5 and says so in the result.
 */
class PackStore(val db: SqlDb) : AutoCloseable {
    /** What the store holds, from its meta table. */
    class Info(val schema: Int, val packId: String, val packVersion: String, val packSha256: String, val chunks: Int,
               val classNo: Int?, val subject: String?, val language: String?,
               val dims: Int, val modelSha256: String, val promptQuery: String, val minCosine: Double,
               val rrfK: Int, val depth: Int, val textNorm: String, val builtBy: String,
               /** The chunks' document prompt, the model's name, the prompt version (schema 2; "" when unknown). */
               val promptDoc: String = "", val embedModel: String = "", val promptVersion: String = "",
               /** The files the rows were made from: "chunks.jsonl:<sha256>[ vectors.f16:<sha256>]". */
               val sources: String = "") {
        val hasVectors: Boolean get() = dims > 0
    }

    val info: Info = readInfo(db)

    override fun close() = db.close()

    /**
     * Searches the pack. [queryVector] (the embedder's full vector for this question) is used when given; else
     * [embedder] makes one from the pack's query prompt. KEYWORD needs neither. Never throws for a missing or
     * failing embedder: the result's [SearchResult.used] is then KEYWORD and [SearchResult.note] says why.
     */
    fun search(query: String, mode: SearchMode = SearchMode.HYBRID, filter: Filter = Filter.NONE,
               embedder: QueryEmbedder? = null, queryVector: FloatArray? = null,
               options: SearchOptions = SearchOptions()): SearchResult {
        val qw = TextNorm.queryWords(query)
        var note: String? = null
        var embedMs = 0.0
        var qv: FloatArray? = null
        if (mode != SearchMode.KEYWORD) {
            val t0 = System.nanoTime()
            val full: FloatArray? = when {
                !info.hasVectors -> { note = "the pack has no vectors"; null }
                queryVector != null -> queryVector
                embedder == null -> { note = "no embedder (meaning-search model not on the phone)"; null }
                !embedder.modelSha256.equals(info.modelSha256, ignoreCase = true) -> { note = "the embedder is another model than the pack's vectors"; null }
                else -> try { embedder.embed(info.promptQuery.replace("{query}", query)) }
                        catch (e: Exception) { note = "embedder failed: ${e.message ?: e.javaClass.simpleName}"; null }
            }
            embedMs = (System.nanoTime() - t0) / 1e6
            if (full != null) {
                if (full.size < info.dims || full.any { it.isNaN() }) note = "query vector has ${full.size} numbers, the pack needs ${info.dims}"
                else qv = Rules.truncate(full, info.dims)
            }
            if (qv != null) note = null else if (note != null) note = "word search only: $note"
        }
        val used = if (mode != SearchMode.KEYWORD && qv == null) SearchMode.KEYWORD else mode
        val t1 = System.nanoTime()
        val depth = options.depth ?: info.depth.takeIf { it > 0 } ?: 20
        val rrfK = options.rrfK ?: info.rrfK.takeIf { it > 0 } ?: 60
        val minCos = options.minCosine ?: info.minCosine

        // word list: rowid -> (rank, -bm25, shared)
        val kw = if (used == SearchMode.VECTOR) emptyList() else
            keywordList(qw, filter, options.minShared, if (used == SearchMode.KEYWORD) options.k else depth, options.keyWeight)
        val vec = if (qv == null) emptyList() else vectorList(qv, filter, if (used == SearchMode.VECTOR) options.k else depth)

        val chosen: List<Pair<Long, Double>> = when (used) {
            SearchMode.KEYWORD -> kw.map { it.rowid to it.score }
            SearchMode.VECTOR -> vec.map { it.first to it.second }
            SearchMode.HYBRID -> Rules.rrf(listOf(kw.map { it.rowid }, vec.map { it.first }), rrfK).take(options.k)
        }
        val kwBy = kw.withIndex().associate { (i, r) -> r.rowid to (i + 1 to r) }
        val vecBy = vec.withIndex().associate { (i, r) -> r.first to (i + 1 to r.second) }
        val rows = chunkRows(chosen.map { it.first })
        val hits = chosen.mapNotNull { (rowid, score) ->
            val c = rows[rowid] ?: return@mapNotNull null
            val shared = kwBy[rowid]?.second?.shared ?: sharedOf(rowid, qw)
            val cos = vecBy[rowid]?.second ?: qv?.let { cosineOf(c.id, it) } ?: Double.NaN
            Hit(c.id, c.text, c.chapterNo, c.chapter, c.topic, c.language, c.source, c.page, score,
                kwBy[rowid]?.first, vecBy[rowid]?.first, cos, shared, Rules.accept(shared, qw.size, cos, minCos))
        }
        return SearchResult(query, mode, used, hits, qw.size, note, embedMs, (System.nanoTime() - t1) / 1e6)
    }

    private class KwRow(val rowid: Long, val score: Double, val shared: Int)

    private fun keywordList(qw: List<String>, filter: Filter, minShared: Int, limit: Int, keyWeight: Double): List<KwRow> {
        val match = TextNorm.ftsQuery(qw) ?: return emptyList()
        val (cond, args) = filter.sql("c.")
        val w = "%.4f".format(java.util.Locale.ROOT, keyWeight)
        // Every matching row is read when more than one shared word is needed, so the limit applies after that rule.
        val lim = if (minShared <= 1) " LIMIT $limit" else ""
        val sql = "SELECT c.rowid, bm25(chunks_fts, 0.0, 1.0, $w) AS s, chunks_fts.words, chunks_fts.keys " +
            "FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ?$cond ORDER BY s, c.rowid$lim"
        val qs = qw.toSet()
        return db.query(sql, listOf<Any?>(match) + args) { r ->
            KwRow(r.long(0), -r.double(1), shared(qs, r.string(2), r.string(3)))
        }.filter { it.shared >= minShared }.take(limit)
    }

    private fun vectorList(qv: FloatArray, filter: Filter, limit: Int): List<Pair<Long, Double>> {
        val (cond, args) = filter.sql("")
        val sql = "WITH knn AS (SELECT id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?$cond) " +
            "SELECT c.rowid, knn.distance FROM knn JOIN chunks c ON c.id = knn.id ORDER BY knn.distance, c.rowid"
        return db.query(sql, listOf<Any?>(Rules.f32Blob(qv), limit) + args) { r -> r.long(0) to (1.0 - r.double(1)) }
    }

    private class Row(val id: String, val text: String, val chapterNo: Int?, val chapter: String, val topic: String,
                      val language: String, val source: String, val page: String?)

    private fun chunkRows(rowids: List<Long>): Map<Long, Row> {
        if (rowids.isEmpty()) return emptyMap()
        val sql = "SELECT rowid, id, text, chapter_no, chapter, topic, language, source, page FROM chunks WHERE rowid IN (" +
            rowids.joinToString(",") { "?" } + ")"
        return db.query(sql, rowids) { r ->
            r.long(0) to Row(r.string(1)!!, r.string(2)!!, if (r.isNull(3)) null else r.int(3), r.string(4).orEmpty(),
                r.string(5).orEmpty(), r.string(6).orEmpty(), r.string(7).orEmpty(), r.string(8))
        }.toMap()
    }

    private fun sharedOf(rowid: Long, qw: List<String>): Int =
        db.query("SELECT words, keys FROM chunks_fts WHERE rowid = ?", listOf(rowid)) { r -> shared(qw.toSet(), r.string(0), r.string(1)) }
            .firstOrNull() ?: 0

    private fun cosineOf(id: String, qv: FloatArray): Double =
        db.query("SELECT vec_distance_cosine(embedding, ?) FROM chunks_vec WHERE id = ?", listOf(Rules.f32Blob(qv), id)) { r -> 1.0 - r.double(0) }
            .firstOrNull() ?: Double.NaN

    companion object {
        /** 2: Hindi-safe words (TextNorm pagetext-v2: NFC, no ZWJ/ZWNJ), remove_diacritics 2, more meta keys. */
        const val SCHEMA_VERSION = 2

        /**
         * The FTS5 tokenizer: unicode61 with the mark categories (Mn, Mc) kept inside a word, so a vowel sign or
         * a virama never splits a Hindi word (the default unicode61 would treat them as separators);
         * remove_diacritics 2 folds Latin accents ("café" = "cafe") and leaves Devanagari alone.
         */
        const val TOKENIZE = "unicode61 remove_diacritics 2 categories 'L* N* Co M*'"

        /** The store's tables. [dims] 0: no vector table (a keyword-only pack). Same text as pack_store.py. */
        fun ddl(dims: Int): List<String> = listOfNotNull(
            "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)",
            "CREATE TABLE chunks(id TEXT PRIMARY KEY, text TEXT NOT NULL, class INTEGER NOT NULL, subject TEXT NOT NULL, " +
                "chapter TEXT NOT NULL, page TEXT, language TEXT NOT NULL, source TEXT NOT NULL, chapter_no INTEGER, " +
                "topic TEXT NOT NULL, keys TEXT NOT NULL)",
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(id UNINDEXED, words, keys, " +
                "tokenize = \"$TOKENIZE\")",
            if (dims > 0) "CREATE VIRTUAL TABLE chunks_vec USING vec0(id TEXT PRIMARY KEY, embedding float[$dims] distance_metric=cosine, " +
                "class INTEGER, subject TEXT, language TEXT, chapter TEXT)" else null,
        )

        /**
         * Writes [pack] into the empty database [db] in one transaction. Unknown class is 0 and unknown text ''
         * (sqlite-vec metadata columns take no NULL). [builtBy] goes in meta ("anulm-sdk", "pc").
         */
        fun build(db: SqlDb, pack: Pack, builtBy: String = "anulm-sdk") {
            val e = pack.embedding?.takeIf { pack.vectors != null }
            val dims = e?.dims ?: 0
            db.transaction {
                for (s in ddl(dims)) db.exec(s)
                val cls = pack.classNo ?: 0
                val subj = pack.subject.orEmpty()
                db.executeMany("INSERT INTO chunks(rowid, id, text, class, subject, chapter, page, language, source, chapter_no, topic, keys) " +
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    pack.chunks.asSequence().mapIndexed { i, c ->
                        listOf(i + 1L, c.id, c.text, cls, subj, c.chapter, c.page, c.language, c.source, c.chapterNo, c.topic, c.keys)
                    })
                db.executeMany("INSERT INTO chunks_fts(rowid, id, words, keys) VALUES (?,?,?,?)",
                    pack.chunks.asSequence().mapIndexed { i, c ->
                        listOf(i + 1L, c.id, TextNorm.words(c.text).joinToString(" "),
                            TextNorm.words(c.keys + " " + c.topic + " " + c.chapter).joinToString(" "))
                    })
                if (e != null) {
                    val v = pack.vectors!!
                    db.executeMany("INSERT INTO chunks_vec(id, embedding, class, subject, language, chapter) VALUES (?,?,?,?,?,?)",
                        pack.chunks.asSequence().mapIndexed { i, c ->
                            listOf(c.id, Rules.f32Blob(v.copyOfRange(i * dims, (i + 1) * dims)), cls, subj, c.language, c.chapter)
                        })
                }
                val meta = meta(pack, builtBy)
                db.executeMany("INSERT INTO meta(key, value) VALUES (?,?)", meta.entries.asSequence().map { listOf(it.key, it.value) })
            }
        }

        /**
         * The meta rows a store of [pack] has (pack_store.py writes the same). A store built elsewhere (the PC's,
         * shipped in the pack) is used only when its rows equal these, apart from pack_sha256 and built_by.
         */
        fun meta(pack: Pack, builtBy: String): LinkedHashMap<String, String> {
            val e = pack.embedding?.takeIf { pack.vectors != null }
            return linkedMapOf(
                "schema" to SCHEMA_VERSION.toString(), "pack_id" to pack.id, "pack_version" to pack.version,
                "pack_sha256" to pack.sha256, "chunks" to pack.chunks.size.toString(),
                "class" to (pack.classNo?.toString() ?: ""), "subject" to pack.subject.orEmpty(), "language" to pack.language.orEmpty(),
                "dims" to (e?.dims ?: 0).toString(), "model_sha256" to (e?.modelSha256 ?: ""),
                "prompt_query" to (e?.promptQuery ?: ""), "min_cosine" to (e?.minCosine ?: 0.40).toString(),
                "rrf_k" to (e?.rrfK ?: 60).toString(), "depth" to (e?.depth ?: 20).toString(),
                "text_norm" to TextNorm.VERSION, "built_by" to builtBy,
                "prompt_doc" to (e?.promptDoc ?: ""), "embed_model" to (e?.model ?: ""), "prompt_version" to (e?.promptVersion ?: ""),
                "sources" to pack.sources, "tokenize" to TOKENIZE)
        }

        fun readMeta(db: SqlDb): Map<String, String> = db.query("SELECT key, value FROM meta") { r -> r.string(0)!! to r.string(1)!! }.toMap()

        fun readInfo(db: SqlDb): Info {
            val m = readMeta(db)
            fun s(k: String) = m[k] ?: error("store meta has no $k")
            return Info(s("schema").toInt(), s("pack_id"), s("pack_version"), s("pack_sha256"), s("chunks").toInt(),
                s("class").toIntOrNull(), s("subject").ifEmpty { null }, s("language").ifEmpty { null },
                s("dims").toInt(), s("model_sha256"), s("prompt_query"), s("min_cosine").toDouble(),
                s("rrf_k").toInt(), s("depth").toInt(), s("text_norm"), s("built_by"),
                m["prompt_doc"].orEmpty(), m["embed_model"].orEmpty(), m["prompt_version"].orEmpty(), m["sources"].orEmpty())
        }

        private fun shared(qs: Set<String>, words: String?, keys: String?): Int {
            if (qs.isEmpty()) return 0
            val have = HashSet<String>()
            words?.split(' ')?.let { have += it }
            keys?.split(' ')?.let { have += it }
            return qs.count { it in have }
        }
    }
}
