package ai.anulm.sdk.rag

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/** Which chunks may be found at all; applied before ranking, in both the word and the vector search. */
data class Filter(
    val classNo: Int? = null,
    val subject: String? = null,
    val language: String? = null,
    /** The chapter's name as in the pack (chunks.chapter). */
    val chapter: String? = null,
) {
    /** "AND ..." conditions on [prefix] columns and their arguments, in a fixed order (class, subject, language, chapter). */
    fun sql(prefix: String): Pair<String, List<Any?>> {
        val conds = ArrayList<String>(); val args = ArrayList<Any?>()
        classNo?.let { conds += "${prefix}class = ?"; args += it }
        subject?.let { conds += "${prefix}subject = ?"; args += it }
        language?.let { conds += "${prefix}language = ?"; args += it }
        chapter?.let { conds += "${prefix}chapter = ?"; args += it }
        return conds.joinToString("") { " AND $it" } to args
    }

    companion object { val NONE = Filter() }
}

enum class SearchMode { KEYWORD, VECTOR, HYBRID }

/**
 * Search settings. Defaults are today's app settings (edtech/packs/REVIEW_vector_search.md): fusion k 60, depth
 * 20 from each list, a word-search hit needs one shared word, a vector-only hit is accepted from cosine 0.40.
 * Null means "the pack's own value" (manifest embedding.fusion / min_cosine).
 */
data class SearchOptions(
    val k: Int = 3,
    val depth: Int? = null,
    val rrfK: Int? = null,
    val minShared: Int = 1,
    val minCosine: Double? = null,
    /** FTS5 column weights for (words, keys): keys count double, as in the app's BM25. */
    val keyWeight: Double = 2.0,
)

/** One found chunk. [score] is the fused score (hybrid), -bm25 (keyword) or the cosine (vector). */
data class Hit(
    val id: String,
    val text: String,
    val chapterNo: Int?,
    val chapter: String,
    val topic: String,
    val language: String,
    val source: String,
    val page: String?,
    val score: Double,
    /** Rank (from 1) in the word list and in the vector list; null when not in that list. */
    val keywordRank: Int?,
    val vectorRank: Int?,
    /** Cosine with the query vector; NaN without one. */
    val cosine: Double,
    /** How many of the question's search words the chunk has (text, keys, topic, chapter). */
    val shared: Int,
    /** It answers the question by [Rules.accept]. */
    val accepted: Boolean,
)

/**
 * What a search found. [used] is the mode that ran: KEYWORD when VECTOR or HYBRID was asked for but there was
 * no usable query vector ([note] says why: no embedder, it threw, the pack has no vectors, another model).
 */
data class SearchResult(
    val query: String,
    val asked: SearchMode,
    val used: SearchMode,
    val hits: List<Hit>,
    val queryWords: Int,
    val note: String? = null,
    val embedMs: Double = 0.0,
    val searchMs: Double = 0.0,
) {
    val fellBack: Boolean get() = used != asked
    /** The accepted hits, best first. */
    val accepted: List<Hit> get() = hits.filter { it.accepted }
}

/** The pure parts of search: fusion, the accept rule, query vectors. */
object Rules {
    /** Reciprocal rank fusion: sum of 1 / (k + rank) over the lists (rank from 1); best first, ties by key. */
    fun rrf(rankings: List<List<Long>>, k: Int = 60): List<Pair<Long, Double>> {
        val s = HashMap<Long, Double>()
        for (r in rankings) r.forEachIndexed { i, id -> s[id] = (s[id] ?: 0.0) + 1.0 / (k + i + 1) }
        return s.entries.sortedWith(compareByDescending<Map.Entry<Long, Double>> { it.value }.thenBy { it.key }).map { it.key to it.value }
    }

    /**
     * A hit answers the question when it has at least two of the question's [queryWords] words and at least
     * half of them (the app's keyword rule), or when its cosine is at least [minCosine] (a meaning match).
     */
    fun accept(shared: Int, queryWords: Int, cosine: Double, minCosine: Double): Boolean =
        (shared >= 2 && shared * 2 >= queryWords) || (!cosine.isNaN() && cosine >= minCosine)

    /** The first [dims] numbers of [v], L2-normalised (Matryoshka cut of EmbeddingGemma's 768). */
    fun truncate(v: FloatArray, dims: Int): FloatArray {
        val d = minOf(dims, v.size)
        var s = 0.0
        for (i in 0 until d) s += v[i].toDouble() * v[i]
        val n = sqrt(s).coerceAtLeast(1e-12).toFloat()
        return FloatArray(d) { v[it] / n }
    }

    /** float32 little-endian bytes: sqlite-vec's blob form of a float[] vector. */
    fun f32Blob(v: FloatArray): ByteArray {
        val b = ByteBuffer.allocate(v.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (x in v) b.putFloat(x)
        return b.array()
    }

    fun fromF32Blob(b: ByteArray): FloatArray {
        val f = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(f.remaining()).also { f.get(it) }
    }
}

/**
 * The question's vector maker (EmbeddingGemma in the app). The SDK does not depend on ONNX Runtime: the app
 * implements this. Called on the caller's thread; may throw (the search then falls back to words, and says so).
 */
interface QueryEmbedder {
    /** sha256 of the model file; a pack's vectors are used only when it equals the pack's embedding.model_sha256. */
    val modelSha256: String

    /** The model's vector for [text] (the prompt is already applied); any length >= the pack's dims. */
    fun embed(text: String): FloatArray
}
