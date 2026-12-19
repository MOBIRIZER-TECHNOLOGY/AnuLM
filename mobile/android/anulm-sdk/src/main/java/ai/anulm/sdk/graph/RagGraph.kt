package ai.anulm.sdk.graph

import ai.anulm.sdk.rag.Filter
import ai.anulm.sdk.rag.Hit
import ai.anulm.sdk.rag.PackStore
import ai.anulm.sdk.rag.QueryEmbedder
import ai.anulm.sdk.rag.SearchMode
import ai.anulm.sdk.rag.SearchOptions
import ai.anulm.sdk.rag.SearchResult
import ai.anulm.sdk.rag.TextNorm

/** The RAG graph's state: the question, what was found, the answer and whether the book text supports it. */
data class RagState(
    val question: String,
    val filter: Filter = Filter.NONE,
    val search: SearchResult? = null,
    val answer: String? = null,
    /** The answer is backed by the retrieved book text ([SupportCheck]). */
    val supported: Boolean? = null,
    /** What to show: the answer, marked "पक्का नहीं" / "Not sure" when it is not supported. */
    val final: String? = null,
) {
    /** The accepted hits (empty before retrieve). */
    val hits: List<Hit> get() = search?.accepted.orEmpty()
    val notSure: Boolean get() = supported == false
    /** The search ran and nothing in the book was close enough to the question. */
    val notFound: Boolean get() = search != null && hits.isEmpty()
    /** The pages of the accepted hits, best first, each once (empty when the pack has no page numbers). */
    val pages: List<String> get() = hits.mapNotNull { it.page?.trim()?.ifEmpty { null } }.distinct()
}

/** Finds book text for a question. [PackStore] is one: see [RagGraph.storeRetriever]. */
fun interface Retriever { suspend fun retrieve(question: String, filter: Filter): SearchResult }

/** Writes the answer from the question and the accepted hits (AnuLM in the app; may ignore empty hits). */
fun interface Answerer { suspend fun answer(question: String, hits: List<Hit>): String }

/** Whether [answer] is supported by [hits]. */
fun interface SupportCheck { fun supported(question: String, answer: String, hits: List<Hit>): Boolean }

/**
 * A simple word check: at least [minOverlap] of the answer's search words (TextNorm, numbers left out, since a
 * worked answer computes new numbers) are in the hits' text, topic or chapter. An answer of fewer than
 * [minWords] such words (e.g. only a number) counts as supported when there is an accepted hit, since nothing
 * else can be checked by words. No hits: never supported. A meaning check (cosine of the answer and the hit)
 * can replace this through [SupportCheck].
 */
class WordSupport(private val minOverlap: Double = 0.5, private val minWords: Int = 3) : SupportCheck {
    override fun supported(question: String, answer: String, hits: List<Hit>): Boolean {
        if (hits.isEmpty()) return false
        val words = TextNorm.words(answer).filter { w -> w.any { !it.isDigit() } }
        if (words.size < minWords) return true
        val book = HashSet<String>()
        for (h in hits) book += TextNorm.words(h.text + " " + h.topic + " " + h.chapter)
        return words.count { it in book }.toDouble() / words.size >= minOverlap
    }
}

/**
 * The standard RAG graph: retrieve -> answer -> check -> END.
 *  - retrieve: the [Retriever] (the pack store's hybrid search; words only when the embedder is missing).
 *  - answer: the [Answerer] with the accepted hits.
 *  - check: [SupportCheck]; an unsupported answer (or one with no accepted book text) is marked
 *    "पक्का नहीं" (question in Devanagari) or "Not sure" (otherwise).
 *
 * [book] is the stricter graph for a child's own book: with no accepted hit it says "not in this book" and the model is
 * not asked at all, and a supported answer ends with the page it came from.
 */
object RagGraph {
    const val NOT_SURE_HI = "पक्का नहीं"
    const val NOT_SURE_EN = "Not sure"
    const val NOT_FOUND_HI = "यह किताब में नहीं मिला।"
    const val NOT_FOUND_EN = "I could not find this in the book."

    fun build(retriever: Retriever, answerer: Answerer, check: SupportCheck = WordSupport(), maxSteps: Int = 8): Graph<RagState> =
        StateGraph<RagState>()
            .addNode("retrieve") { s -> s.copy(search = retriever.retrieve(s.question, s.filter)) }
            .addNode("answer") { s -> s.copy(answer = answerer.answer(s.question, s.hits)) }
            .addNode("check") { s ->
                val a = s.answer.orEmpty()
                val ok = a.isNotBlank() && check.supported(s.question, a, s.hits)
                s.copy(supported = ok, final = if (ok) a else mark(s.question, a))
            }
            .addEdge(START, "retrieve")
            .addEdge("retrieve", "answer")
            .addEdge("answer", "check")
            .addEdge("check", END)
            .compile(maxSteps)

    /** Answers from the book only: retrieve -> (nothing accepted: "not in the book", END) | answer -> check -> END. */
    fun book(retriever: Retriever, answerer: Answerer, check: SupportCheck = WordSupport(), maxSteps: Int = 8): Graph<RagState> =
        StateGraph<RagState>()
            .addNode("retrieve") { s ->
                val r = s.copy(search = retriever.retrieve(s.question, s.filter))
                if (r.notFound) r.copy(supported = false, final = if (hindi(s.question)) NOT_FOUND_HI else NOT_FOUND_EN) else r
            }
            .addNode("answer") { s -> s.copy(answer = answerer.answer(s.question, s.hits)) }
            .addNode("check") { s ->
                val a = s.answer.orEmpty()
                val ok = a.isNotBlank() && check.supported(s.question, a, s.hits)
                s.copy(supported = ok, final = if (ok) cite(s.question, a, s.pages) else mark(s.question, a))
            }
            .addEdge(START, "retrieve")
            .addConditionalEdges("retrieve", setOf("answer", END)) { s -> if (s.notFound) END else "answer" }
            .addEdge("answer", "check")
            .addEdge("check", END)
            .compile(maxSteps)

    private fun hindi(text: String) = text.any { it in 'ऀ'..'ॿ' }

    /** The answer with "(पेज 12)" / "(page 12)" under it: the best hit's page, or nothing when the pack has none. */
    fun cite(question: String, answer: String, pages: List<String>): String {
        val p = pages.firstOrNull() ?: return answer
        return answer + if (hindi(question)) "\n(पेज $p)" else "\n(page $p)"
    }

    /** "पक्का नहीं: <answer>" or "Not sure: <answer>" by the question's script. */
    fun mark(question: String, answer: String): String {
        val tag = if (hindi(question)) NOT_SURE_HI else NOT_SURE_EN
        return if (answer.isBlank()) tag else "$tag: $answer"
    }

    /** The pack store as a retriever: hybrid search with [embedder] (null: words only, said in the result). */
    fun storeRetriever(store: PackStore, embedder: QueryEmbedder?, mode: SearchMode = SearchMode.HYBRID,
                       options: SearchOptions = SearchOptions()): Retriever =
        Retriever { q, f -> store.search(q, mode, f, embedder, options = options) }
}
