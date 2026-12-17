package ai.anulm.sdk.memory

import ai.anulm.sdk.rag.QueryEmbedder
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.sqrt

/**
 * On-device memory for an assistant: what the person asked it to remember (semantic memory: FACT) and what
 * happened (episodic memory: EPISODE, e.g. "studied Science chapter 4, 4 of 5 right"). One JSON file in the
 * app's private folder; nothing leaves the phone, and [forget] / [clear] remove items for good.
 *
 * Search is by meaning when an [embedder] is given (EmbeddingGemma's retrieval prompts: an item is a document,
 * the question a query), fused with a word match, so it also works without the model (words only) and a fact
 * saved before the model arrived is embedded when it is next needed.
 *
 *     val m = MemoryStore(File(filesDir, "memory.json"), embedder)
 *     m.add(MemoryStore.Kind.FACT, "my exam is on 20 March")
 *     m.search("when is my exam?", kinds = setOf(MemoryStore.Kind.FACT)).firstOrNull()?.item?.text
 *
 * Not for secrets: items are stored as plain text (in the app's private storage, like its chats).
 */
class MemoryStore(
    private val file: File,
    @Volatile var embedder: QueryEmbedder? = null,
    private val dims: Int = 256,
    private val now: () -> Long = { System.currentTimeMillis() },
    /** Oldest items go first past this many (facts are kept over episodes). */
    private val maxItems: Int = 2000,
) {
    enum class Kind { FACT, EPISODE }

    class Item(val id: Long, val kind: Kind, val text: String, val at: Long, val tags: Map<String, String> = emptyMap(),
               internal var vec: FloatArray? = null, internal var vecModel: String? = null)

    /** [cosine] is NaN when the item was found by its words alone. */
    class Hit(val item: Item, val score: Double, val cosine: Double, val words: Double)

    private val items = ArrayList<Item>()
    private var nextId = 1L

    init { load() }

    @Synchronized fun all(kind: Kind? = null): List<Item> = items.filter { kind == null || it.kind == kind }.sortedBy { it.at }

    @Synchronized fun size(): Int = items.size

    /** Saves [text]; the same text again (same kind) only moves the old item's time. Returns the item. [embedNow]
     *  false leaves the vector for the next search (as [upsert]). */
    @Synchronized fun add(kind: Kind, text: String, tags: Map<String, String> = emptyMap(), at: Long = now(),
                          embedNow: Boolean = true): Item {
        val t = text.trim()
        require(t.isNotEmpty()) { "empty memory" }
        items.firstOrNull { it.kind == kind && norm(it.text) == norm(t) }?.let { old ->
            val moved = Item(old.id, kind, t, at, old.tags + tags, old.vec, old.vecModel)
            items[items.indexOf(old)] = moved
            save()
            return moved
        }
        val item = Item(nextId++, kind, t, at, tags)
        if (embedNow) embed(item)
        items += item
        trim()
        save()
        return item
    }

    /** Saves [text] as the item whose tag "key" is [key], replacing that item if there is one (one diary line
     *  per chapter and day, updated as the session goes on, not one per step). [embedNow] false leaves the vector
     *  for the next search that needs it (an embedder that is not thread-safe stays on the search thread). */
    @Synchronized fun upsert(kind: Kind, key: String, text: String, tags: Map<String, String> = emptyMap(), at: Long = now(),
                             embedNow: Boolean = true): Item {
        val t = text.trim()
        require(t.isNotEmpty()) { "empty memory" }
        val old = items.firstOrNull { it.kind == kind && it.tags["key"] == key }
        val item = Item(old?.id ?: nextId++, kind, t, at, tags + ("key" to key),
            old?.vec?.takeIf { old.text == t }, old?.vecModel?.takeIf { old.text == t })
        if (item.vec == null && embedNow) embed(item)
        if (old != null) items[items.indexOf(old)] = item else items += item
        trim()
        save()
        return item
    }

    @Synchronized fun forget(id: Long): Boolean = items.removeAll { it.id == id }.also { if (it) save() }

    /** Removes every item of [kind] (all kinds when null). */
    @Synchronized fun clear(kind: Kind? = null) { items.removeAll { kind == null || it.kind == kind }; save() }

    /** Items of [kinds] (from [since], ms) that fit [query], best first. Words-only when there is no embedder. */
    @Synchronized fun search(query: String, k: Int = 3, kinds: Set<Kind> = Kind.values().toSet(), since: Long = 0,
                             until: Long = Long.MAX_VALUE, minScore: Double = 0.0): List<Hit> {
        val pool = items.filter { it.kind in kinds && it.at in since..until }
        if (pool.isEmpty()) return emptyList()
        val qv = embedder?.let { e -> runCatching { unit(e.embed(PROMPT_QUERY + query)) }.getOrNull() }
        val qw = words(query)
        var embedded = false
        val hits = pool.map { it ->
            if (qv != null && (it.vec == null || it.vecModel != embedder?.modelSha256)) { embed(it); embedded = true }
            val cos = if (qv != null && it.vec != null) dot(qv, it.vec!!) else Double.NaN
            val w = wordScore(qw, words(it.text))
            Hit(it, if (cos.isNaN()) w else cos + WORD_WEIGHT * w, cos, w)
        }
        if (embedded) save()
        return hits.filter { it.score > minScore && (it.words > 0 || (!it.cosine.isNaN() && it.cosine >= MIN_COSINE)) }
            .sortedByDescending { it.score }.take(k)
    }

    private fun embed(item: Item) {
        val e = embedder ?: return
        runCatching { unit(e.embed(PROMPT_DOC + item.text)) }.getOrNull()?.let { item.vec = it; item.vecModel = e.modelSha256 }
    }

    private fun unit(v: FloatArray): FloatArray {
        val c = v.copyOf(minOf(dims, v.size))
        var s = 0.0
        for (x in c) s += x * x
        val n = sqrt(s).toFloat().coerceAtLeast(1e-12f)
        for (i in c.indices) c[i] /= n
        return c
    }

    private fun dot(a: FloatArray, b: FloatArray): Double {
        var s = 0.0
        for (i in 0 until minOf(a.size, b.size)) s += a[i] * b[i]
        return s
    }

    private fun trim() {
        while (items.size > maxItems) {
            val drop = items.filter { it.kind == Kind.EPISODE }.minByOrNull { it.at } ?: items.minBy { it.at }
            items.remove(drop)
        }
    }

    private fun load() {
        if (!file.exists()) return
        val a = runCatching { JSONObject(file.readText(Charsets.UTF_8)).getJSONArray("items") }.getOrNull() ?: return
        for (i in 0 until a.length()) {
            val o = a.getJSONObject(i)
            val tags = o.optJSONObject("tags")?.let { t -> t.keys().asSequence().associateWith { t.getString(it) } }.orEmpty()
            val vec = o.optJSONArray("vec")?.let { v -> FloatArray(v.length()) { v.getDouble(it).toFloat() } }
            val kind = runCatching { Kind.valueOf(o.getString("kind")) }.getOrNull() ?: continue
            items += Item(o.getLong("id"), kind, o.getString("text"), o.getLong("at"), tags, vec, o.optString("vec_model").ifEmpty { null })
        }
        nextId = (items.maxOfOrNull { it.id } ?: 0L) + 1
    }

    private fun save() {
        val a = JSONArray()
        for (it in items) {
            val o = JSONObject().put("id", it.id).put("kind", it.kind.name).put("text", it.text).put("at", it.at)
            if (it.tags.isNotEmpty()) o.put("tags", JSONObject(it.tags))
            it.vec?.let { v -> o.put("vec", JSONArray().apply { v.forEach { x -> put(Math.round(x * 1e5) / 1e5) } }); o.put("vec_model", it.vecModel) }
            a.put(o)
        }
        // Write a new file, sync it, then move it over the old one in one step: a full disk or a crash leaves
        // the old memory as it was, never a half-written or missing file.
        saveFailed = runCatching {
            file.parentFile?.mkdirs()
            val tmp = File(file.path + ".tmp")
            java.io.FileOutputStream(tmp).use { out ->
                out.write(JSONObject().put("version", 1).put("items", a).toString().toByteArray(Charsets.UTF_8))
                out.fd.sync()
            }
            try {
                java.nio.file.Files.move(tmp.toPath(), file.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                    java.nio.file.StandardCopyOption.ATOMIC_MOVE)
            } catch (e: java.nio.file.AtomicMoveNotSupportedException) {
                java.nio.file.Files.move(tmp.toPath(), file.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING)
            }
        }.isFailure
    }

    /** The last save did not reach the disk (full storage): what is in memory now may be lost at restart. */
    @Volatile var saveFailed: Boolean = false
        private set

    companion object {
        /** EmbeddingGemma's retrieval prompts (edtech/packs/vectors/embed.py). */
        const val PROMPT_QUERY = "task: search result | query: "
        const val PROMPT_DOC = "title: none | text: "
        /** A meaning match without a word in common must reach this cosine. */
        const val MIN_COSINE = 0.40     // a floor only: callers decide (StudyMemory needs 0.60, or 0.45 with a margin)
        const val WORD_WEIGHT = 0.3

        private val WORD = Regex("""[\p{L}\p{M}\p{N}]+""")
        private val STOP = setOf(
            "i", "me", "my", "mine", "we", "our", "you", "your", "the", "a", "an", "is", "are", "was", "were", "be", "to", "of",
            "in", "on", "at", "for", "and", "or", "what", "when", "where", "which", "who", "how", "did", "do", "does", "tell",
            "remember", "that", "this", "it", "please", "about",
            "मैं", "मैंने", "मेरा", "मेरी", "मेरे", "मुझे", "हम", "हमारा", "तुम", "आप", "का", "की", "के", "को", "में", "पर", "से", "है",
            "हैं", "था", "थी", "थे", "क्या", "कब", "कहाँ", "कौन", "कैसे", "और", "या", "याद", "रखना", "बताओ", "बता", "कि", "तो", "ने")

        fun words(t: String): Set<String> =
            WORD.findAll(t.lowercase()).map { it.value }.filter { it.length >= 2 && it !in STOP }.toSet()

        private fun norm(t: String) = WORD.findAll(t.lowercase()).joinToString(" ") { it.value }

        /** Share of the query's words found in the item (an ending may differ: "exam" / "exams", "परीक्षा" / "परीक्षाएँ"). */
        fun wordScore(q: Set<String>, doc: Set<String>): Double {
            if (q.isEmpty()) return 0.0
            val hit = q.count { w -> w in doc || doc.any { d -> val (a, b) = if (w.length <= d.length) w to d else d to w
                a.length >= 3 && b.startsWith(a) && b.length - a.length <= 3 } }
            return hit.toDouble() / q.size
        }
    }
}
