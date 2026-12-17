package ai.anulm.mobile

import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.security.MessageDigest
import java.util.zip.ZipInputStream
import kotlin.math.ln

/**
 * A study pack: one class and subject of our own course material (edtech/packs/, built by build_pack.py),
 * kept on the phone and searched offline. A pack is a zip:
 *   manifest.json  pack_id, class, subject, lang, version, files {name: {sha256, size}}, retrieval, embedding
 *   chunks.jsonl   {"id","chapter_no","chapter","topic","lang","text","keys","src"} short explanations
 *   questions.jsonl {"id","chapter_no","lang","marks","question","steps","answers","answer_text","src"}
 *   learn.jsonl    (optional) Learn-mode steps: {"id","chapter_no","chapter","lang","step","chunk","bit","type","q",
 *                  "options","answer","accept","hint","explain"} (edtech/packs/CLASS6_DEMO_SPEC.md; Learn.kt)
 *   qa.jsonl       (optional) answer bank: our own Q&A {"id","chapter_no","lang","kind","question","answer","src"};
 *                  chapter_no 0 = any chapter of the subject (AnswerBank.kt; edtech/packs/class6_build.py)
 *   vectors.f16    (optional, v2) one EmbeddingGemma vector per chunk, chunks.jsonl order, float16 little-endian,
 *                  manifest "embedding" {dims, count, model_sha256, prompt_query, min_cosine, fusion}
 * Every file is checked against the manifest's sha256 before the pack is used.
 *
 * Search is BM25 over the chunk's words and its "keys" (Hindi, English and Hinglish search words), with
 * Hindi words matched without vowel signs (PageText.words), so "नयिम" from OCR or a typo still finds नियम.
 * A pack with vectors is also searched by meaning ([searchHybrid]): the question's EmbeddingGemma vector
 * (Embedder) against the chunks' vectors, fused with the keyword ranking by reciprocal rank fusion. Without
 * the model or without vectors, keyword search alone, as before (edtech/packs/REVIEW_vector_search.md).
 */
class StudyPack private constructor(
    val id: String, val title: String, val version: String,
    val chunks: List<Chunk>, val questions: List<Question>,
    /** Row-major chunk vectors (normalised), null for a keyword-only pack. */
    private val vectors: FloatArray? = null, val embedding: Embedding? = null,
    /** The manifest's class (6, 10) and subject. */
    val classNo: Int = 0, val subject: String = "",
    /** A demo pack's demo.json (sample questions, page-scan, copy-check and voice examples); null for a study pack. */
    val demo: org.json.JSONObject? = null,
    /** Other files of a demo pack (its example photos), by name. */
    private val extras: Map<String, ByteArray> = emptyMap(),
    /** Learn-mode steps (learn.jsonl), empty when the pack has none (Learn then makes steps from the chunks). */
    val learn: List<Learn.Step> = emptyList(),
    /** The answer bank (qa.jsonl), empty when the pack has none. */
    val bank: List<Qa> = emptyList(),
    val bankEmbedding: BankEmbedding? = null,
) {
    /** One answer-bank row: a question we wrote and its answer, for chapter [chapterNo] (0: any chapter). */
    class Qa(val id: String, val chapterNo: Int, val lang: String, val kind: String, val question: String, val answer: String,
             /** The question's EmbeddingGemma vector (qa_vectors.f16, normalised), null when the pack has none. */
             val vec: FloatArray? = null)
    /** The manifest's "qa_embedding": how the bank questions' vectors were made; null without them. */
    class BankEmbedding(val dims: Int, val modelSha256: String, val minCosine: Double)
    fun extra(name: String): ByteArray? = extras[name]
    /** The demo's title in [lang] ("Class 6 Science" / "कक्षा 6 विज्ञान"); the pack title otherwise. */
    fun titleIn(lang: String): String = demo?.optJSONObject("title")?.optString(lang)?.takeIf { it.isNotBlank() } ?: title
    /** The manifest's "embedding": how the chunk vectors were made, so a query vector can match them. */
    class Embedding(val dims: Int, val modelSha256: String, val promptQuery: String, val minCosine: Double,
                    val rrfK: Int, val depth: Int)
    class Chunk(val id: String, val chapter: String, val topic: String, val lang: String, val text: String, val keys: String, val src: String,
                val chapterNo: Int = 0)
    class Question(val id: String, val chapter: String, val lang: String, val marks: Int, val question: String,
                   val steps: List<String>, val answers: List<Double>, val answerText: String,
                   /** Key points a written answer must have, each as alternative words (PointCheck); empty for maths. */
                   val points: List<List<String>> = emptyList())
    /** [cosine] is the vector match (NaN when the hit came from keywords alone). */
    class Hit(val chunk: Chunk, val score: Double, val shared: Int, val cosine: Double = Double.NaN)

    /** Vectors are here and were made by the model with [modelSha256] (the Embedder's). */
    fun hasVectors(modelSha256: String = Embedder.MODEL_SHA256): Boolean =
        vectors != null && embedding != null && embedding.modelSha256.equals(modelSha256, ignoreCase = true)

    private val docs: List<Map<String, Int>> = chunks.map { c ->
        val m = HashMap<String, Int>()
        for (w in tokens(c.text)) m[w] = (m[w] ?: 0) + 1
        for (w in tokens(c.keys + " " + c.topic + " " + c.chapter)) m[w] = (m[w] ?: 0) + 2     // search words count double
        m
    }
    private val df: Map<String, Int> = HashMap<String, Int>().also { d -> docs.forEach { m -> m.keys.forEach { d[it] = (d[it] ?: 0) + 1 } } }
    private val avgLen = docs.map { it.values.sum() }.average().coerceAtLeast(1.0)

    /** The [k] chunks that fit [q] best; a hit needs at least [minShared] of the question's words. */
    fun search(q: String, k: Int = 3, minShared: Int = 2): List<Hit> {
        val qw = query(q)
        if (qw.isEmpty()) return emptyList()
        val n = docs.size.toDouble()
        return docs.mapIndexedNotNull { i, m ->
            val shared = qw.count { it in m }
            if (shared < minShared) return@mapIndexedNotNull null
            val len = m.values.sum()
            var s = 0.0
            for (w in qw) {
                val tf = m[w] ?: continue
                val idf = ln(1 + (n - df.getValue(w) + 0.5) / (df.getValue(w) + 0.5))
                s += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / avgLen))
            }
            Hit(chunks[i], s, shared)
        }.sortedByDescending { it.score }.take(k)
    }

    /** Keyword + meaning: the keyword ranking (one shared word is enough here) and the chunks nearest to [queryVec]
     *  (the Embedder's full 768-number vector for the question; cut to the pack's dims here) fused by reciprocal
     *  rank fusion. [Hit.score] is the fused score, [Hit.shared] the question words the chunk has, [Hit.cosine] the
     *  vector match. Plain [search] when there is no query vector or the pack has no vectors. Use [accept] to
     *  decide whether a hit answers the question. */
    fun searchHybrid(q: String, queryVec: FloatArray?, k: Int = 3): List<Hit> {
        val e = embedding
        val m = vectors
        if (queryVec == null || m == null || e == null) return search(q, k)
        val kw = search(q, e.depth, minShared = 1)
        val qv = VecMath.truncate(queryVec, e.dims)
        if (qv.size != e.dims) return search(q, k)
        val vec = VecMath.top(m, e.dims, qv, e.depth)
        val byIdx = chunks.indices.associateBy { chunks[it].id }
        val shared = kw.associate { byIdx.getValue(it.chunk.id) to it.shared }
        val cos = vec.toMap()
        val qw = query(q)
        return VecMath.rrf(listOf(kw.map { byIdx.getValue(it.chunk.id) }, vec.map { it.first }), e.rrfK).take(k).map { (i, s) ->
            val c = cos[i]?.toDouble() ?: dot(m, e.dims, qv, i)
            Hit(chunks[i], s, shared[i] ?: tokensOf(i).count { it in qw }, c)
        }
    }

    /** A hit that answers the question: the keyword rule (at least two of the question's words, and at least half
     *  of them, as Assistant.fromPack asks) or, from meaning search, a vector match of at least the pack's
     *  min_cosine (0.40 for EmbeddingGemma 256d: our pack questions score 0.38-0.79, off-topic questions such as
     *  "भारत की राजधानी" at most 0.37). */
    fun accept(h: Hit, q: String): Boolean {
        val qn = query(q).size
        if (h.shared >= 2 && h.shared * 2 >= qn) return true
        val e = embedding ?: return false
        return !h.cosine.isNaN() && h.cosine >= e.minCosine
    }

    private fun dot(m: FloatArray, dims: Int, q: FloatArray, row: Int): Double {
        var s = 0.0
        for (j in 0 until dims) s += m[row * dims + j] * q[j]
        return s
    }

    private fun tokensOf(i: Int): Set<String> = docs[i].keys

    /** The same pack with only chapter [no]'s chunks, questions and steps (vectors kept for those rows), so a
     *  chapter chat searches that chapter alone. */
    fun onlyChapter(no: Int): StudyPack {
        val keep = chunks.indices.filter { chunks[it].chapterNo == no }
        val v = vectors?.let { m -> val d = embedding!!.dims
            FloatArray(keep.size * d).also { out -> keep.forEachIndexed { r, i -> System.arraycopy(m, i * d, out, r * d, d) } } }
        return StudyPack(id, title, version, keep.map { chunks[it] }, questions.filter { it.chapter.toIntOrNull() == no },
            v, embedding.takeIf { v != null }, classNo, subject, demo, extras, learn.filter { it.chapterNo == no },
            bank.filter { it.chapterNo == no || it.chapterNo == 0 }, bankEmbedding)
    }

    /** The chunks of the chapter whose name the question contains ("त्रिभुज: आसान भाषा में समझाइए", a tap
     *  on the study home), best first by the rest of the question; empty when it names no chapter. */
    fun chapter(q: String): List<Chunk> {
        val name = chunks.map { it.chapter }.distinct().filter { it.isNotBlank() && q.contains(it, ignoreCase = true) }
            .maxByOrNull { it.length } ?: return emptyList()
        val mine = chunks.filter { it.chapter == name }
        val rest = query(q.replace(name, " ", ignoreCase = true))
        return if (rest.isEmpty()) mine else mine.sortedByDescending { c -> tokens(c.text + " " + c.keys + " " + c.topic).count { it in rest } }
    }

    companion object {
        /** Search words; ZWJ/ZWNJ removed and NFC first (TextNorm.clean), so typed and OCR Hindi match the pack. */
        fun tokens(t: String): List<String> = PageText.words(ai.anulm.sdk.rag.TextNorm.clean(t)).toList()

        /** Words that ask, not what is asked about ("समझाइए", "कैसे", "explain"): left out of a question's
         *  words, so "त्रिभुज आसान भाषा में समझाइए" is one word long, not four. */
        private val ASK = setOf("समझाइए", "समझाइये", "समझाओ", "समझा", "बताइए", "बताइये", "बताओ", "आसान", "भाषा", "सरल", "कैसे",
            "निकालें", "निकालते", "निकाले", "निकालो", "करें", "करते", "कीजिए", "ज्ञात", "मतलब", "explain", "simple", "simply",
            "tell", "please", "about", "find", "kya", "hai", "kaise", "batao", "samjhao")
            .flatMap { PageText.words(it) }.toSet()

        fun query(q: String): Set<String> = tokens(q).filter { it !in ASK }.toSet()

        /** Reads and checks a pack; throws when a file is missing or does not match its sha256. */
        fun read(input: InputStream): StudyPack {
            val files = HashMap<String, ByteArray>()
            ZipInputStream(input.buffered()).use { z ->
                while (true) {
                    val e = z.nextEntry ?: break
                    if (!e.isDirectory) files[e.name.substringAfterLast('/')] = z.readBytes()
                }
            }
            val man = JSONObject(String(files["manifest.json"] ?: error("pack has no manifest.json"), Charsets.UTF_8))
            val listed = man.getJSONObject("files")
            for (name in listed.keys()) {
                val want = listed.getJSONObject(name).getString("sha256").lowercase()
                val got = sha256(files[name] ?: error("pack is missing $name"))
                check(got == want) { "pack file $name does not match its checksum" }
            }
            fun lines(name: String) = String(files[name] ?: ByteArray(0), Charsets.UTF_8).lineSequence()
                .map { it.trim() }.filter { it.isNotEmpty() }.map { JSONObject(it) }.toList()
            val rows = lines("chunks.jsonl")
            // A pack without chapter numbers: its chapters numbered in order of first appearance.
            val names = rows.map { it.optString("chapter") }.distinct()
            val chunks = rows.map { o ->
                Chunk(o.getString("id"), o.optString("chapter"), o.optString("topic"), o.optString("lang", "hi"),
                    o.getString("text"), o.optString("keys"), o.optString("src"),
                    o.optInt("chapter_no", 0).takeIf { it > 0 } ?: (names.indexOf(o.optString("chapter")) + 1))
            }
            val learn = lines("learn.jsonl").takeIf { listed.has("learn.jsonl") }.orEmpty().mapNotNull { runCatching { Learn.parse(it) }.getOrNull() }
            val bankRows = lines("qa.jsonl").takeIf { listed.has("qa.jsonl") }.orEmpty().toList()
            val (bankVecs, bankEmbedding) = bankVectorsOf(man, files, bankRows.size)
            val bank = bankRows.mapIndexed { i, o ->
                Qa(o.getString("id"), o.optInt("chapter_no", 0), o.optString("lang", "hi"), o.optString("kind"),
                    o.getString("question"), o.getString("answer"),
                    bankVecs?.let { m -> val d = bankEmbedding!!.dims; m.copyOfRange(i * d, (i + 1) * d) })
            }
            val questions = lines("questions.jsonl").map { o ->
                Question(o.getString("id"), o.optString("chapter_no"), o.optString("lang", "hi"), o.optInt("marks", 1), o.getString("question"),
                    o.optJSONArray("steps")?.let { a -> (0 until a.length()).map { a.getString(it) } }.orEmpty(),
                    o.optJSONArray("answers")?.let { a -> (0 until a.length()).map { a.getDouble(it) } }.orEmpty(),
                    o.optString("answer_text"),
                    o.optJSONArray("points")?.let { a -> (0 until a.length()).map { i -> a.getJSONArray(i).let { x -> (0 until x.length()).map { x.getString(it) } } } }.orEmpty())
            }
            val title = man.optString("title").ifEmpty { "Class ${man.optString("class")} ${man.optString("subject")}" }
            val (vectors, embedding) = vectorsOf(man, files, chunks.size)
            val demo = files["demo.json"]?.takeIf { listed.has("demo.json") }?.let { JSONObject(String(it, Charsets.UTF_8)) }
            val extras = if (demo == null) emptyMap() else files.filterKeys { listed.has(it) && it.endsWith(".jpg") }
            return StudyPack(man.getString("pack_id"), title, man.optString("version"), chunks, questions, vectors, embedding,
                man.optInt("class"), man.optString("subject"), demo, extras, learn, bank, bankEmbedding)
        }

        /** The answer bank's question vectors (qa_vectors.f16) and their manifest entry; (null, null) when the pack
         *  has none or they do not fit the rows (the bank is still used, by keyword). */
        private fun bankVectorsOf(man: JSONObject, files: Map<String, ByteArray>, n: Int): Pair<FloatArray?, BankEmbedding?> {
            val e = man.optJSONObject("qa_embedding") ?: return null to null
            val name = e.optString("file", "qa_vectors.f16")
            if (n == 0 || !man.getJSONObject("files").has(name)) return null to null
            val b = files[name] ?: return null to null
            val dims = e.optInt("dims"); val count = e.optInt("count", n)
            if (dims <= 0 || count != n || e.optString("dtype", "float16") != "float16" || b.size != n * dims * 2) return null to null
            val sha = e.optJSONObject("model_sha256")?.optString("onnx/model_q4.onnx").orEmpty()
            return VecMath.readF16(b, n, dims) to BankEmbedding(dims, sha, e.optDouble("min_cosine", 0.70))
        }

        /** The pack's vectors and their manifest entry; (null, null) when it has none or they do not fit the chunks
         *  (the pack is still used, by keyword). The file's sha256 was already checked with the others. */
        private fun vectorsOf(man: JSONObject, files: Map<String, ByteArray>, n: Int): Pair<FloatArray?, Embedding?> {
            val e = man.optJSONObject("embedding") ?: return null to null
            val name = e.optString("file", "vectors.f16")
            if (!man.getJSONObject("files").has(name)) return null to null
            val b = files[name] ?: return null to null
            val dims = e.optInt("dims"); val count = e.optInt("count", n)
            if (dims <= 0 || count != n || e.optString("dtype", "float16") != "float16" || b.size != n * dims * 2) return null to null
            val sha = e.optJSONObject("model_sha256")?.optString("onnx/model_q4.onnx").orEmpty()
            val fusion = e.optJSONObject("fusion")
            val emb = Embedding(dims, sha, e.optString("prompt_query", Embedder.PROMPT_QUERY), e.optDouble("min_cosine", 0.40),
                fusion?.optInt("k", 60) ?: 60, fusion?.optInt("depth", 20) ?: 20)
            return VecMath.readF16(b, n, dims) to emb
        }

        /** Packs on the phone: downloaded ones (files/packs/) and the starter packs in the app; of several with one
         *  pack_id, the highest version (a downloaded one on a tie), so a v2 pack with vectors replaces v1. */
        fun loadAll(ctx: android.content.Context): List<StudyPack> {
            val all = ArrayList<StudyPack>()
            File(ctx.filesDir, "packs").listFiles { f -> f.name.endsWith(".pack") }?.sortedBy { it.name }?.forEach { f ->
                runCatching { f.inputStream().use { read(it) } }.getOrNull()?.let { all += it }
            }
            runCatching { ctx.assets.list("packs") }.getOrNull()?.filter { it.endsWith(".pack") }?.sorted()?.forEach { n ->
                runCatching { ctx.assets.open("packs/$n").use { read(it) } }.getOrNull()?.let { all += it }
            }
            return newest(all)
        }

        /** One pack per pack_id: the highest numeric version, the first listed on a tie; order of first appearance. */
        fun newest(packs: List<StudyPack>): List<StudyPack> {
            val best = LinkedHashMap<String, StudyPack>()
            for (p in packs) {
                val have = best[p.id]
                if (have == null || (p.version.toDoubleOrNull() ?: 0.0) > (have.version.toDoubleOrNull() ?: 0.0)) best[p.id] = p
            }
            return best.values.toList()
        }

        fun sha256(b: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    }
}
