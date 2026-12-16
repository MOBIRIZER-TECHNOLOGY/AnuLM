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
 * Every file is checked against the manifest's sha256 before the pack is used.
 *
 * Search is BM25 over the chunk's words and its "keys" (Hindi, English and Hinglish search words), with
 * Hindi words matched without vowel signs (PageText.words), so "नयिम" from OCR or a typo still finds नियम.
 * The plan is to add vectors (a small embedding model, sqlite-vec) once that model is approved; the
 * manifest's "embedding" says which, null for now.
 */
class StudyPack private constructor(
    val id: String, val title: String, val version: String,
    val chunks: List<Chunk>, val questions: List<Question>,
) {
    class Chunk(val id: String, val chapter: String, val topic: String, val lang: String, val text: String, val keys: String, val src: String)
    class Question(val id: String, val chapter: String, val lang: String, val marks: Int, val question: String,
                   val steps: List<String>, val answers: List<Double>, val answerText: String)
    class Hit(val chunk: Chunk, val score: Double, val shared: Int)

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
        fun tokens(t: String): List<String> = PageText.words(t).toList()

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
            val chunks = lines("chunks.jsonl").map { o ->
                Chunk(o.getString("id"), o.optString("chapter"), o.optString("topic"), o.optString("lang", "hi"),
                    o.getString("text"), o.optString("keys"), o.optString("src"))
            }
            val questions = lines("questions.jsonl").map { o ->
                Question(o.getString("id"), o.optString("chapter_no"), o.optString("lang", "hi"), o.optInt("marks", 1), o.getString("question"),
                    o.optJSONArray("steps")?.let { a -> (0 until a.length()).map { a.getString(it) } }.orEmpty(),
                    o.optJSONArray("answers")?.let { a -> (0 until a.length()).map { a.getDouble(it) } }.orEmpty(),
                    o.optString("answer_text"))
            }
            val title = man.optString("title").ifEmpty { "Class ${man.optString("class")} ${man.optString("subject")}" }
            return StudyPack(man.getString("pack_id"), title, man.optString("version"), chunks, questions)
        }

        /** Packs on the phone: downloaded ones (files/packs/) first, then the starter pack in the app. */
        fun loadAll(ctx: android.content.Context): List<StudyPack> {
            val out = ArrayList<StudyPack>()
            val seen = HashSet<String>()
            File(ctx.filesDir, "packs").listFiles { f -> f.name.endsWith(".pack") }?.sortedBy { it.name }?.forEach { f ->
                runCatching { f.inputStream().use { read(it) } }.getOrNull()?.let { if (seen.add(it.id)) out += it }
            }
            runCatching { ctx.assets.list("packs") }.getOrNull()?.filter { it.endsWith(".pack") }?.forEach { n ->
                runCatching { ctx.assets.open("packs/$n").use { read(it) } }.getOrNull()?.let { if (seen.add(it.id)) out += it }
            }
            return out
        }

        fun sha256(b: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    }
}
