package ai.anulm.sdk.rag

import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/**
 * A study pack as the store needs it (edtech/packs/<pack>/build_pack.py): a zip with
 *   manifest.json   pack_id, class, subject, lang, version, files {name: {sha256, size}}, embedding {...}
 *   chunks.jsonl    {"id","chapter_no","chapter","topic","lang","text","keys","src","page"?}
 *   vectors.f16     (optional) one vector per chunk in chunks.jsonl order, float16 little-endian, normalised
 * Every listed file is checked against its sha256 before anything is read; [sha256] is the whole pack's.
 */
class Pack(
    val sha256: String,
    val id: String,
    val version: String,
    val classNo: Int?,
    val subject: String?,
    val language: String?,
    val chunks: List<Chunk>,
    /** Row-major, [chunks].size x [Embedding.dims], normalised; null for a keyword-only pack. */
    val vectors: FloatArray?,
    val embedding: Embedding?,
) {
    class Chunk(val id: String, val text: String, val chapterNo: Int?, val chapter: String, val topic: String,
                val page: String?, val language: String, val source: String, val keys: String)

    /** How the vectors were made; a query must be embedded the same way ([promptQuery], the same model). */
    class Embedding(val dims: Int, val modelSha256: String, val promptQuery: String, val minCosine: Double,
                    val rrfK: Int, val depth: Int)

    companion object {
        /** Reads and checks a pack; throws [IllegalStateException] when a file is missing or its sha256 differs. */
        fun read(bytes: ByteArray): Pack {
            val files = HashMap<String, ByteArray>()
            ZipInputStream(ByteArrayInputStream(bytes)).use { z ->
                while (true) {
                    val e = z.nextEntry ?: break
                    if (!e.isDirectory) files[e.name.substringAfterLast('/')] = z.readBytes()
                }
            }
            val man = JSONObject(String(files["manifest.json"] ?: error("pack has no manifest.json"), Charsets.UTF_8))
            val listed = man.getJSONObject("files")
            for (name in listed.keys()) {
                val want = listed.getJSONObject(name).getString("sha256").lowercase()
                check(sha256(files[name] ?: error("pack is missing $name")) == want) { "pack file $name does not match its checksum" }
            }
            val packLang = man.optString("lang").ifEmpty { null }
            val chunks = String(files["chunks.jsonl"] ?: error("pack has no chunks.jsonl"), Charsets.UTF_8).lineSequence()
                .map { it.trim() }.filter { it.isNotEmpty() }.map { JSONObject(it) }.map { o ->
                    Chunk(o.getString("id"), o.getString("text"),
                        o.opt("chapter_no")?.toString()?.toIntOrNull(), o.optString("chapter"), o.optString("topic"),
                        if (o.has("page") && !o.isNull("page")) o.get("page").toString() else null,
                        o.optString("lang", packLang ?: ""), o.optString("src"), o.optString("keys"))
                }.toList()
            require(chunks.map { it.id }.toSet().size == chunks.size) { "pack has duplicate chunk ids" }
            val (vec, emb) = vectorsOf(man, files, chunks.size)
            return Pack(sha256(bytes), man.getString("pack_id"), man.opt("version")?.toString().orEmpty(),
                man.opt("class")?.toString()?.toIntOrNull(), man.optString("subject").ifEmpty { null }, packLang,
                chunks, vec, emb)
        }

        /** The vectors and their manifest entry, or (null, null) when absent or not fitting the chunks. */
        private fun vectorsOf(man: JSONObject, files: Map<String, ByteArray>, n: Int): Pair<FloatArray?, Embedding?> {
            val e = man.optJSONObject("embedding") ?: return null to null
            val name = e.optString("file", "vectors.f16")
            if (!man.getJSONObject("files").has(name)) return null to null
            val b = files[name] ?: return null to null
            val dims = e.optInt("dims"); val count = e.optInt("count", n)
            if (dims <= 0 || count != n || e.optString("dtype", "float16") != "float16" || b.size != n * dims * 2) return null to null
            val sha = e.optJSONObject("model_sha256")?.optString("onnx/model_q4.onnx").orEmpty()
            val fusion = e.optJSONObject("fusion")
            val emb = Embedding(dims, sha, e.optString("prompt_query", "{query}"), e.optDouble("min_cosine", 0.40),
                fusion?.optInt("k", 60) ?: 60, fusion?.optInt("depth", 20) ?: 20)
            return readF16(b, n, dims) to emb
        }

        fun sha256(b: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

        /** IEEE 754 half (low 16 bits) to float. */
        fun halfToFloat(h: Int): Float {
            val sign = (h ushr 15) and 1
            val exp = (h ushr 10) and 0x1F
            val mant = h and 0x3FF
            val bits = when {
                exp == 0 && mant == 0 -> sign shl 31
                exp == 0 -> {
                    var e = -1; var m = mant
                    while (m and 0x400 == 0) { m = m shl 1; e++ }
                    (sign shl 31) or ((127 - 15 - e) shl 23) or ((m and 0x3FF) shl 13)
                }
                exp == 31 -> (sign shl 31) or (0xFF shl 23) or (mant shl 13)
                else -> (sign shl 31) or ((exp - 15 + 127) shl 23) or (mant shl 13)
            }
            return java.lang.Float.intBitsToFloat(bits)
        }

        fun readF16(b: ByteArray, count: Int, dims: Int): FloatArray {
            require(b.size == count * dims * 2) { "vectors: ${b.size} bytes, want ${count * dims * 2}" }
            return FloatArray(count * dims) { i -> halfToFloat((b[2 * i].toInt() and 0xFF) or ((b[2 * i + 1].toInt() and 0xFF) shl 8)) }
        }
    }
}
