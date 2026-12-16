package ai.anulm.sdk.rag

import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.security.MessageDigest
import java.util.zip.ZipInputStream
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * A study pack as the store needs it (edtech/packs/<pack>/build_pack.py): a zip with
 *   manifest.json   pack_id, class, subject, lang, version, files {name: {sha256, size}}, embedding {...}, store {...}?
 *   chunks.jsonl    {"id","chapter_no","chapter","topic","lang","text","keys","src","page"?}
 *   vectors.f16     (optional) one vector per chunk in chunks.jsonl order, float16 little-endian, normalised,
 *                   made on the PC (edtech/packs/vectors/embed.py); the phone never embeds chunks
 *   store.sqlite    (optional) the store already built on the PC (pack_store.py embed-store), same schema
 * Every listed file is checked against its sha256 before anything is read; [sha256] is the whole pack's.
 *
 * The vectors are used only when the manifest pins how they were made: `embedding.dims`, `count`, `dtype`
 * float16 and `model_sha256["onnx/model_q4.onnx"]` (the embedder's file; a query vector from another model is
 * refused at search time), and when every vector is finite with length 1 (float16 rounding allowed). Otherwise
 * the pack is keyword-only and [vectorNote] says why. `embedding.model`, `revision` and `prompt_version` are
 * read when present.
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
    /** Why a pack that lists vectors is keyword-only (null when the vectors are used or there are none). */
    val vectorNote: String? = null,
    /** The files the store rows are made from, "chunks.jsonl:<sha256>[ vectors.f16:<sha256>]" (store meta `sources`). */
    val sources: String = "",
    /** A store built on the PC and shipped in the pack; null when there is none. */
    val prebuilt: Prebuilt? = null,
) {
    class Chunk(val id: String, val text: String, val chapterNo: Int?, val chapter: String, val topic: String,
                val page: String?, val language: String, val source: String, val keys: String)

    /** How the vectors were made; a query must be embedded the same way ([promptQuery], the same model). */
    class Embedding(val dims: Int, val modelSha256: String, val promptQuery: String, val minCosine: Double,
                    val rrfK: Int, val depth: Int,
                    /** The document prompt the chunks were embedded with ("title: {chapter}: {topic} | text: {text}"). */
                    val promptDoc: String = "",
                    /** The model's name and revision as the manifest gives them ("" when absent). */
                    val model: String = "",
                    val promptVersion: String = "")

    /** manifest.store: the shipped store file, the schema and word rule it was built with. */
    class Prebuilt(val file: String, val bytes: ByteArray, val schema: Int, val textNorm: String)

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
            val shas = HashMap<String, String>()
            for (name in listed.keys()) {
                val want = listed.getJSONObject(name).getString("sha256").lowercase()
                check(sha256(files[name] ?: error("pack is missing $name")) == want) { "pack file $name does not match its checksum" }
                shas[name] = want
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
            val v = vectorsOf(man, files, chunks.size)
            val sources = "chunks.jsonl:" + (shas["chunks.jsonl"] ?: sha256(files.getValue("chunks.jsonl"))) +
                (v.file?.let { " $it:" + shas.getValue(it) } ?: "")
            val st = man.optJSONObject("store")
            val pre = st?.optString("file")?.takeIf { it.isNotEmpty() && shas.containsKey(it) }?.let { f ->
                Prebuilt(f, files.getValue(f), st.optInt("schema"), st.optString("text_norm"))
            }
            return Pack(sha256(bytes), man.getString("pack_id"), man.opt("version")?.toString().orEmpty(),
                man.opt("class")?.toString()?.toIntOrNull(), man.optString("subject").ifEmpty { null }, packLang,
                chunks, v.vectors, v.embedding, v.note, sources, pre)
        }

        private class Vectors(val vectors: FloatArray?, val embedding: Embedding?, val note: String?, val file: String?)

        /** The vectors and their manifest entry; none (with a note when the pack lists some) when they do not fit. */
        private fun vectorsOf(man: JSONObject, files: Map<String, ByteArray>, n: Int): Vectors {
            val e = man.optJSONObject("embedding") ?: return Vectors(null, null, null, null)
            val name = e.optString("file", "vectors.f16")
            fun none(why: String) = Vectors(null, null, "vectors not used: $why", null)
            if (!man.getJSONObject("files").has(name)) return none("$name is not listed in the manifest")
            val b = files[name] ?: return none("$name is missing")
            val dims = e.optInt("dims"); val count = e.optInt("count", n)
            if (dims <= 0) return none("no dims")
            if (count != n) return none("$count vectors for $n chunks")
            if (e.optString("dtype", "float16") != "float16") return none("dtype ${e.optString("dtype")} (want float16)")
            if (b.size != n * dims * 2) return none("$name has ${b.size} bytes, want ${n * dims * 2}")
            val sha = e.optJSONObject("model_sha256")?.optString("onnx/model_q4.onnx").orEmpty().lowercase()
            if (!Regex("[0-9a-f]{64}").matches(sha)) return none("the embedding model is not pinned (model_sha256)")
            val vec = readF16(b, n, dims)
            badVector(vec, n, dims)?.let { return none(it) }
            val fusion = e.optJSONObject("fusion")
            val model = listOf(e.optString("model"), e.optString("revision")).filter { it.isNotEmpty() }.joinToString(" @ ")
            val emb = Embedding(dims, sha, e.optString("prompt_query", "{query}"), e.optDouble("min_cosine", 0.40),
                fusion?.optInt("k", 60) ?: 60, fusion?.optInt("depth", 20) ?: 20,
                e.optString("prompt_doc"), model, e.optString("prompt_version"))
            return Vectors(vec, emb, null, name)
        }

        /** Why the vectors cannot be the normalised vectors embed.py writes (a NaN, or a length far from 1), or null. */
        fun badVector(v: FloatArray, n: Int, dims: Int): String? {
            for (i in 0 until n) {
                var s = 0.0
                for (j in 0 until dims) { val x = v[i * dims + j]; if (!x.isFinite()) return "vector ${i + 1} is not finite"; s += x.toDouble() * x }
                if (abs(sqrt(s) - 1.0) > 0.01) return "vector ${i + 1} has length %.3f, not 1".format(java.util.Locale.ROOT, sqrt(s))
            }
            return null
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
