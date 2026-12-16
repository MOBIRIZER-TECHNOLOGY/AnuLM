package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.abs
import kotlin.math.sqrt

/** Meaning search: float16, Matryoshka cut, ranking, fusion, the tokenizer port and packs with / without vectors. */
class VectorSearchTest {
    @Test fun halfFloats() {
        assertEquals(1.0f, VecMath.halfToFloat(0x3C00), 0f)
        assertEquals(-2.0f, VecMath.halfToFloat(0xC000), 0f)
        assertEquals(0.5f, VecMath.halfToFloat(0x3800), 0f)
        assertEquals(65504f, VecMath.halfToFloat(0x7BFF), 0f)
        assertEquals(5.9604645e-8f, VecMath.halfToFloat(0x0001), 0f)          // smallest subnormal
        assertEquals(0f, VecMath.halfToFloat(0x0000), 0f)
        assertTrue(VecMath.halfToFloat(0x7C00).isInfinite())
        // little-endian rows
        assertArrayEquals(floatArrayOf(1f, 0.5f, -2f, 0f), VecMath.readF16(byteArrayOf(0, 0x3C, 0, 0x38, 0, 0xC0.toByte(), 0, 0), 2, 2), 0f)
    }

    @Test fun matryoshkaCutIsNormalised() {
        val v = VecMath.truncate(floatArrayOf(3f, 4f, 100f, 100f), 2)
        assertArrayEquals(floatArrayOf(0.6f, 0.8f), v, 1e-6f)
        assertEquals(4, VecMath.truncate(floatArrayOf(1f, 1f, 1f, 1f), 8).size)
    }

    @Test fun topAndFusion() {
        val m = floatArrayOf(1f, 0f, 0f, 1f, 0.6f, 0.8f)                     // three rows, 2 dims
        val t = VecMath.top(m, 2, floatArrayOf(0f, 1f), 3)
        assertEquals(listOf(1, 2, 0), t.map { it.first })
        assertEquals(0.8f, t[1].second, 1e-6f)
        // in both lists beats first in one; ties by id
        val f = VecMath.rrf(listOf(listOf(5, 7), listOf(7, 9)), k = 60)
        assertEquals(listOf(7, 5, 9), f.map { it.first })
        assertEquals(1.0 / 62 + 1.0 / 61, f[0].second, 1e-12)
        assertEquals(listOf(1, 2), VecMath.rrf(listOf(listOf(2), listOf(1)), 60).map { it.first })
    }

    // ---- tokenizer ----

    private fun piece(text: String, score: Float, type: Int): ByteArray {
        val o = ByteArrayOutputStream()
        val t = text.toByteArray(Charsets.UTF_8)
        o.write(0x0A); o.write(t.size); o.write(t)                         // field 1, string (short)
        o.write(0x15); val b = java.lang.Float.floatToIntBits(score); for (i in 0 until 4) o.write((b ushr (8 * i)) and 0xFF)
        o.write(0x18); o.write(type)
        val body = o.toByteArray()
        return byteArrayOf(0x0A, body.size.toByte()) + body
    }

    private fun model(vararg ps: Triple<String, Float, Int>): GemmaTokenizer {
        val o = ByteArrayOutputStream()
        ps.forEach { o.write(piece(it.first, it.second, it.third)) }
        o.write(byteArrayOf(0x12, 2, 0x08, 0x02))                           // trainer_spec {model_type: BPE}: skipped
        return GemmaTokenizer.read(o.toByteArray())
    }

    private fun base(ab: Float, bc: Float) = arrayOf(
        Triple("<pad>", 0f, 3), Triple("<eos>", 0f, 3), Triple("<bos>", 0f, 3), Triple("<unk>", 0f, 2),
        Triple("a", -5f, 1), Triple("b", -5f, 1), Triple("c", -5f, 1), Triple("▁", -5f, 1),
        Triple("ab", ab, 1), Triple("bc", bc, 1), Triple("abc", -3f, 1), Triple("▁a", -1f, 1),
        Triple("\n", 0f, 4), Triple("<0xC3>", 0f, 6), Triple("<0xA9>", 0f, 6),
    )

    @Test fun bpeMergesByScore() {
        // bc scores higher: a + bc -> abc; ab higher: ab + c -> abc; same result, other path
        assertArrayEquals(intArrayOf(2, 10, 1), model(*base(-1f, -0.5f)).encode("abc"))
        assertArrayEquals(intArrayOf(10), model(*base(-0.5f, -1f)).encode("abc", frame = false))
        val t = model(*base(-1f, -2f))
        // space -> ▁ and merges with the next letter; user piece "\n" cut out first; é has no piece -> its bytes
        assertArrayEquals(intArrayOf(8, 11, 12, 13, 14, 3), t.encode("ab a\né\u0001", frame = false))
    }

    @Test fun matchesTheReferenceTokenizer() {
        val dir = File(System.getenv("ANULM_EMBED_DIR") ?: "C:/workspace/AnuLM/data/models/embeddinggemma")
        val f = File(dir, "tokenizer.model")
        assumeTrue("EmbeddingGemma tokenizer.model not on this PC", f.isFile)
        val tok = GemmaTokenizer.read(f.readBytes())
        val golden = javaClass.classLoader!!.getResourceAsStream("gemma_tok_golden.jsonl")!!.bufferedReader(Charsets.UTF_8).readLines()
        assertTrue(golden.size >= 8)
        for (l in golden.filter { it.isNotBlank() }) {
            val o = JSONObject(l)
            val want = o.getJSONArray("ids").let { a -> IntArray(a.length()) { a.getInt(it) } }
            assertArrayEquals(o.getString("text"), want, tok.encode(o.getString("text")))
        }
    }

    // ---- packs ----

    private val chunks = listOf(
        """{"id":"c1","chapter":"द्विघात समीकरण","topic":"मूल","lang":"hi","text":"द्विघात समीकरण के मूल सूत्र से निकलते हैं।","keys":"quadratic roots formula","src":"anulm_written"}""",
        """{"id":"c2","chapter":"समांतर श्रेढ़ी","topic":"n वाँ पद","lang":"hi","text":"समांतर श्रेढ़ी का n वाँ पद a + (n − 1)d होता है।","keys":"AP arithmetic progression term","src":"anulm_written"}""",
        """{"id":"c3","chapter":"प्रायिकता","topic":"परिभाषा","lang":"hi","text":"किसी घटना की प्रायिकता अनुकूल परिणाम बटा कुल परिणाम है।","keys":"probability event","src":"anulm_written"}""",
    ).joinToString("\n")

    /** Unit vectors e0, e1, e2 in 4 dims as float16 (1.0 = 0x3C00). */
    private fun vecs(rows: Int = 3): ByteArray = ByteArray(rows * 4 * 2).also { b -> for (r in 0 until rows) { b[(r * 4 + r % 4) * 2 + 1] = 0x3C } }

    private fun pack(version: Int, vectors: ByteArray?, count: Int = 3, sha: String = Embedder.MODEL_SHA256, tamper: Boolean = false): ByteArray {
        val files = linkedMapOf("chunks.jsonl" to chunks.toByteArray(), "questions.jsonl" to ByteArray(0))
        if (vectors != null) files["vectors.f16"] = vectors
        val man = JSONObject().put("pack_id", "class10_maths_hi").put("class", "10").put("subject", "maths").put("version", version)
            .put("files", JSONObject().apply { files.forEach { (n, b) -> put(n, JSONObject().put("sha256", StudyPack.sha256(b)).put("size", b.size)) } })
            .put("embedding", if (vectors == null) JSONObject.NULL else JSONObject().put("file", "vectors.f16").put("dtype", "float16")
                .put("dims", 4).put("count", count).put("model_sha256", JSONObject().put("onnx/model_q4.onnx", sha))
                .put("prompt_query", "task: search result | query: {query}").put("min_cosine", 0.4)
                .put("fusion", JSONObject().put("method", "rrf").put("k", 60).put("depth", 20)))
        val bos = ByteArrayOutputStream()
        ZipOutputStream(bos).use { z ->
            z.putNextEntry(ZipEntry("manifest.json")); z.write(man.toString().toByteArray()); z.closeEntry()
            files.forEach { (n, b) -> z.putNextEntry(ZipEntry(n)); z.write(if (tamper && n == "vectors.f16") b.copyOf().also { it[1] = 0x3B } else b); z.closeEntry() }
        }
        return bos.toByteArray()
    }

    private fun read(b: ByteArray) = StudyPack.read(ByteArrayInputStream(b))

    /** A 768-number query vector whose first 4 numbers point at [dir] (the rest is noise the cut drops). */
    private fun q768(vararg dir: Float) = FloatArray(768) { if (it < dir.size) dir[it] else 0.01f }

    @Test fun meaningFindsWhatKeywordsMiss() {
        val p = read(pack(2, vecs()))
        assertTrue(p.hasVectors())
        val q = "chance of getting a head"                                   // no word of chunk c3
        assertTrue(p.search(q).isEmpty())
        val h = p.searchHybrid(q, q768(0f, 0.1f, 0.99f, 0f))
        assertEquals("c3", h.first().chunk.id)
        assertTrue(h.first().cosine > 0.9)
        assertTrue(p.accept(h.first(), q))
        // an off-topic question: its vector matches nothing well, so no hit is accepted
        val off = p.searchHybrid("capital of india", q768(0.2f, 0.2f, 0.2f, 0.95f))
        assertFalse(off.any { p.accept(it, "capital of india") })
        // keywords and meaning agree: still first
        val both = p.searchHybrid("quadratic roots formula", q768(1f, 0f, 0f, 0f))
        assertEquals("c1", both.first().chunk.id)
        assertEquals(3, both.first().shared)
        assertTrue(p.accept(both.first(), "quadratic roots formula"))
    }

    @Test fun keywordOnlyWithoutVectorsOrModel() {
        val q = "quadratic roots formula"
        val v1 = read(pack(1, null))
        assertFalse(v1.hasVectors())
        assertEquals(v1.search(q).map { it.chunk.id }, v1.searchHybrid(q, q768(0f, 0f, 1f, 0f)).map { it.chunk.id })
        val v2 = read(pack(2, vecs()))
        assertEquals(v2.search(q).map { it.chunk.id }, v2.searchHybrid(q, null).map { it.chunk.id })
        assertTrue(v1.accept(v1.search(q).first(), q))
        // vectors from another model, or not one per chunk: pack still read, keyword search only
        assertFalse(read(pack(2, vecs(), sha = "00".repeat(32))).hasVectors())
        val short = read(pack(2, vecs(2), count = 2))
        assertFalse(short.hasVectors())
        assertEquals(3, short.chunks.size)
    }

    @Test fun changedVectorsAreRefused() {
        val e = runCatching { read(pack(2, vecs(), tamper = true)) }.exceptionOrNull()
        assertTrue(e?.message.orEmpty().contains("checksum"))
    }

    @Test fun newestVersionWins() {
        val v1 = read(pack(1, null)); val v2 = read(pack(2, vecs()))
        assertEquals("2", StudyPack.newest(listOf(v1, v2)).single().version)
        assertEquals("2", StudyPack.newest(listOf(v2, v1)).single().version)
        assertEquals(1, StudyPack.newest(listOf(v1, v1)).size)
    }

    /** The real v2 pack (data/packs, built by build_pack.py --vectors) ranks as the PC does (golden query vectors and
     *  top-3 from edtech/packs/vectors, EmbeddingGemma q4 on the PC). Skipped where the pack is not built. */
    @Test fun realPackMatchesThePc() {
        val f = File(System.getenv("ANULM_PACK_V2") ?: "../../../data/packs/class10_maths_hi_v2.pack")
        assumeTrue("class10_maths_hi_v2.pack not built", f.isFile)
        val p = f.inputStream().use { StudyPack.read(it) }
        assertTrue(p.hasVectors())
        assertEquals(102, p.chunks.size)
        assertEquals(256, p.embedding!!.dims)
        val golden = javaClass.classLoader!!.getResourceAsStream("pack_hybrid_golden.jsonl")!!.bufferedReader(Charsets.UTF_8).readLines()
        for (l in golden.filter { it.isNotBlank() }) {
            val o = JSONObject(l)
            val v = o.getJSONArray("vec").let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
            val h = p.searchHybrid(o.getString("q"), v)
            assertEquals(o.getString("q"), o.getJSONArray("top3").let { a -> (0 until a.length()).map { a.getString(it) } }, h.map { it.chunk.id })
            assertEquals(o.getDouble("cos0"), h.first().cosine, 2e-3)
        }
    }

    @Test fun cosineOfUnitRows() {
        val p = read(pack(2, vecs()))
        val q = q768(0.6f, 0.8f, 0f, 0f)
        val h = p.searchHybrid("x", q, k = 3)
        val n = sqrt(0.6 * 0.6 + 0.8 * 0.8 + 2 * 0.0)
        assertEquals("c2", h.first().chunk.id)
        assertTrue(abs(h.first().cosine - 0.8 / n) < 1e-3)
    }
}
