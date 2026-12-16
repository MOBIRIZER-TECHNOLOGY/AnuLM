package ai.anulm.sdk.rag

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

/**
 * Pack embeddings made ahead of time: the manifest pins the model, a store shipped in the pack is copied instead
 * of built (and only when it fits the pack), and the start-up drift check. JDBC + sqlite-vec as in PackStoreJdbcTest.
 */
class PrebuiltStoreTest {
    private val packFile = File("../app/src/main/assets/packs/class10_maths_hi_v2.pack")
    private val vec0: String? = (System.getenv("ANULM_SQLITE_VEC")
        ?: "C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/Lib/site-packages/sqlite_vec/vec0")
        .takeIf { p -> listOf(".dll", ".so", ".dylib").any { File(p + it).isFile } }
    private lateinit var tmp: File
    private val opener: (File) -> SqlDb = { f -> JdbcSqlDb.open(f, vec0!!) }

    @Before fun setUp() {
        assumeTrue("pack or vec0 missing", packFile.isFile && vec0 != null)
        tmp = File.createTempFile("prebuilt", "").also { it.delete(); it.mkdirs() }
    }

    @After fun tearDown() { if (::tmp.isInitialized) tmp.deleteRecursively() }

    // ---- zip helpers: rewrite a pack's files and manifest
    private fun unzip(b: ByteArray): LinkedHashMap<String, ByteArray> {
        val m = LinkedHashMap<String, ByteArray>()
        ZipInputStream(ByteArrayInputStream(b)).use { z -> while (true) { val e = z.nextEntry ?: break; m[e.name] = z.readBytes() } }
        return m
    }
    private fun zip(files: Map<String, ByteArray>): ByteArray {
        val bo = ByteArrayOutputStream()
        ZipOutputStream(bo).use { z -> for ((k, v) in files) { z.putNextEntry(ZipEntry(k)); z.write(v); z.closeEntry() } }
        return bo.toByteArray()
    }
    private fun withManifest(b: ByteArray, extra: Map<String, ByteArray> = emptyMap(), edit: (JSONObject) -> Unit): ByteArray {
        val f = unzip(b)
        val man = JSONObject(String(f.getValue("manifest.json"), Charsets.UTF_8))
        for ((k, v) in extra) { f[k] = v; man.getJSONObject("files").put(k, JSONObject().put("sha256", Pack.sha256(v)).put("size", v.size)) }
        edit(man)
        f["manifest.json"] = man.toString().toByteArray()
        return zip(f)
    }
    /** The pack with a store built here (as the PC does) shipped inside it. */
    private fun packWithStore(edit: (SqlDb) -> Unit = {}): ByteArray {
        val bytes = packFile.readBytes()
        val f = File(tmp, "pc_store.sqlite").also { it.delete() }
        opener(f).use { db -> PackStore.build(db, Pack.read(bytes), "pc"); edit(db) }
        return withManifest(bytes, mapOf("store.sqlite" to f.readBytes())) { m ->
            m.put("store", JSONObject().put("file", "store.sqlite").put("schema", PackStore.SCHEMA_VERSION).put("text_norm", TextNorm.VERSION))
        }
    }

    @Test fun manifestPinsTheModelAndStoreMetaKeepsIt() {
        val p = Pack.read(packFile.readBytes())
        assertNull(p.vectorNote)
        assertEquals("ad1dfee81a70f7944b9b9d1cc6e48075b832881cf33fab2f2b248be78f3f0043", p.embedding!!.modelSha256)
        assertEquals("title: {chapter}: {topic} | text: {text}", p.embedding!!.promptDoc)
        assertTrue(p.embedding!!.model.startsWith("onnx-community/embeddinggemma-300m-ONNX"))
        assertTrue(p.sources.matches(Regex("chunks\\.jsonl:[0-9a-f]{64} vectors\\.f16:[0-9a-f]{64}")))
        val o = PackStores.open(tmp, packFile.readBytes(), null, usePrebuilt = true, opener = opener)
        o.store.use { s ->
            assertEquals(PackStores.Source.BUILT, o.source)
            assertEquals(p.sources, s.info.sources)
            assertEquals(p.embedding!!.promptDoc, s.info.promptDoc)
            assertEquals(PackStore.TOKENIZE, PackStore.readMeta(s.db)["tokenize"])
        }
    }

    @Test fun unpinnedOrBrokenVectorsAreNotUsedAndSaySo() {
        val noSha = withManifest(packFile.readBytes()) { it.getJSONObject("embedding").remove("model_sha256") }
        val p = Pack.read(noSha)
        assertNull(p.vectors); assertNull(p.embedding)
        assertTrue(p.vectorNote!!.contains("not pinned"))
        val o = PackStores.open(tmp, noSha, null, usePrebuilt = true, opener = opener)
        o.store.use { s -> assertFalse(s.info.hasVectors); assertTrue(o.note!!.contains("not pinned")) }
        // a vector that is not of length 1
        val v = PackStoreJdbcTestHelpers.f16(FloatArray(102 * 256) { if (it % 256 == 0) 0.5f else 0f })
        val bad = withManifest(packFile.readBytes(), mapOf("vectors.f16" to v)) {}
        assertTrue(Pack.read(bad).vectorNote!!.contains("length 0.500"))
    }

    @Test fun embedderOfAnotherModelIsFlaggedAtOpen() {
        val o = PackStores.open(tmp, packFile.readBytes(), "0".repeat(64), usePrebuilt = true, opener = opener)
        o.store.use { assertTrue(o.note!!.contains("word search only")) }
        val ok = PackStores.open(tmp, packFile.readBytes(), "AD1DFEE81A70F7944B9B9D1CC6E48075B832881CF33FAB2F2B248BE78F3F0043", true, opener)
        ok.store.use { assertEquals(PackStores.Source.EXISTING, ok.source); assertNull(ok.note) }
    }

    @Test fun shippedStoreIsCopiedNotBuilt() {
        val bytes = packWithStore()
        val p = Pack.read(bytes)
        assertNotNull(p.prebuilt)
        val o = PackStores.open(tmp, bytes, null, usePrebuilt = true, opener = opener)
        o.store.use { s ->
            assertEquals(PackStores.Source.PREBUILT, o.source)
            assertTrue(o.built)
            assertEquals(Pack.sha256(bytes), s.info.packSha256)          // set to this pack's on the phone
            assertEquals("pc+prebuilt", s.info.builtBy)
            assertEquals(102, s.info.chunks)
            assertEquals(12, s.search("गोले का आयतन", SearchMode.KEYWORD).hits.first().chapterNo)
        }
        // opened again: the existing store
        val again = PackStores.open(tmp, bytes, null, usePrebuilt = true, opener = opener)
        again.store.use { assertEquals(PackStores.Source.EXISTING, again.source) }
        // the same rows as a store built on the phone, apart from pack_sha256 and built_by
        val built = PackStores.open(File(tmp, "b"), bytes, null, usePrebuilt = false, opener = opener)
        built.store.use { b ->
            assertEquals(PackStores.Source.BUILT, built.source)
            opener(again.file).use { a ->
                fun rows(db: SqlDb) = db.query("SELECT c.id, c.text, f.words, f.keys FROM chunks c JOIN chunks_fts f ON f.rowid = c.rowid ORDER BY c.rowid") {
                    listOf(it.string(0), it.string(1), it.string(2), it.string(3)) }
                assertEquals(rows(b.db), rows(a))
                assertEquals(PackStore.readMeta(b.db) - "built_by", PackStore.readMeta(a) - "built_by")
            }
        }
    }

    @Test fun shippedStoreThatDoesNotFitThePackIsRebuilt() {
        // its meta says other chunks: not taken
        val bytes = packWithStore { db -> db.execute("UPDATE meta SET value = ? WHERE key = 'sources'", listOf("chunks.jsonl:00")) }
        val o = PackStores.open(tmp, bytes, null, usePrebuilt = true, opener = opener)
        o.store.use { s -> assertEquals(PackStores.Source.BUILT, o.source); assertEquals("anulm-sdk", s.info.builtBy) }
        // another schema in the manifest: not even opened
        val old = withManifest(packWithStore()) { it.getJSONObject("store").put("schema", 1) }
        val o2 = PackStores.open(File(tmp, "x"), old, null, usePrebuilt = true, opener = opener)
        o2.store.use { assertEquals(PackStores.Source.BUILT, o2.source) }
    }

    @Test fun oldSchemaStoreIsRebuilt() {
        val bytes = packFile.readBytes()
        val f = File(tmp, Pack.sha256(bytes) + ".sqlite")
        opener(f).use { db -> PackStore.build(db, Pack.read(bytes)); db.execute("UPDATE meta SET value = '1' WHERE key = 'schema'") }
        val o = PackStores.open(tmp, bytes, null, usePrebuilt = true, opener = opener)
        o.store.use { s -> assertEquals(PackStores.Source.BUILT, o.source); assertEquals(2, s.info.schema) }
    }

    @Test fun driftCheckComparesPhoneEmbeddingsWithPackVectors() {
        val pack = Pack.read(packFile.readBytes())
        val o = PackStores.open(tmp, packFile.readBytes(), null, usePrebuilt = true, opener = opener)
        o.store.use { s ->
            val byDoc = pack.chunks.withIndex().associate { (i, c) ->
                EmbedDrift.docText(s.info.promptDoc, c.chapter, c.topic, c.text) to pack.vectors!!.copyOfRange(i * 256, (i + 1) * 256) }
            val seen = ArrayList<String>()
            val same = object : QueryEmbedder {
                override val modelSha256 = s.info.modelSha256
                override fun embed(text: String): FloatArray { seen += text; return byDoc.getValue(text) + FloatArray(512) { 0.01f } }
            }
            val r = EmbedDrift.check(s, same)
            assertTrue(r.summary, r.ok)
            assertEquals(5, r.samples.size)
            assertEquals(1.0, r.minCosine, 1e-3)
            assertTrue(seen[0].startsWith("title: ${pack.chunks[0].chapter}: ${pack.chunks[0].topic} | text: "))
            assertEquals(pack.chunks.last().id, r.samples.last().id)
            // an embedder that drifted (here: noise added)
            val rnd = java.util.Random(1)
            val drifted = object : QueryEmbedder {
                override val modelSha256 = s.info.modelSha256
                override fun embed(text: String) = byDoc.getValue(text).map { it + rnd.nextGaussian().toFloat() * 0.02f }.toFloatArray()
            }
            val d = EmbedDrift.check(s, drifted)
            assertFalse(d.ok); assertTrue(d.minCosine < 0.98); assertTrue(d.summary.contains("below"))
            // another model: not run
            val other = object : QueryEmbedder { override val modelSha256 = "x"; override fun embed(text: String) = FloatArray(768) }
            assertFalse(EmbedDrift.check(s, other).ok)
            assertTrue(EmbedDrift.check(s, other).summary.contains("not run"))
        }
    }

    @Test fun docTextIsEmbedPysPrompt() {
        val p = "title: {chapter}: {topic} | text: {text}"
        assertEquals("title: A: B | text: t", EmbedDrift.docText(p, "A", "B", "t"))
        assertEquals("title: A | text: t", EmbedDrift.docText(p, "A", "", "t"))
        assertEquals("title: none | text: t", EmbedDrift.docText(p, "", "", "t"))
    }
}

object PackStoreJdbcTestHelpers {
    /** float -> IEEE half, little-endian, for 0 and 0.5 only (the test's values). */
    fun f16(v: FloatArray): ByteArray {
        val b = ByteArray(v.size * 2)
        for ((i, x) in v.withIndex()) {
            val h = when (x) { 0f -> 0; 0.5f -> 0x3800; else -> error("test helper: $x") }
            b[2 * i] = (h and 0xFF).toByte(); b[2 * i + 1] = ((h shr 8) and 0xFF).toByte()
        }
        return b
    }
}
