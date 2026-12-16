package ai.anulm.sdk.rag

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.sqlite.SQLiteConfig
import java.io.File
import java.sql.Connection

/**
 * The store's SQL (the same [PackStore] code the phone runs) against the real class 10 pack, through JDBC:
 * sqlite-jdbc has FTS5 built in, and sqlite-vec is loaded from the PyPI wheel's vec0.dll (sqlite-vec==0.1.9,
 * `pip install sqlite-vec`; or set ANULM_SQLITE_VEC to the library without its extension).
 * Skipped when either file is missing. On the phone the same code runs on libanulm_sqlite.so (DevRagBench).
 */
class PackStoreJdbcTest {
    private val packFile = File("../app/src/main/assets/packs/class10_maths_hi_v2.pack")
    private val vec0: String? = (System.getenv("ANULM_SQLITE_VEC")
        ?: "C:/Users/mobirizer/AppData/Local/Python/pythoncore-3.14-64/Lib/site-packages/sqlite_vec/vec0")
        .takeIf { p -> listOf(".dll", ".so", ".dylib").any { File(p + it).isFile } }
    private lateinit var tmp: File
    private lateinit var store: PackStore
    private lateinit var pack: Pack

    @Before fun setUp() {
        assumeTrue("pack or vec0 missing", packFile.isFile && vec0 != null)
        tmp = File.createTempFile("packstore", ".sqlite").also { it.delete() }
        pack = Pack.read(packFile.readBytes())
        val db = JdbcSqlDb.open(tmp, vec0!!)
        PackStore.build(db, pack, "jvm-test")
        store = PackStore(db)
    }

    @After fun tearDown() {
        if (::store.isInitialized) store.close()
        if (::tmp.isInitialized) tmp.delete()
    }

    private fun vecOf(i: Int): FloatArray = pack.vectors!!.copyOfRange(i * 256, (i + 1) * 256)

    @Test fun buildsAllThreeTablesJoinedById() {
        val i = store.info
        assertEquals(2, i.schema); assertEquals("class10_maths_hi", i.packId); assertEquals(102, i.chunks)
        assertEquals(10, i.classNo); assertEquals("maths", i.subject); assertEquals(256, i.dims)
        assertEquals(0.4, i.minCosine, 0.0); assertEquals(60, i.rrfK); assertEquals(20, i.depth)
        assertEquals("task: search result | query: {query}", i.promptQuery)
        assertEquals(pack.sha256, i.packSha256)
        fun count(sql: String) = store.db.query(sql) { it.long(0) }.single()
        assertEquals(102L, count("SELECT count(*) FROM chunks"))
        assertEquals(102L, count("SELECT count(*) FROM chunks_fts"))
        assertEquals(102L, count("SELECT count(*) FROM chunks_vec"))
        assertEquals(102L, count("SELECT count(*) FROM chunks c JOIN chunks_fts f ON f.rowid = c.rowid AND f.id = c.id"))
        assertEquals(102L, count("SELECT count(*) FROM chunks c JOIN chunks_vec v ON v.id = c.id"))
        // the stored vector is the pack's (float16 -> float32)
        val first = store.db.query("SELECT embedding FROM chunks_vec WHERE id = ?", listOf(pack.chunks[0].id)) { Rules.fromF32Blob(it.blob(0)!!) }.single()
        assertTrue(first.contentEquals(vecOf(0)))
        // ANULM_STORE_OUT=<file>: keep this store, to compare with the PC builder (pack_store.py compare).
        System.getenv("ANULM_STORE_OUT")?.let { tmp.copyTo(File(it), overwrite = true) }
    }

    @Test fun keywordSearchFindsTheChapter() {
        val r = store.search("गोले का आयतन", SearchMode.KEYWORD)
        assertEquals(SearchMode.KEYWORD, r.used)
        assertFalse(r.fellBack)
        assertEquals(12, r.hits.first().chapterNo)
        assertTrue(r.hits.first().cosine.isNaN())
        assertTrue(r.hits.first().accepted)                       // both words (गल, आयतन) are in it
    }

    @Test fun vectorSearchOfAChunksOwnVectorFindsIt() {
        val r = store.search("x", SearchMode.VECTOR, queryVector = vecOf(40))
        assertEquals(SearchMode.VECTOR, r.used)
        assertEquals(pack.chunks[40].id, r.hits.first().id)
        assertEquals(1.0, r.hits.first().cosine, 1e-3)
        assertTrue(r.hits.first().accepted)
        assertEquals(1, r.hits.first().vectorRank)
    }

    @Test fun hybridFusesBothListsAndReportsCosineForEveryHit() {
        val c = pack.chunks[40]
        val r = store.search(c.topic, SearchMode.HYBRID, queryVector = vecOf(40))
        assertEquals(SearchMode.HYBRID, r.used)
        assertEquals(c.id, r.hits.first().id)
        assertTrue(r.hits.all { !it.cosine.isNaN() })
        assertTrue(r.hits.first().keywordRank != null && r.hits.first().vectorRank != null)
    }

    @Test fun filterAppliesToBothLists() {
        val ch = pack.chunks[40].chapter
        val other = pack.chunks.first { it.chapter != ch }.chapter
        val r = store.search(pack.chunks[40].topic, SearchMode.HYBRID, Filter(classNo = 10, chapter = other),
            queryVector = vecOf(40), options = SearchOptions(k = 10))
        assertTrue(r.hits.isNotEmpty())
        assertTrue(r.hits.all { it.chapter == other })
        assertTrue(store.search("गोले का आयतन", SearchMode.KEYWORD, Filter(classNo = 9)).hits.isEmpty())
        assertTrue(store.search("x", SearchMode.VECTOR, Filter(subject = "science"), queryVector = vecOf(1)).hits.isEmpty())
    }

    @Test fun missingOrFailingEmbedderFallsBackToWordsAndSaysSo() {
        val none = store.search("गोले का आयतन", SearchMode.HYBRID)
        assertEquals(SearchMode.KEYWORD, none.used)
        assertTrue(none.fellBack)
        assertTrue(none.note!!.contains("no embedder"))
        assertEquals(12, none.hits.first().chapterNo)

        val broken = object : QueryEmbedder {
            override val modelSha256 = store.info.modelSha256
            override fun embed(text: String): FloatArray = throw IllegalStateException("out of memory")
        }
        val b = store.search("गोले का आयतन", SearchMode.VECTOR, embedder = broken)
        assertEquals(SearchMode.KEYWORD, b.used)
        assertTrue(b.note!!.contains("embedder failed: out of memory"))

        val other = object : QueryEmbedder {
            override val modelSha256 = "0".repeat(64)
            override fun embed(text: String) = vecOf(0)
        }
        assertTrue(store.search("गोले का आयतन", embedder = other).note!!.contains("another model"))
    }

    @Test fun embedderGetsThePacksQueryPrompt() {
        var seen = ""
        val e = object : QueryEmbedder {
            override val modelSha256 = store.info.modelSha256
            override fun embed(text: String): FloatArray { seen = text; return vecOf(5) + FloatArray(512) }   // 768 long
        }
        val r = store.search("गोले का आयतन", embedder = e)
        assertEquals("task: search result | query: गोले का आयतन", seen)
        assertEquals(SearchMode.HYBRID, r.used)
    }

    @Test fun minSharedTwoIsTheAppsKeywordRule() {
        val q = "AP ka 10th term kaise nikale"
        val one = store.search(q, SearchMode.KEYWORD, options = SearchOptions(k = 50, minShared = 1))
        val two = store.search(q, SearchMode.KEYWORD, options = SearchOptions(k = 50, minShared = 2))
        assertTrue(two.hits.all { it.shared >= 2 })
        assertTrue(one.hits.size >= two.hits.size)
    }
}

/** [SqlDb] over a JDBC SQLite connection (tests only). */
class JdbcSqlDb(private val c: Connection) : SqlDb {
    override fun exec(sql: String) { c.createStatement().use { it.executeUpdate(sql) } }
    override fun execute(sql: String, args: List<Any?>) { c.prepareStatement(sql).use { st -> bind(st, args); st.execute() } }
    override fun executeMany(sql: String, rows: Sequence<List<Any?>>) {
        c.prepareStatement(sql).use { st -> for (r in rows) { bind(st, r); st.execute() } }
    }
    override fun <T> query(sql: String, args: List<Any?>, read: (SqlRow) -> T): List<T> =
        c.prepareStatement(sql).use { st ->
            bind(st, args)
            st.executeQuery().use { rs ->
                val row = object : SqlRow {
                    override fun isNull(i: Int) = rs.getObject(i + 1) == null
                    override fun long(i: Int) = rs.getLong(i + 1)
                    override fun double(i: Int) = rs.getDouble(i + 1)
                    override fun string(i: Int): String? = rs.getString(i + 1)
                    override fun blob(i: Int): ByteArray? = rs.getBytes(i + 1)
                }
                val out = ArrayList<T>()
                while (rs.next()) out += read(row)
                out
            }
        }
    override fun close() = c.close()

    private fun bind(st: java.sql.PreparedStatement, args: List<Any?>) = args.forEachIndexed { k, a ->
        when (a) {
            null -> st.setObject(k + 1, null)
            is String -> st.setString(k + 1, a)
            is Int -> st.setLong(k + 1, a.toLong())
            is Long -> st.setLong(k + 1, a)
            is Double -> st.setDouble(k + 1, a)
            is Float -> st.setDouble(k + 1, a.toDouble())
            is ByteArray -> st.setBytes(k + 1, a)
            else -> error("cannot bind $a")
        }
    }

    companion object {
        fun open(file: File, vec0: String): JdbcSqlDb {
            val c = SQLiteConfig().apply { enableLoadExtension(true) }.createConnection("jdbc:sqlite:" + file.path)
            c.createStatement().use { it.execute("SELECT load_extension('${vec0.replace("'", "''")}')") }
            return JdbcSqlDb(c)
        }
    }
}
