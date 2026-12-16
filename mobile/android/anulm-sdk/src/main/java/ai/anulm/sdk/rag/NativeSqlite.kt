package ai.anulm.sdk.rag

import java.io.File

/**
 * The SDK's own SQLite on the phone: libanulm_sqlite.so (SQLite 3.55.0 with FTS5, sqlite-vec v0.1.9 compiled
 * in; src/main/cpp). Android's system SQLite has neither FTS5 nor extension loading.
 * Serialized (SQLITE_OPEN_FULLMUTEX), and each call below is synchronized, so one connection may be shared.
 */
class NativeSqlite private constructor(private var db: Long) : SqlDb {

    override fun exec(sql: String) = synchronized(this) { nExec(handle(), sql.utf8()) }

    override fun execute(sql: String, args: List<Any?>) = synchronized(this) {
        withStatement(sql) { st -> bindAll(st, args); while (nStep(st) == ROW) { /* drain */ } }
    }

    override fun executeMany(sql: String, rows: Sequence<List<Any?>>) = synchronized(this) {
        withStatement(sql) { st ->
            for (r in rows) {
                bindAll(st, r)
                while (nStep(st) == ROW) { /* drain */ }
                nReset(st)
            }
        }
    }

    override fun <T> query(sql: String, args: List<Any?>, read: (SqlRow) -> T): List<T> = synchronized(this) {
        withStatement(sql) { st ->
            bindAll(st, args)
            val row = Row(st)
            val out = ArrayList<T>()
            while (nStep(st) == ROW) out += read(row)
            out
        }
    }

    override fun close() = synchronized(this) { if (db != 0L) { nClose(db); db = 0L } }

    private fun handle(): Long = db.takeIf { it != 0L } ?: throw SqlException("database is closed")

    private inline fun <T> withStatement(sql: String, block: (Long) -> T): T {
        val st = nPrepare(handle(), sql.utf8())
        try { return block(st) } finally { nFinalize(st) }
    }

    private fun bindAll(st: Long, args: List<Any?>) {
        args.forEachIndexed { k, a ->
            val i = k + 1
            when (a) {
                null -> nBindNull(st, i)
                is String -> nBindText(st, i, a.utf8())
                is Int -> nBindLong(st, i, a.toLong())
                is Long -> nBindLong(st, i, a)
                is Double -> nBindDouble(st, i, a)
                is Float -> nBindDouble(st, i, a.toDouble())
                is Boolean -> nBindLong(st, i, if (a) 1 else 0)
                is ByteArray -> nBindBlob(st, i, a)
                else -> throw IllegalArgumentException("cannot bind ${a.javaClass.name}")
            }
        }
    }

    private class Row(private val st: Long) : SqlRow {
        override fun isNull(i: Int) = nColumnType(st, i) == NULL_TYPE
        override fun long(i: Int) = nColumnLong(st, i)
        override fun double(i: Int) = nColumnDouble(st, i)
        override fun string(i: Int) = nColumnBytes(st, i)?.let { String(it, Charsets.UTF_8) }
        override fun blob(i: Int) = nColumnBytes(st, i)
    }

    companion object {
        private const val ROW = 100
        private const val NULL_TYPE = 5

        @Volatile private var loaded = false

        /** Loads libanulm_sqlite.so; false (with the reason in [loadError]) when it is not in this build. */
        fun available(): Boolean {
            if (loaded) return true
            return try { System.loadLibrary("anulm_sqlite"); loaded = true; true }
            catch (e: Throwable) { loadError = e.toString(); false }
        }
        @Volatile var loadError: String? = null
            private set

        /** Opens (or creates) the database at [file]; sqlite-vec is registered on the connection. */
        fun open(file: File, readOnly: Boolean = false): NativeSqlite {
            check(available()) { "libanulm_sqlite.so did not load: $loadError" }
            return NativeSqlite(nOpen(file.path.utf8(), readOnly))
        }

        private fun String.utf8() = toByteArray(Charsets.UTF_8)

        @JvmStatic private external fun nOpen(path: ByteArray, readOnly: Boolean): Long
        @JvmStatic private external fun nClose(db: Long)
        @JvmStatic private external fun nExec(db: Long, sql: ByteArray)
        @JvmStatic private external fun nPrepare(db: Long, sql: ByteArray): Long
        @JvmStatic private external fun nBindNull(st: Long, i: Int)
        @JvmStatic private external fun nBindLong(st: Long, i: Int, v: Long)
        @JvmStatic private external fun nBindDouble(st: Long, i: Int, v: Double)
        @JvmStatic private external fun nBindText(st: Long, i: Int, v: ByteArray)
        @JvmStatic private external fun nBindBlob(st: Long, i: Int, v: ByteArray)
        @JvmStatic private external fun nStep(st: Long): Int
        @JvmStatic private external fun nColumnCount(st: Long): Int
        @JvmStatic private external fun nColumnType(st: Long, i: Int): Int
        @JvmStatic private external fun nColumnLong(st: Long, i: Int): Long
        @JvmStatic private external fun nColumnDouble(st: Long, i: Int): Double
        @JvmStatic private external fun nColumnBytes(st: Long, i: Int): ByteArray?
        @JvmStatic private external fun nReset(st: Long)
        @JvmStatic private external fun nFinalize(st: Long)
    }
}
