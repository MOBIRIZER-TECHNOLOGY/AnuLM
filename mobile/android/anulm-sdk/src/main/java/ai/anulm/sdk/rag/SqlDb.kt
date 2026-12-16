package ai.anulm.sdk.rag

/**
 * The little of SQL the pack store needs, so the same store code runs on the phone ([NativeSqlite]:
 * our SQLite with FTS5 and sqlite-vec) and in JVM tests (a JDBC connection with sqlite-vec loaded).
 * Arguments are String, Int, Long, Double, Float, ByteArray (a blob) or null.
 */
interface SqlDb : AutoCloseable {
    /** One or more statements without arguments (DDL, PRAGMA). */
    fun exec(sql: String)

    /** One statement with [args]; no rows expected. */
    fun execute(sql: String, args: List<Any?> = emptyList())

    /** The same statement once per argument list, prepared once (bulk insert). */
    fun executeMany(sql: String, rows: Sequence<List<Any?>>)

    /** Rows of a query, each read by [read] while the cursor is on it. */
    fun <T> query(sql: String, args: List<Any?> = emptyList(), read: (SqlRow) -> T): List<T>

    /** [block] inside BEGIN / COMMIT; ROLLBACK when it throws. */
    fun <T> transaction(block: () -> T): T {
        exec("BEGIN")
        return try { block().also { exec("COMMIT") } } catch (e: Throwable) { runCatching { exec("ROLLBACK") }; throw e }
    }
}

/** One result row; columns from 0. */
interface SqlRow {
    fun isNull(i: Int): Boolean
    fun long(i: Int): Long
    fun double(i: Int): Double
    fun string(i: Int): String?
    fun blob(i: Int): ByteArray?
    fun int(i: Int): Int = long(i).toInt()
}

class SqlException(message: String) : RuntimeException(message)
