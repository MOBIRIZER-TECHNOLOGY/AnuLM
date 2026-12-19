package ai.anulm.sdk.rag

import ai.anulm.sdk.AnuLog
import android.content.Context
import java.io.File

/**
 * Opens a pack's store on the phone: `noBackupFilesDir/anulm_rag/<pack sha256>.sqlite` (not backed up: it is
 * made again from the pack). The name is the pack's sha256, so the same pack gives the same store and a changed
 * pack a new one. Call off the main thread.
 *
 * The phone never embeds a chunk: the chunk vectors come with the pack (vectors.f16, made on the PC), and only
 * the student's question is embedded at search time. When the store is not there yet it is made in one of two
 * ways, both writing `<name>.part` and renaming it only when complete (a crash leaves nothing half-made):
 *  - [Source.PREBUILT]: the pack ships the store the PC built (manifest `store`, pack_store.py embed-store).
 *    It is copied and used when it is this SDK's schema and word rule and its meta rows equal the ones this
 *    pack would give ([PackStore.meta]: same chunks and vectors files, same settings); only pack_sha256 and
 *    built_by are then set. Anything else falls back to building.
 *  - [Source.BUILT]: built from chunks.jsonl + vectors.f16 ([PackStore.build]).
 * An existing store of another schema or word rule ([TextNorm.VERSION]) is deleted and made again.
 *
 *     val (store, built, ms) = PackStores.open(context, context.assets.open("packs/class10_maths_hi_v2.pack").readBytes())
 *     val r = store.search("AP ka 10th term kaise nikale", SearchMode.HYBRID, Filter(classNo = 10), embedder)
 */
object PackStores {
    enum class Source { EXISTING, PREBUILT, BUILT }

    /**
     * [built]: the store was made now ([source] PREBUILT or BUILT); [buildMs] the time that took. [note] says
     * why the vectors are not usable (pack problem, or [open]'s embedderSha256 is another model), else null.
     */
    class Opened(val store: PackStore, val built: Boolean, val buildMs: Double, val file: File,
                 val source: Source = if (built) Source.BUILT else Source.EXISTING, val note: String? = null) {
        operator fun component1() = store
        operator fun component2() = built
        operator fun component3() = buildMs
    }

    fun dir(context: Context): File = File(context.noBackupFilesDir, "anulm_rag")

    /** The store for [packBytes] (a .pack zip), made now if it is not there or is from another schema. */
    @Synchronized
    fun open(context: Context, packBytes: ByteArray, embedderSha256: String? = null): Opened =
        open(dir(context), packBytes, embedderSha256)

    @Synchronized
    fun open(dir: File, packBytes: ByteArray, embedderSha256: String? = null): Opened =
        open(dir, packBytes, embedderSha256, usePrebuilt = true) { f -> NativeSqlite.open(f) }

    /**
     * The same with another SQLite ([opener]; JVM tests use JDBC). [usePrebuilt] false ignores a shipped store
     * (to time a build). [embedderSha256]: the phone's embedder model, to flag a pack whose vectors are from
     * another model in [Opened.note] (search then refuses its query vectors and uses words).
     */
    fun open(dir: File, packBytes: ByteArray, embedderSha256: String?, usePrebuilt: Boolean, opener: (File) -> SqlDb): Opened {
        dir.mkdirs()
        val sha = Pack.sha256(packBytes)
        val f = File(dir, "$sha.sqlite")
        if (f.isFile) {
            val ok = runCatching {
                val db = opener(f)
                try {
                    val s = PackStore(db)
                    if (s.info.schema == PackStore.SCHEMA_VERSION && s.info.packSha256 == sha && s.info.textNorm == TextNorm.VERSION)
                        return Opened(s, false, 0.0, f, Source.EXISTING, note(s.info, null, embedderSha256))
                            .also { AnuLog.i(AnuLog.RAG, "pack ${sha.take(12)} opened (existing)" + (it.note?.let { n -> "; $n" } ?: "")) }
                } catch (e: Exception) { db.close(); throw e }
                db.close()
            }
            if (ok.isFailure || f.isFile) f.delete()
        }
        val t0 = System.nanoTime()
        val pack = Pack.read(packBytes)
        val part = File(dir, "$sha.sqlite.part")
        part.delete()
        var source = Source.BUILT
        val pre = pack.prebuilt
        if (usePrebuilt && pre != null && pre.schema == PackStore.SCHEMA_VERSION && pre.textNorm == TextNorm.VERSION) {
            val used = runCatching {
                part.writeBytes(pre.bytes)
                opener(part).use { db -> adopt(db, pack) }
            }.getOrDefault(false)
            if (used) source = Source.PREBUILT else part.delete()
        }
        if (source == Source.BUILT) {
            opener(part).use { db ->
                runCatching { db.exec("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF") }   // speed only
                PackStore.build(db, pack, "anulm-sdk")
            }
        }
        check(part.renameTo(f)) { "could not rename ${part.name}" }
        val ms = (System.nanoTime() - t0) / 1e6
        val s = PackStore(opener(f))
        return Opened(s, true, ms, f, source, note(s.info, pack.vectorNote, embedderSha256))
            .also { AnuLog.i(AnuLog.RAG, "pack ${sha.take(12)} ${source.name.lowercase()} in ${ms.toLong()} ms" + (it.note?.let { n -> "; $n" } ?: "")) }
    }

    /**
     * Takes a store built elsewhere for [pack]: true when its meta rows are the ones [PackStore.meta] gives for
     * this pack (apart from pack_sha256 and built_by, which are set now) and its tables are all there.
     */
    fun adopt(db: SqlDb, pack: Pack): Boolean {
        val want = PackStore.meta(pack, "")
        val have = PackStore.readMeta(db)
        val skip = setOf("pack_sha256", "built_by")
        if (want.keys != have.keys || want.any { (k, v) -> k !in skip && have[k] != v }) return false
        val tables = db.query("SELECT name FROM sqlite_master WHERE type = 'table'") { it.string(0) }.toSet()
        val need = listOf("meta", "chunks", "chunks_fts") + (if (want["dims"] != "0") listOf("chunks_vec") else emptyList())
        if (!tables.containsAll(need)) return false
        val n = db.query("SELECT count(*) FROM chunks") { it.long(0) }.single()
        if (n != pack.chunks.size.toLong()) return false
        db.transaction {
            db.execute("UPDATE meta SET value = ? WHERE key = 'pack_sha256'", listOf(pack.sha256))
            db.execute("UPDATE meta SET value = ? WHERE key = 'built_by'", listOf((have["built_by"] ?: "pc") + "+prebuilt"))
        }
        return true
    }

    private fun note(info: PackStore.Info, packNote: String?, embedderSha256: String?): String? = when {
        packNote != null -> packNote
        !info.hasVectors -> null
        embedderSha256 != null && !embedderSha256.equals(info.modelSha256, ignoreCase = true) ->
            "the pack's vectors are from model ${info.modelSha256.take(12)}, the phone's embedder is ${embedderSha256.take(12)}: word search only"
        else -> null
    }

    /** Deletes stores of packs that are no longer in [keepSha256] (e.g. after a pack update). */
    fun prune(context: Context, keepSha256: Set<String>) {
        dir(context).listFiles()?.filter { it.name.substringBefore('.') !in keepSha256 }?.forEach { it.delete() }
    }
}
