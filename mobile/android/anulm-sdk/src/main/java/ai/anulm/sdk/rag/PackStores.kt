package ai.anulm.sdk.rag

import android.content.Context
import java.io.File

/**
 * Opens a pack's store on the phone, building it on first use: `noBackupFilesDir/anulm_rag/<pack sha256>.sqlite`
 * (not backed up: it is rebuilt from the pack). The name is the pack's sha256, so the same pack gives the same
 * store and a changed pack a new one. The build writes `<name>.part` and renames it only when complete, so a
 * crash mid-build leaves nothing half-made. Call off the main thread (a build of 102 chunks takes well under a
 * second; reading an existing store a few ms).
 *
 *     val (store, built, ms) = PackStores.open(context, context.assets.open("packs/class10_maths_hi_v2.pack").readBytes())
 *     val r = store.search("AP ka 10th term kaise nikale", SearchMode.HYBRID, Filter(classNo = 10), embedder)
 */
object PackStores {
    class Opened(val store: PackStore, val built: Boolean, val buildMs: Double, val file: File) {
        operator fun component1() = store
        operator fun component2() = built
        operator fun component3() = buildMs
    }

    fun dir(context: Context): File = File(context.noBackupFilesDir, "anulm_rag")

    /** The store for [packBytes] (a .pack zip), built now if it is not there or is from another schema. */
    @Synchronized
    fun open(context: Context, packBytes: ByteArray): Opened = open(dir(context), packBytes)

    @Synchronized
    fun open(dir: File, packBytes: ByteArray): Opened {
        dir.mkdirs()
        val sha = Pack.sha256(packBytes)
        val f = File(dir, "$sha.sqlite")
        if (f.isFile) {
            val ok = runCatching {
                val db = NativeSqlite.open(f)
                try {
                    val s = PackStore(db)
                    if (s.info.schema == PackStore.SCHEMA_VERSION && s.info.packSha256 == sha && s.info.textNorm == TextNorm.VERSION)
                        return Opened(s, false, 0.0, f)
                } catch (e: Exception) { db.close(); throw e }
                db.close()
            }
            if (ok.isFailure || f.isFile) f.delete()
        }
        val t0 = System.nanoTime()
        val pack = Pack.read(packBytes)
        val part = File(dir, "$sha.sqlite.part")
        part.delete()
        NativeSqlite.open(part).use { db ->
            db.exec("PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF")
            PackStore.build(db, pack, "anulm-sdk")
        }
        check(part.renameTo(f)) { "could not rename ${part.name}" }
        val ms = (System.nanoTime() - t0) / 1e6
        return Opened(PackStore(NativeSqlite.open(f)), true, ms, f)
    }

    /** Deletes stores of packs that are no longer in [keepSha256] (e.g. after a pack update). */
    fun prune(context: Context, keepSha256: Set<String>) {
        dir(context).listFiles()?.filter { it.name.substringBefore('.') !in keepSha256 }?.forEach { it.delete() }
    }
}
