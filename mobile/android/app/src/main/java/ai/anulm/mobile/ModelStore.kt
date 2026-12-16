package ai.anulm.mobile

import ai.anulm.sdk.ModelDownloader
import ai.anulm.sdk.ModelManifest
import android.content.Context
import android.os.StatFs
import java.io.File

/**
 * Where the model file is, in order:
 *  1. the app's external files folder: a developer's `adb push`, or "Choose model file";
 *  2. the copy unpacked from the app bundle's install-time asset pack (model_pack), in no-backup
 *     private storage, stamped with the app version that unpacked it;
 *  3. Offline mode's download (the SDK's ModelDownloader): the files in assets/model_manifest.json,
 *     each renamed into place only after its SHA-256 matched, in no-backup private storage.
 *
 * ExecuTorch opens a model by file path (and maps it into memory), so the model cannot be used from
 * inside the installed pack; it is copied out once, on first launch and after an app update. Copying
 * goes to a temporary name and is renamed when complete, so an interrupted copy is redone, never used.
 */
object ModelStore {
    private const val PACK_DIR = "model"
    private const val MARGIN = 64L shl 20        // keep this much free after the copy

    fun external(ctx: Context) = File(ctx.getExternalFilesDir(null), "anulm.pte")
    fun downloadDir(ctx: Context) = File(ctx.noBackupFilesDir, "model_dl")

    /** The model Offline mode downloads. A debug build reads a developer's manifest from the external files
     *  folder first (model_manifest.json, e.g. pointing at a server on the PC through adb reverse). */
    fun manifest(ctx: Context): ModelManifest {
        val dev = File(ctx.getExternalFilesDir(null), "model_manifest.json")
        val text = if (BuildConfig.DEBUG && dev.isFile) dev.readText()
                   else ctx.assets.open("model_manifest.json").bufferedReader().readText()
        return ModelManifest.parse(text)
    }

    fun downloader() = ModelDownloader(freeBytes = { StatFs(it.path).availableBytes }, marginBytes = MARGIN)
    private fun unpackedDir(ctx: Context) = File(ctx.noBackupFilesDir, PACK_DIR)
    private fun stamp(ctx: Context) = File(unpackedDir(ctx), "unpacked.version")

    @Suppress("DEPRECATION")
    private fun version(ctx: Context): String =
        ctx.packageManager.getPackageInfo(ctx.packageName, 0).let { "${it.versionCode}:${it.lastUpdateTime}" }

    /** The bundle carries the model (installed from an AAB / Play); false for a plain APK. */
    fun packed(ctx: Context): Boolean = ctx.assets.list(PACK_DIR)?.contains("anulm.pte") == true

    /** A ready model file, or null when none is ready (see [packed] / [unpack]). */
    fun find(ctx: Context): File? {
        external(ctx).takeIf { it.exists() }?.let { return it }
        val f = File(unpackedDir(ctx), "anulm.pte")
        if (f.exists() && stamp(ctx).exists() && stamp(ctx).readText() == version(ctx)) return f
        val d = downloadDir(ctx)
        return runCatching { if (downloader().ready(manifest(ctx), d)) File(d, "anulm.pte") else null }.getOrNull()
    }

    /** Size of the packed model in bytes, or -1 when the pack stores it compressed. */
    fun packedSize(ctx: Context): Long =
        try { ctx.assets.openFd("$PACK_DIR/anulm.pte").use { it.length } } catch (_: Exception) { -1L }

    /**
     * Copies the packed model (and its .json) into private storage. [progress] gets bytes done and
     * the total (-1 if unknown). Throws with a plain message when there is not enough space.
     */
    fun unpack(ctx: Context, progress: (Long, Long) -> Unit): File {
        val dir = unpackedDir(ctx)
        dir.deleteRecursively()                  // an older version's copy, or a broken one
        dir.mkdirs()
        val total = packedSize(ctx)
        val need = (if (total > 0) total else 600L shl 20) + MARGIN
        val free = StatFs(dir.path).availableBytes
        if (free < need) throw IllegalStateException(
            "Not enough free space to set up the model: needs ${need shr 20} MB, ${free shr 20} MB free")
        for (name in listOf("anulm.json", "anulm.pte")) {
            if (ctx.assets.list(PACK_DIR)?.contains(name) != true) continue
            val tmp = File(dir, "$name.part")
            var done = 0L
            ctx.assets.open("$PACK_DIR/$name").use { inp -> tmp.outputStream().use { out ->
                val buf = ByteArray(4 shl 20)
                while (true) {
                    val k = inp.read(buf); if (k < 0) break
                    out.write(buf, 0, k); done += k
                    if (name.endsWith(".pte")) progress(done, total)
                }
                out.fd.sync()
            } }
            if (!tmp.renameTo(File(dir, name))) throw IllegalStateException("Could not save $name")
        }
        stamp(ctx).writeText(version(ctx))
        return File(dir, "anulm.pte")
    }
}
