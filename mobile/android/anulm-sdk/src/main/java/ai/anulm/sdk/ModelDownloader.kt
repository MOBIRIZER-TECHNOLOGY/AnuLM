package ai.anulm.sdk

import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The model files to fetch, from a manifest that ships inside the app (so the checksums come from the
 * APK, not from the server that serves the files):
 *
 *     {"version": "v11", "files": [{"name": "anulm.pte", "url": "https://.../anulm.pte",
 *                                   "sha256": "<64 hex>", "size": 508447872}, ...]}
 */
data class ModelFile(val name: String, val url: String, val sha256: String, val size: Long) {
    init {
        require(Regex("[A-Za-z0-9._-]+").matches(name) && !name.startsWith(".")) { "bad file name: $name" }
        require(Regex("[0-9a-f]{64}").matches(sha256)) { "sha256 must be 64 lowercase hex: $name" }
        require(size > 0) { "size must be > 0: $name" }
    }
}

data class ModelManifest(val version: String, val files: List<ModelFile>) {
    val totalBytes: Long get() = files.sumOf { it.size }
    /** True while the url is still a placeholder (no server chosen yet). */
    val placeholder: Boolean get() = files.any { "REPLACE_ME" in it.url }

    companion object {
        fun parse(json: String): ModelManifest {
            val o = JSONObject(json)
            val arr = o.getJSONArray("files")
            return ModelManifest(o.getString("version"), (0 until arr.length()).map { i ->
                arr.getJSONObject(i).let { ModelFile(it.getString("name"), it.getString("url"), it.getString("sha256").lowercase(), it.getLong("size")) }
            })
        }
    }
}

class DownloadException(val kind: Kind, message: String) : IOException(message) {
    enum class Kind { NO_SPACE, CHECKSUM, HTTP, NETWORK, CANCELLED, NOT_ALLOWED }
}

/**
 * Downloads a [ModelManifest]'s files into [dir], resumably:
 *  - each file goes to `<name>.part`; a later run asks the server for the rest (HTTP Range) and appends,
 *    or starts again if the server sends the whole file;
 *  - before any byte is fetched, free space must cover what is still missing plus [marginBytes];
 *  - the finished file's SHA-256 must equal the manifest's, else the part is deleted and it fails;
 *  - only then is it renamed to `<name>`, and `<name>.sha256` records the checksum it was checked
 *    against: a file counts as done only when that record is the manifest's (a new model version of the
 *    same size is fetched again, and a part begun for another version is started over);
 *  - network errors are retried [retries] times, resuming each time;
 *  - only https, except plain http to this device or the emulator's host (local testing);
 *  - redirects are followed (Hugging Face sends files on to a CDN), at most 5, never https -> http.
 *
 * Pure JVM (java.net), so it is unit-tested off the phone. [freeBytes] is StatFs on the phone.
 */
class ModelDownloader(
    private val freeBytes: (File) -> Long = { it.usableSpace },
    private val marginBytes: Long = 64L shl 20,
    private val retries: Int = 3,
    private val connectTimeoutMs: Int = 15_000,
    private val readTimeoutMs: Int = 30_000,
    private val sleep: (Long) -> Unit = { Thread.sleep(it) },
) {
    /** True when every file of this manifest is in [dir], checked against this manifest's SHA-256. */
    fun ready(m: ModelManifest, dir: File): Boolean = m.files.all { done(it, dir) }

    private fun done(f: ModelFile, dir: File): Boolean {
        val whole = File(dir, f.name)
        return whole.isFile && whole.length() == f.size && record(File(dir, f.name + ".sha256")) == f.sha256
    }

    private fun record(f: File): String? = if (f.isFile) f.readText().trim() else null

    /** Bytes already on disk for this manifest (whole files and parts), for showing progress before a resume. */
    fun have(m: ModelManifest, dir: File): Long = m.files.sumOf { f ->
        val part = File(dir, f.name + ".part")
        when {
            done(f, dir) -> f.size
            part.isFile && record(File(dir, f.name + ".part.sha256")) == f.sha256 -> minOf(part.length(), f.size)
            else -> 0L
        }
    }

    /**
     * Fetches what is missing. [progress] gets (bytes done, total) over all files; [cancelled] is polled
     * between chunks and stops the download, keeping the part for a later resume.
     */
    fun download(m: ModelManifest, dir: File, progress: (Long, Long) -> Unit = { _, _ -> },
                 cancelled: () -> Boolean = { false }) {
        if (m.placeholder) throw DownloadException(DownloadException.Kind.NOT_ALLOWED, "No download server is set for the model yet")
        dir.mkdirs()
        val missing = m.totalBytes - have(m, dir)
        val free = freeBytes(dir)
        if (free < missing + marginBytes)
            throw DownloadException(DownloadException.Kind.NO_SPACE,
                "Not enough free space: needs ${(missing + marginBytes) shr 20} MB, ${free shr 20} MB free")
        var base = 0L
        for (f in m.files) {
            val dest = File(dir, f.name)
            if (!done(f, dir)) {
                AnuLog.i(AnuLog.DOWNLOAD, "${f.name}: ${if (File(dir, f.name + ".part").isFile) "resuming" else "starting"}, ${f.size shr 20} MB")
                try { fetch(f, dest, { progress(base + it, m.totalBytes) }, cancelled) }
                catch (e: DownloadException) { AnuLog.w(AnuLog.DOWNLOAD, "${f.name}: ${e.kind}: ${e.message}"); throw e }
                AnuLog.i(AnuLog.DOWNLOAD, "${f.name}: done, checksum ok")
            }
            base += f.size
            progress(base, m.totalBytes)
        }
    }

    private fun fetch(f: ModelFile, dest: File, progress: (Long) -> Unit, cancelled: () -> Boolean) {
        val part = File(dest.parentFile, dest.name + ".part")
        val partFor = File(dest.parentFile, dest.name + ".part.sha256")
        if (part.isFile && (part.length() > f.size || record(partFor) != f.sha256)) part.delete()
        partFor.writeText(f.sha256)
        var attempt = 0
        while (part.length() < f.size) {
            try {
                val before = part.length()
                get(f, part, progress, cancelled)
                if (part.length() < f.size && part.length() <= before)
                    throw DownloadException(DownloadException.Kind.NETWORK, "${f.name}: the server sent nothing")
            } catch (e: DownloadException) {
                if (e.kind != DownloadException.Kind.NETWORK || ++attempt > retries) throw e
                AnuLog.i(AnuLog.DOWNLOAD, "${f.name}: network error, retry $attempt of $retries")
                sleep(1000L shl (attempt - 1))
            }
        }
        val sum = sha256(part)
        if (sum != f.sha256) {
            part.delete(); partFor.delete()
            throw DownloadException(DownloadException.Kind.CHECKSUM, "${f.name}: checksum does not match; the download was deleted")
        }
        val rec = File(dest.parentFile, dest.name + ".sha256")
        rec.delete()
        if (dest.exists()) dest.delete()
        if (!part.renameTo(dest)) throw IOException("Could not save ${f.name}")
        rec.writeText(f.sha256)
        partFor.delete()
    }

    private fun allowed(u: URL): Boolean = u.protocol == "https" ||
        (u.protocol == "http" && u.host in setOf("127.0.0.1", "localhost", "10.0.2.2"))

    private fun open(f: ModelFile, from: Long): HttpURLConnection {
        var url = URL(f.url)
        repeat(6) {
            if (!allowed(url)) throw DownloadException(DownloadException.Kind.NOT_ALLOWED, "Only https downloads are allowed: $url")
            val c = url.openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false
            c.connectTimeout = connectTimeoutMs; c.readTimeout = readTimeoutMs
            c.setRequestProperty("Accept-Encoding", "identity")
            if (from > 0) c.setRequestProperty("Range", "bytes=$from-")
            val code = c.responseCode
            if (code in 300..399) {
                val loc = c.getHeaderField("Location") ?: throw DownloadException(DownloadException.Kind.HTTP, "redirect without Location")
                c.disconnect()
                val next = URL(url, loc)
                if (url.protocol == "https" && next.protocol != "https")
                    throw DownloadException(DownloadException.Kind.NOT_ALLOWED, "redirect from https to ${next.protocol}")
                url = next
                return@repeat
            }
            return c
        }
        throw DownloadException(DownloadException.Kind.HTTP, "too many redirects")
    }

    private fun get(f: ModelFile, part: File, progress: (Long) -> Unit, cancelled: () -> Boolean) {
        val from = part.length()
        val c = try { open(f, from) } catch (e: DownloadException) { throw e }
                catch (e: IOException) { throw DownloadException(DownloadException.Kind.NETWORK, e.message ?: "network error") }
        try {
            val code = c.responseCode
            val append = when {
                code == 206 && from > 0 -> {
                    val start = c.getHeaderField("Content-Range")?.let { Regex("""bytes (\d+)-""").find(it)?.groupValues?.get(1)?.toLong() }
                    if (start != from) throw DownloadException(DownloadException.Kind.HTTP, "server resumed at $start, not $from")
                    true
                }
                code == 200 -> false                                  // whole file: start again
                code == 416 && from == f.size -> return
                else -> throw DownloadException(if (code >= 500) DownloadException.Kind.NETWORK else DownloadException.Kind.HTTP,
                                                "${f.name}: HTTP $code")
            }
            RandomAccessFile(part, "rw").use { out ->
                if (!append) out.setLength(0)
                out.seek(out.length())
                var done = out.length()
                c.inputStream.use { inp ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        if (cancelled()) throw DownloadException(DownloadException.Kind.CANCELLED, "Download paused")
                        val n = inp.read(buf)
                        if (n < 0) break
                        if (done + n > f.size) throw DownloadException(DownloadException.Kind.HTTP, "${f.name}: larger than the manifest says")
                        out.write(buf, 0, n); done += n
                        progress(done)
                    }
                }
                out.fd.sync()
            }
        } catch (e: DownloadException) {
            throw e
        } catch (e: IOException) {
            throw DownloadException(DownloadException.Kind.NETWORK, e.message ?: "network error")
        } finally {
            c.disconnect()
        }
    }

    companion object {
        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { inp ->
                val buf = ByteArray(1 shl 20)
                while (true) { val n = inp.read(buf); if (n < 0) break; md.update(buf, 0, n) }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
