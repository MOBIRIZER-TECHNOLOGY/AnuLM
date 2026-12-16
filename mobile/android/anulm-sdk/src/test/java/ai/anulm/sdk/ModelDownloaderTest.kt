package ai.anulm.sdk

import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicInteger
import kotlin.random.Random

/** The downloader against a local server that honours Range, can cut a response short, and redirects. */
class ModelDownloaderTest {
    private val body = Random(7).nextBytes(300_000)
    private val sum = MessageDigest.getInstance("SHA-256").digest(body).joinToString("") { "%02x".format(it) }
    private lateinit var server: ServerSocket
    private lateinit var dir: File
    private var cutAfter = -1                // send only this many bytes of the next response, then close
    private var honourRange = true
    private val requests = AtomicInteger()
    private val ranges = mutableListOf<String?>()

    @Before fun start() {
        dir = Files.createTempDirectory("anulm_dl").toFile()
        server = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
        Thread { while (!server.isClosed) { val s = runCatching { server.accept() }.getOrNull() ?: break; Thread { serve(s) }.start() } }
            .apply { isDaemon = true }.start()
    }

    /** Just enough HTTP/1.1: GET /model.pte (Range, Content-Range, an optional short body) and GET /redirect. */
    private fun serve(sock: java.net.Socket) = sock.use { s ->
        val inp = s.getInputStream().bufferedReader(Charsets.ISO_8859_1)
        val path = inp.readLine()?.split(" ")?.getOrNull(1) ?: return
        var range: String? = null
        while (true) { val h = inp.readLine() ?: break; if (h.isEmpty()) break
            if (h.lowercase().startsWith("range:")) range = h.substringAfter(":").trim() }
        val out = s.getOutputStream()
        if (path == "/redirect") {
            out.write("HTTP/1.1 302 Found\r\nLocation: /model.pte\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray()); return
        }
        requests.incrementAndGet(); synchronized(ranges) { ranges += range }
        val from = if (honourRange && range != null) range.removePrefix("bytes=").removeSuffix("-").toInt() else 0
        val bytes = body.copyOfRange(from, body.size)
        val head = StringBuilder(if (from > 0) "HTTP/1.1 206 Partial Content\r\n" else "HTTP/1.1 200 OK\r\n")
        if (from > 0) head.append("Content-Range: bytes $from-${body.size - 1}/${body.size}\r\n")
        head.append("Content-Length: ${bytes.size}\r\nConnection: close\r\n\r\n")
        out.write(head.toString().toByteArray())
        val n = if (cutAfter >= 0) cutAfter.also { cutAfter = -1 } else bytes.size
        out.write(bytes, 0, minOf(n, bytes.size)); out.flush()
    }

    @After fun stop() { server.close(); dir.deleteRecursively() }

    private fun url(path: String) = "http://127.0.0.1:${server.localPort}$path"
    private fun manifest(path: String = "/model.pte", sha: String = sum) =
        ModelManifest("t", listOf(ModelFile("anulm.pte", url(path), sha, body.size.toLong())))
    private val dl = ModelDownloader(sleep = {})

    @Test fun downloadsAndChecks() {
        var last = 0L
        dl.download(manifest(), dir, progress = { d, _ -> last = d })
        assertArrayEquals(body, File(dir, "anulm.pte").readBytes())
        assertEquals(body.size.toLong(), last)
        assertFalse(File(dir, "anulm.pte.part").exists())
        assertTrue(dl.ready(manifest(), dir))
    }

    @Test fun resumesAfterACutConnection() {
        cutAfter = 100_000
        dl.download(manifest(), dir)
        assertArrayEquals(body, File(dir, "anulm.pte").readBytes())
        assertTrue("second request asks for the rest: $ranges", ranges.any { it == "bytes=100000-" })
    }

    @Test fun resumesAfterAPause() {
        var n = 0
        try { dl.download(manifest(), dir, cancelled = { ++n > 2 }); fail("not paused") }
        catch (e: DownloadException) { assertEquals(DownloadException.Kind.CANCELLED, e.kind) }
        val kept = File(dir, "anulm.pte.part").length()
        assertTrue(kept in 1 until body.size)
        assertEquals(kept, dl.have(manifest(), dir))
        dl.download(manifest(), dir)
        assertArrayEquals(body, File(dir, "anulm.pte").readBytes())
        assertEquals("bytes=$kept-", ranges.last())
    }

    @Test fun aNewVersionOfTheSameSizeIsFetchedAgain() {
        dl.download(manifest(), dir)
        val other = body.reversedArray()
        val otherSum = MessageDigest.getInstance("SHA-256").digest(other).joinToString("") { "%02x".format(it) }
        val m2 = manifest(sha = otherSum)
        assertFalse(dl.ready(m2, dir))
        assertEquals(0L, dl.have(m2, dir))
        File(dir, "anulm.pte.part").writeBytes(body.copyOfRange(0, 1000))      // a part begun for v1
        assertEquals(0L, dl.have(m2, dir))
    }

    @Test fun startsAgainWhenTheServerIgnoresRange() {
        File(dir, "anulm.pte.part").writeBytes(body.copyOfRange(0, 50_000))
        File(dir, "anulm.pte.part.sha256").writeText(sum)
        honourRange = false
        dl.download(manifest(), dir)
        assertArrayEquals(body, File(dir, "anulm.pte").readBytes())
    }

    @Test fun aWrongChecksumDeletesThePartAndFails() {
        try { dl.download(manifest(sha = "0".repeat(64)), dir); fail("accepted a wrong checksum") }
        catch (e: DownloadException) { assertEquals(DownloadException.Kind.CHECKSUM, e.kind) }
        assertFalse(File(dir, "anulm.pte").exists())
        assertFalse(File(dir, "anulm.pte.part").exists())
    }

    @Test fun refusesWithoutSpaceBeforeFetching() {
        val small = ModelDownloader(freeBytes = { 1000L }, sleep = {})
        try { small.download(manifest(), dir); fail("no space check") }
        catch (e: DownloadException) { assertEquals(DownloadException.Kind.NO_SPACE, e.kind) }
        assertEquals(0, requests.get())
    }

    @Test fun followsRedirects() {
        dl.download(manifest("/redirect"), dir)
        assertArrayEquals(body, File(dir, "anulm.pte").readBytes())
    }

    @Test fun onlyHttpsOutsideThisDevice() {
        val m = ModelManifest("t", listOf(ModelFile("anulm.pte", "http://example.com/anulm.pte", sum, 10)))
        try { dl.download(m, dir); fail("plain http allowed") }
        catch (e: DownloadException) { assertEquals(DownloadException.Kind.NOT_ALLOWED, e.kind) }
        val p = ModelManifest("t", listOf(ModelFile("anulm.pte", "https://huggingface.co/REPLACE_ME/anulm.pte", sum, 10)))
        assertTrue(p.placeholder)
        try { dl.download(p, dir); fail("placeholder url used") }
        catch (e: DownloadException) { assertEquals(DownloadException.Kind.NOT_ALLOWED, e.kind) }
        assertEquals(0, requests.get())
    }

    @Test fun manifestParses() {
        val m = ModelManifest.parse("""{"version":"v11","files":[{"name":"anulm.pte","url":"https://x/a","sha256":"${sum.uppercase()}","size":5}]}""")
        assertEquals("v11", m.version); assertEquals(sum, m.files[0].sha256); assertEquals(5L, m.totalBytes)
        for (bad in listOf("../x", ".hidden"))
            assertTrue(runCatching { ModelFile(bad, "https://x", sum, 1) }.isFailure)
    }
}
