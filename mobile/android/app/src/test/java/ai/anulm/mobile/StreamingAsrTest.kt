package ai.anulm.mobile

import ai.anulm.sdk.ModelManifest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** StreamingAsr with a fake engine that "recognises" one word per 0.5 s of audio it was given. */
class StreamingAsrTest {
    private class Fake : AsrEngine {
        val streams = ArrayList<FakeStream>()
        var closed = false
        override fun newStream() = FakeStream().also { streams += it }
        override fun close() { closed = true }
    }

    private class FakeStream : AsrStream {
        var samples = 0L; var decoded = 0L; var finished = false; var closed = false
        var firstSample = Float.NaN
        var endpoint = false
        override fun accept(x: FloatArray, n: Int) { if (samples == 0L && n > 0) firstSample = x[0]; samples += n }
        override fun decode() { decoded = samples }
        override fun text(): String {
            val words = (decoded / 8000).toInt()
            return if (words == 0) "" else "hi> " + List(words) { "शब्द$it" }.joinToString(" ")
        }
        override fun isEndpoint() = endpoint
        override fun finish() { finished = true; decoded = samples + 8000 }   // the tail flushes one more word
        override fun close() { closed = true }
    }

    private fun chunk(ms: Int, v: Float = 0.1f) = FloatArray(ms * 16) { v }

    @Test fun nothingDecodedWhileIdle() {
        val e = Fake()
        val asr = StreamingAsr(e)
        repeat(20) { asr.feed(chunk(100)) }
        assertTrue(e.streams.isEmpty())
        assertFalse(asr.active)
    }

    @Test fun preRollIsFedOnBegin() {
        val e = Fake()
        val asr = StreamingAsr(e, preMs = 500)
        repeat(10) { asr.feed(chunk(100, 0.0f)) }       // 1 s of quiet; only the last 0.5 s is kept
        asr.feed(chunk(100, 0.5f))                       // the first sound, before Vad's Start
        asr.begin()
        val s = e.streams.single()
        assertEquals(8000L, s.samples)
        asr.feed(chunk(100))
        assertEquals(9600L, s.samples)
        asr.cancel()
        asr.begin()                                      // the ring was emptied by the first begin
        assertEquals(0L, e.streams[1].samples)
    }

    @Test fun partialsWhenTheTextChangesThenFinal() {
        val e = Fake()
        val partials = ArrayList<String>(); var final = ""
        val asr = StreamingAsr(e, onPartial = { partials += it }, onFinal = { final = it }, preMs = 0)
        asr.begin()
        repeat(15) { asr.feed(chunk(100)) }              // 1.5 s: words at 0.5, 1.0, 1.5 s
        assertEquals(listOf("शब्द0", "शब्द0 शब्द1", "शब्द0 शब्द1 शब्द2"), partials)
        assertEquals(500L, asr.firstWordAtMs)
        val t = asr.end()
        assertEquals("शब्द0 शब्द1 शब्द2 शब्द3", t)
        assertEquals(t, final)
        assertTrue(e.streams.single().finished && e.streams.single().closed)
        assertFalse(asr.active)
        assertEquals("", asr.end())                      // a second End is harmless
    }

    @Test fun pcm16IsScaled() {
        val e = Fake()
        val asr = StreamingAsr(e, preMs = 0)
        asr.begin()
        asr.feed(ShortArray(1600) { 16384 })
        assertEquals(0.5f, e.streams.single().firstSample, 1e-6f)
    }

    @Test fun engineEndpointEndsOnlyWhenAsked() {
        val e = Fake()
        var finals = 0
        val off = StreamingAsr(e, onFinal = { finals++ }, preMs = 0)
        off.begin(); repeat(6) { off.feed(chunk(100)) }
        e.streams.last().endpoint = true
        off.feed(chunk(100))
        assertTrue(off.active); assertEquals(0, finals)
        val on = StreamingAsr(e, onFinal = { finals++ }, preMs = 0, useEngineEndpoint = true)
        on.begin(); repeat(6) { on.feed(chunk(100)) }
        e.streams.last().endpoint = true
        on.feed(chunk(100))
        assertFalse(on.active); assertEquals(1, finals)
    }

    @Test fun longUtteranceIsCut() {
        val e = Fake()
        var final = ""
        val asr = StreamingAsr(e, onFinal = { final = it }, preMs = 0, maxMs = 2000)
        asr.begin(); repeat(20) { asr.feed(chunk(100)) }
        assertFalse(asr.active)
        assertTrue(final.isNotEmpty())
    }

    @Test fun closeReleasesEverything() {
        val e = Fake()
        val asr = StreamingAsr(e)
        asr.begin(); asr.close()
        assertTrue(e.closed && e.streams.single().closed)
    }

    @Test fun cleanTakesOffTheLanguageToken() {
        assertEquals("शेर बड़े समूह में", StreamingAsr.clean("hi> शेर  बड़े समूह में "))
        assertEquals("शेर", StreamingAsr.clean("<hi> शेर"))
        assertEquals("", StreamingAsr.clean("hi>"))
        assertEquals("", StreamingAsr.clean(""))
        assertEquals("history", StreamingAsr.clean("history"))     // only a leading token is a tag
    }

    @Test fun routeStreamsOnlyHindiWithFiles() {
        assertTrue(AsrRoute.streaming(AsrRoute.Lang.HINDI, true))
        assertFalse(AsrRoute.streaming(AsrRoute.Lang.HINDI, false))
        assertFalse(AsrRoute.streaming(AsrRoute.Lang.ENGLISH, true))
        assertFalse(AsrRoute.streaming(AsrRoute.Lang.MIXED, true))
    }

    @Test fun manifestListsTheFilesTheEngineLoads() {
        val m = ModelManifest.parse(File("src/main/assets/${IndicLekhanFiles.MANIFEST}").readText())
        assertEquals(IndicLekhanFiles.NAMES.toSet(), m.files.map { it.name }.toSet())
        assertTrue(m.files.all { "/d13a34654cf84f5db266d3e36737f9f22e1183f4/640ms/" in it.url })
        assertTrue(m.totalBytes in 25_000_000L..35_000_000L)
    }

    @Test fun missingFiles() {
        val d = Files.createTempDirectory("asr").toFile()
        assertEquals(IndicLekhanFiles.NAMES, IndicLekhanFiles.missing(d))
        for (n in IndicLekhanFiles.NAMES) File(d, n).writeText("x")
        assertTrue(IndicLekhanFiles.missing(d).isEmpty())
        d.deleteRecursively()
    }
}
