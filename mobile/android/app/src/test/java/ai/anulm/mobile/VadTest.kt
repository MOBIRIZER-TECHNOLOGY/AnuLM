package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin
import kotlin.random.Random

/** Vad on made-up audio: quiet noise, a voice-like tone that rises and falls, and a steady louder hum. */
class VadTest {
    private val rnd = Random(1)
    private fun noise(ms: Int, amp: Float = 0.003f) = FloatArray(ms * 16) { (rnd.nextFloat() * 2 - 1) * amp }
    private fun voice(ms: Int, amp: Float = 0.2f, depth: Float = 0.5f) = FloatArray(ms * 16) { i ->
        val env = 1 - depth + depth * sin(2 * PI * i / 16000.0 * 4).toFloat()    // syllables, 4 a second
        (amp * env * sin(2 * PI * 180 * i / 16000.0).toFloat()) + (rnd.nextFloat() * 2 - 1) * 0.003f }
    private fun run(v: Vad, vararg parts: FloatArray): List<Vad.Event> {
        val out = ArrayList<Vad.Event>()
        for (p in parts) { var i = 0; while (i < p.size) { val n = minOf(1600, p.size - i); out += v.feed(p.copyOfRange(i, i + n)); i += n } }
        return out
    }

    @Test fun oneUtteranceBetweenPauses() {
        val ev = run(Vad(), noise(1000), voice(1500), noise(1200))
        assertEquals(2, ev.size)
        assertTrue(ev[0] is Vad.Event.Start)
        val sec = (ev[1] as Vad.Event.End).audio.size / 16000.0
        assertTrue("utterance $sec s", sec in 1.4..2.3)                         // speech + pre-roll + short tail
    }

    @Test fun twoUtterancesWithAPauseBetween() {
        val ev = run(Vad(), noise(800), voice(800), noise(1000), voice(800), noise(1000))
        assertEquals(2, ev.count { it is Vad.Event.End })
    }

    @Test fun quietRoomAndSteadyHumAreNotSpeech() {
        val hum = FloatArray(4000 * 16) { i -> 0.05f * sin(2 * PI * 100 * i / 16000.0).toFloat() }
        assertEquals(0, run(Vad(), noise(3000)).count { it is Vad.Event.Start })
        assertEquals(0, run(Vad(), noise(1000), hum, noise(1000)).count { it is Vad.Event.End })
        // ...and after the hum a voice over it is still heard.
        assertEquals(1, run(Vad(), noise(1000), hum, voice(1500, amp = 0.5f), noise(1200)).count { it is Vad.Event.End })
    }

    @Test fun aLongTalkIsCutAtTheLimit() {
        val ev = run(Vad(maxMs = 3000), noise(500), voice(7000), noise(1000))
        assertTrue(ev.count { it is Vad.Event.End } >= 2)
    }

    @Test fun whileThePhoneTalksABargeInNeedsAClearerVoice() {
        val soft = { v: Vad -> run(v, noise(1000), voice(800, amp = 0.014f, depth = 0.2f), noise(1000)).count { it is Vad.Event.Start } }
        assertEquals(1, soft(Vad()))
        assertEquals(0, soft(Vad().apply { strict = true }))
    }
}
