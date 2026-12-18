package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sin

class PronTest {
    @Test fun wordsAreLowercaseWithApostrophes() {
        assertEquals(listOf("i'm", "fine", "thank", "you"), Pron.wordsOf("I'm fine, thank you."))
        assertEquals(listOf("we", "call", "it", "bear"), Pron.wordsOf("WE CALL IT BEAR"))
        assertEquals(emptyList<String>(), Pron.wordsOf("…!"))
    }

    @Test fun tokensAreGroupedIntoWords() {
        val lp = floatArrayOf(-0.1f, -2f, -0.5f, -0.3f)      // "hello" = 1 token, "elephant" = 2, EOS
        val gop = floatArrayOf(0f, -1f, 0f, 0f)
        val w = Pron.group(listOf("hello", "elephant"), listOf(1, 2), lp, gop)
        assertEquals("elephant", w[1].w)
        assertEquals(-1.25f, w[1].lp, 1e-6f)
        assertEquals(-2f, w[1].lpMin, 1e-6f)
        assertEquals(-0.5f, w[1].gop, 1e-6f)
    }

    @Test fun aWordBelowTheThresholdIsWeak() {
        val (f, t) = Pron.FEATURE to Pron.THRESHOLD
        Pron.FEATURE = "lp"; Pron.THRESHOLD = -1f
        val r = Pron.Result(listOf(Pron.Word("a", -0.2f, -0.2f, 0f), Pron.Word("b", -3f, -3f, -2f)), 0, 0f, 1f)
        assertTrue(!r.words[0].weak && r.words[1].weak)
        assertEquals(50, r.percent)
        Pron.FEATURE = f; Pron.THRESHOLD = t
    }

    private fun tone(s: Float) = FloatArray((s * 16000).toInt()) { (0.3 * sin(it * 0.05)).toFloat() }
    private fun quiet(s: Float) = FloatArray((s * 16000).toInt()) { if (it % 2 == 0) 0.001f else -0.001f }

    @Test fun aLongSilenceInsideSpeechIsAPause() {
        val a = quiet(0.5f) + tone(0.6f) + quiet(0.8f) + tone(0.6f) + quiet(0.1f) + tone(0.4f) + quiet(0.5f)
        val p = Pron.pauses(a)
        assertEquals(1, p.count)                               // 0.8 s counts; 0.1 s does not; edges do not
        assertEquals(0.8f, p.longest, 0.041f)
        assertEquals(2.5f, p.speechS, 0.05f)
    }

    @Test fun silenceHasNoPauses() {
        assertEquals(0, Pron.pauses(FloatArray(16000)).count)
        assertEquals(0, Pron.pauses(FloatArray(10)).count)
    }
}
