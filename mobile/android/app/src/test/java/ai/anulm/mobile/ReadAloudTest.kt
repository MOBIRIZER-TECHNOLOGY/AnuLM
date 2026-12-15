package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import ai.anulm.mobile.ReadAloud.Mark

class ReadAloudTest {
    private val p = "पौधे अपना भोजन खुद बनाते हैं। वे सूरज की रोशनी से भोजन बनाते हैं।"

    @Test fun aFullReadingIsAllRight() {
        val r = ReadAloud.check(p, "पौधे अपना भोजन खुद बनाते हैं वे सूरज की रोशनी से भोजन बनाते हैं", 6.0)
        assertEquals(100, r.percent); assertEquals(140, r.wpm)          // 14 words in 6 s
    }

    @Test fun missedChangedAndAddedWordsAreFound() {
        val r = ReadAloud.check(p, "पौधे भोजन खुद बनाता हैं वे वे सूरज की रौशनी से खाना बनाते हैं", 6.0)
        assertEquals(Mark.MISSED, r.words[1].mark)                          // अपना
        assertEquals(Mark.RIGHT, r.words[4].mark)                           // बनाते ~ बनाता: one letter
        assertEquals(Mark.RIGHT, r.words[9].mark)                           // रोशनी ~ रौशनी
        assertEquals(Mark.CHANGED, r.words[11].mark)                        // भोजन -> खाना
        assertEquals(listOf("वे"), r.extra)
    }

    @Test fun nuktaAndChandrabinduDoNotCount() {
        assertTrue(ReadAloud.close(ReadAloud.words("ज़्यादा")[0], ReadAloud.words("ज्यादा")[0]))
        assertEquals(ReadAloud.words("हाँ"), ReadAloud.words("हां"))
    }

    @Test fun pausesAreCounted() {
        val loud = FloatArray(16000) { i -> 0.2f * kotlin.math.sin(i * 0.07f) * (0.6f + 0.4f * kotlin.math.sin(i * 0.002f)) }
        val quiet = FloatArray(24000) { 0.0005f * kotlin.math.sin(it * 1.3f) }
        val (n, secs) = ReadAloud.pauses(loud + quiet + loud)
        assertEquals(1, n); assertTrue(secs in 3.3..3.7)
    }
}
