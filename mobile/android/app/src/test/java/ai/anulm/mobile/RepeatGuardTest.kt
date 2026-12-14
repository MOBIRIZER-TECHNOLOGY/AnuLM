package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The decode loop guard, the phone's copy of serve.py's RepeatGuard: the same streams stop at the
 *  same token as in tests/test_repeat_guard.py, so both ports agree. */
class RepeatGuardTest {
    /** How many ids [g] let through before saying stop (all of them if it never did). */
    private fun stopsAfter(g: RepeatGuard, stream: List<Int>): Int {
        for ((i, t) in stream.withIndex()) if (g.push(t)) return i + 1
        return stream.size
    }

    private fun times(xs: List<Int>, k: Int): List<Int> = List(k) { xs }.flatten()

    private val loop8 = (100..107).toList()                                                 // eight distinct ids
    private val sentence = "He sold 24 * 2 = 48 CDs on Monday. ".toByteArray().map { it.toInt() }   // 35 bytes, no 8-byte window twice

    @Test fun aConstantStreamStopsAtTheRunPlusOne() {
        val g = RepeatGuard()
        assertEquals(RepeatGuard.MAX_SAME_RUN + 1, stopsAfter(g, List(200) { 0 }))        // 12 allowed, the 13th stops
        assertEquals("same_run", g.tripped)
        assertEquals(13, g.pushed)
    }

    @Test fun onlyUnbrokenRunsCount() {
        // twelve zeros, something else, twelve zeros: no run goes past 12, and the eight-zero
        // window is seen twice, which is allowed
        var g = RepeatGuard()
        val stream = List(12) { 0 } + 1 + List(12) { 0 }
        assertEquals(stream.size, stopsAfter(g, stream))
        assertNull(g.tripped)
        // "0 1 0 1 ..." is not a run either: the n-gram rule ends that one, later
        g = RepeatGuard(maxRepeatNgram = null)
        assertEquals(100, stopsAfter(g, times(listOf(0, 1), 50)))
    }

    @Test fun an8GramLoopStopsAtTheThirdCopy() {
        var g = RepeatGuard()
        assertEquals(3 * loop8.size, stopsAfter(g, times(loop8, 6)))                         // exactly three copies: 24 pushes
        assertEquals("ngram", g.tripped)
        // twice is allowed, whatever follows
        g = RepeatGuard()
        val stream = times(loop8, 2) + (200 until 240)
        assertEquals(stream.size, stopsAfter(g, stream))
        assertNull(g.tripped)
    }

    @Test fun aLoopingSentenceIsCutInItsThirdCopy() {
        // copies are 35 apart, so the first window of the sentence is seen a third time 8 ids into the third copy
        val g = RepeatGuard()
        assertEquals(2 * sentence.size + RepeatGuard.MAX_REPEAT_NGRAM.first, stopsAfter(g, times(sentence, 5)))
        assertEquals("ngram", g.tripped)
    }

    @Test fun copiesAreCountedWithoutOverlap() {
        // ten zeros hold three overlapping 8-windows; they are one copy, so a number such as ten
        // billion is left to the run rule (which allows 12)
        val g = RepeatGuard(maxSameRun = 0)
        assertEquals(3 * RepeatGuard.MAX_REPEAT_NGRAM.first, stopsAfter(g, List(100) { 0 }))
        assertEquals("ngram", g.tripped)
    }

    @Test fun aVariedStreamPassesUntouched() {
        var g = RepeatGuard()
        assertEquals(60, stopsAfter(g, (0 until 60).toList()))
        assertNull(g.tripped)
        // short legitimate repeats: "no no no", a sentence said twice
        g = RepeatGuard()
        val stream = listOf(7, 7, 7) + (10 until 30) + loop8 + (40 until 50) + loop8
        assertEquals(stream.size, stopsAfter(g, stream))
        assertNull(g.tripped)
    }

    @Test fun disabledRulesNeverStop() {
        for (g in listOf(RepeatGuard(maxSameRun = 0, maxRepeatNgram = null), RepeatGuard(-1, null),
                RepeatGuard(0, 8 to 0), RepeatGuard(0, 0 to 3))) {
            assertFalse(g.enabled)
            assertEquals(60, stopsAfter(g, List(60) { 0 }))
            assertNull(g.tripped)
        }
        // one rule off leaves the other
        assertEquals(24, stopsAfter(RepeatGuard(maxSameRun = 0), List(100) { 0 }))
        assertEquals(80, stopsAfter(RepeatGuard(maxRepeatNgram = null), times(loop8, 10)))
        assertTrue(RepeatGuard(maxSameRun = 0).enabled)
        assertTrue(RepeatGuard(maxRepeatNgram = null).enabled)
    }

    @Test fun theNgramRuleIsAPair() {
        assertEquals(8, stopsAfter(RepeatGuard(maxRepeatNgram = 4 to 2), times(listOf(1, 2, 3, 4), 5)))
        assertEquals(12, stopsAfter(RepeatGuard(maxRepeatNgram = 4 to 3), times(listOf(1, 2, 3, 4), 5)))    // the default times
    }
}
