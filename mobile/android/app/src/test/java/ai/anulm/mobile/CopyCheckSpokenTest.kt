package ai.anulm.mobile

import org.junit.Assert.assertTrue
import org.junit.Test

/** UI point 32: the copy check's result, said aloud with counts and where to start fixing. */
class CopyCheckSpokenTest {
    private val q = "Solve: 5x + 4 = 2x + 19"

    @Test fun aSlipIsCountedAndPlaced() {
        val r = CopyCheck.check(listOf("5x + 4 = 2x + 19", "5x - 2x = 19 + 4", "3x = 23", "x = 23/3"), listOf(5.0), 2, q)
        val s = CopyCheck.spoken(r, hi = true)
        assertTrue(s, s.contains("पहली गलती 1 नंबर की पंक्ति"))
        assertTrue(s, s.contains("अनुमानित अंक 2 में से"))
    }

    @Test fun allRightIsPraised() {
        val r = CopyCheck.check(listOf("5x + 4 = 2x + 19", "5x - 2x = 19 - 4", "3x = 15", "x = 5"), listOf(5.0), 2, q)
        val s = CopyCheck.spoken(r, hi = false)
        assertTrue(s, s.startsWith("Well done"))
        assertTrue(s, s.endsWith("2 of 2."))
    }
}
