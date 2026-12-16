package ai.anulm.mobile

import ai.anulm.mobile.CopyCheck.Mark
import org.junit.Assert.assertEquals
import org.junit.Test

class DemoAnswersTest {
    @Test fun fractionSumsAnswerAsFractions() {
        assertEquals("1/2 + 1/8 = 5/8 (0.625)", Calc.solve("1/2 + 1/8"))
        assertEquals("2/5 + 1/10 = 1/2 (0.5)", Calc.solve("2/5 + 1/10"))
        assertEquals("7 + 8 = 15", Calc.solve("7 + 8"))
    }

    /** A low-confidence wrong line that the next "= …" line builds on is the student's mistake, not a misread. */
    @Test fun aMistakeCarriedForwardStaysWrong() {
        val r = CopyCheck.check(listOf("2 × (18 + 12)", "= 2 × 20", "= 40 m", "40 × 2 = 80 m"), listOf(120.0), 3,
            confidence = listOf(0.95f, 0.6f, 0.9f, 0.9f))
        assertEquals(Mark.WRONG, r.lines[1].mark)
        assertEquals(false, r.finalOk)
    }

    /** A low-confidence wrong line followed by lines that do not build on it is still taken as a misread. */
    @Test fun aLoneMisreadIsUnclear() {
        val r = CopyCheck.check(listOf("2x + 3 = 11", "2x = 11 - 9", "2x = 8", "x = 4"), listOf(4.0), 2,
            confidence = listOf(0.95f, 0.5f, 0.95f, 0.95f))
        assertEquals(Mark.UNCLEAR, r.lines[1].mark)
    }
}
