package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import ai.anulm.mobile.CopyCheck.Mark

/** CopyCheck on working as a student might write it (made-up answers to our own questions). */
class CopyCheckTest {
    @Test fun aRightSolutionGetsFullMarks() {
        val r = CopyCheck.check(listOf("2x + 3 = 11", "2x = 11 - 3", "2x = 8", "x = 8/2", "उत्तर: x = 4"), listOf(4.0), 2)
        assertEquals(listOf(Mark.RIGHT, Mark.RIGHT, Mark.RIGHT, Mark.RIGHT, Mark.RIGHT), r.lines.map { it.mark })
        assertEquals(true, r.finalOk); assertEquals(2, r.score); assertNull(r.firstWrong)
    }

    @Test fun theFirstWrongStepIsFound() {
        val r = CopyCheck.check(listOf("2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7"), listOf(4.0), 3)
        assertEquals(1, r.firstWrong)
        assertEquals(false, r.finalOk)
        assertEquals(1, r.score)        // the copied question was right, then four lines checked: (3*1 + 2) / 5
    }

    @Test fun arithmeticWorkingAndHindiDigits() {
        val r = CopyCheck.check(listOf("कुल = 250 + 175 + 90", "= ५१५", "उत्तर 515 रुपये"), listOf(515.0), 2)
        // "कुल" is a label; the sum is checked on the next line, which carries it on.
        assertEquals(listOf(Mark.UNCHECKED, Mark.RIGHT, Mark.UNCHECKED), r.lines.map { it.mark })
        assertEquals(Mark.WRONG, CopyCheck.check(listOf("कुल = 250 + 175 + 90", "= 505"), listOf(515.0), 2).lines[1].mark)
        assertEquals(true, r.finalOk); assertEquals(2, r.score)
        assertEquals(Mark.WRONG, CopyCheck.checkLine("12 × 15 = 170", emptyList()))
        assertEquals(Mark.RIGHT, CopyCheck.checkLine("12 × 15 = 180", emptyList()))
    }

    @Test fun aQuadraticHasTwoAnswers() {
        val r = CopyCheck.check(listOf("2x² - 5x + 3 = 0", "2x² - 2x - 3x + 3 = 0", "(x - 1)(2x - 3) = 0", "x = 1, x = 3/2"),
            listOf(1.0, 1.5), 3)
        assertEquals(listOf(Mark.RIGHT, Mark.RIGHT, Mark.RIGHT), r.lines.take(3).map { it.mark })
        assertEquals(true, r.finalOk)
    }

    @Test fun rightAnswerAfterAWrongStepLosesAMark() {
        val r = CopyCheck.check(listOf("3x = 12", "x = 12 - 3", "x = 4"), listOf(4.0), 2)
        assertEquals(1, r.firstWrong); assertEquals(1, r.score)
    }
}

class CopyCheckSolveTest {
    @Test fun equationsInTheQuestionAreSolved() {
        assertEquals(listOf(7.0), CopyCheck.solve("हल कीजिए: 3x − 5 = 16"))
        assertEquals(listOf(4.0, 5.0), CopyCheck.solve("हल कीजिए: x² − 9x + 20 = 0"))
        assertEquals(listOf(-5.0, 3.0), CopyCheck.solve("Find the roots of x² + 2x − 15 = 0"))
        assertEquals(emptyList<Double>(), CopyCheck.solve("Find the distance between (1, 2) and (7, 10)."))
    }
}
