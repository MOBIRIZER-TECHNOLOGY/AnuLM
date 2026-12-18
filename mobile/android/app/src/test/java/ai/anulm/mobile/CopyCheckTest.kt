package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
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

    @Test fun theReportPraisesThenGivesOneHintAndAsksForARewrite() {
        val r = CopyCheck.check(listOf("2 x (18 + 12)", "= 2 x 20", "= 40 m", "40 x 2 = 80 m"), listOf(120.0), 3)
        val t = CopyCheck.report(r, hi = true)
        assertTrue(t.startsWith("अच्छी कोशिश!"))
        assertTrue(t, t.contains("ऊपर वाली पंक्ति 60 के बराबर है, पर ✗ वाली पंक्ति से 40 बनता है"))
        assertTrue(t.contains("दोबारा लिखो"))
        // An equation's lines are not one value: the hint only points at the line.
        val e = CopyCheck.report(CopyCheck.check(listOf("2x + 3 = 11", "2x = 11 + 3", "2x = 14", "x = 7"), listOf(4.0), 3), hi = false)
        assertTrue(e, e.contains("Hint: everything is fine up to the ✗ line"))
        val ok = CopyCheck.report(CopyCheck.check(listOf("2x + 3 = 11", "2x = 8", "x = 4"), listOf(4.0), 2), hi = false)
        assertTrue(ok.startsWith("Well done!")); assertFalse(ok.contains("Hint")); assertFalse(ok.contains("write it again"))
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

class CopyCheckReadTest {
    @Test fun theCopiedQuestionIsNotJudged() {
        // OCR read "19" as "11" in the copied question: not the student's mistake.
        val r = CopyCheck.check(listOf("5x + 4 = 2x + 11", "5x - 2x = 19 - 4", "3x = 15", "x = 5"), listOf(5.0), 2,
            question = "Solve: 5x + 4 = 2x + 19")
        assertEquals(Mark.GIVEN, r.lines[0].mark)
        assertEquals(null, r.firstWrong); assertEquals(2, r.score)
    }

    @Test fun aLowConfidenceFalseLineBeforeRightOnesIsAMisread() {
        val text = listOf("5x + 4 = 2x + 19", "5x - 2x = 14 - 4", "3x = 15", "x = 5")
        val r = CopyCheck.check(text, listOf(5.0), 2, "Solve: 5x + 4 = 2x + 19", listOf(0.9f, 0.6f, 0.9f, 0.9f))
        assertEquals(Mark.UNCLEAR, r.lines[1].mark); assertEquals(2, r.score)
        // Read with confidence, the same line is a slip and costs a mark.
        val sure = CopyCheck.check(text, listOf(5.0), 2, "Solve: 5x + 4 = 2x + 19", listOf(0.9f, 0.95f, 0.9f, 0.9f))
        assertEquals(1, sure.firstWrong); assertEquals(1, sure.score)
    }

    @Test fun aRealMistakeIsStillFoundAfterTheQuestion() {
        val r = CopyCheck.check(listOf("5x + 4 = 2x + 11", "5x - 2x = 19 + 4", "3x = 23", "x = 23/3"), listOf(5.0), 2,
            "Solve: 5x + 4 = 2x + 19", listOf(0.7f, 0.7f, 0.7f, 0.7f))
        assertEquals(Mark.GIVEN, r.lines[0].mark)
        assertEquals(1, r.firstWrong); assertEquals(false, r.finalOk); assertEquals(0, r.score)
    }

    // Class 6 demo copies (edtech/packs/class6_maths/demo.json): units after numbers, one wrong step each.
    @Test fun unitsAreNotUnknowns() {
        val r = CopyCheck.check(listOf("2 × (15 + 9)", "= 2 × 23", "= 46 m"), listOf(48.0), 2)
        assertEquals(listOf(Mark.UNCHECKED, Mark.WRONG, Mark.RIGHT), r.lines.map { it.mark })
        assertEquals(false, r.finalOk)
        assertEquals(46.0, r.final!!, 1e-9)
    }

    @Test fun hindiDemoCopyOneWrongLine() {
        val r = CopyCheck.check(listOf("2 × (18 + 12)", "= 2 × 20", "= 40 m", "40 × 2 = 80 m"), listOf(120.0), 2)
        assertEquals(listOf(Mark.UNCHECKED, Mark.WRONG, Mark.RIGHT, Mark.RIGHT), r.lines.map { it.mark })
        assertEquals(false, r.finalOk)
    }

    @Test fun rightWorkingWithUnitsGetsFullMarks() {
        val r = CopyCheck.check(listOf("2 × (15 + 9)", "= 2 × 24", "= 48 m"), listOf(48.0), 2)
        assertEquals(2, r.score)
        assertEquals(true, r.finalOk)
    }

    @Test fun oneLetterAlgebraStaysAVariable() {
        assertEquals(Mark.RIGHT, CopyCheck.checkLine("2m = 6", listOf(3.0)))
    }
}
