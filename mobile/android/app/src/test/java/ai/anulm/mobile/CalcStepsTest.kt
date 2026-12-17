package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** CalcSteps as anulm/inference/calc_steps.py (tests/test_calc_steps.py). */
class CalcStepsTest {
    @Test fun stepsAreExact() {
        assertEquals("590", CalcSteps.evaluate("710 - 40 - 80"))
        assertEquals("60", CalcSteps.evaluate("5 x 12"))
        assertEquals("12", CalcSteps.evaluate("clock(10 + 2)"))
        assertEquals("2", CalcSteps.evaluate("clock(11+3)"))
        assertEquals("9", CalcSteps.evaluate("clock(2-5)"))
        assertEquals("Sunday", CalcSteps.evaluate("Friday + 2"))
        assertEquals("रविवार", CalcSteps.evaluate("शुक्रवार + 2"))
        assertEquals("Shanivar", CalcSteps.evaluate("Mangalvar+4"))
        assertEquals("no", CalcSteps.evaluate("454 > 902"))
        assertEquals("12", CalcSteps.evaluate("96/8"))
        assertEquals("Rahul", CalcSteps.evaluate("last(Ravi > Sita > Rahul)"))
        assertEquals("रवि", CalcSteps.evaluate("first(रवि > मीना > अमित)"))
    }

    @Test fun anOrderNeedsDistinctNames() {
        for (bad in listOf("first(Ravi > Ravi)", "last(Ravi)", "first(Ravi > )"))
            assertTrue(bad, runCatching { CalcSteps.evaluate(bad) }.isFailure)
        assertEquals("Ravi > Sita > Rahul. Rahul is the youngest.",
            CalcSteps.show("<<last(Ravi > Sita > Rahul)=Rahul>> Rahul is the youngest."))
    }

    @Test fun theModelsOwnResultIsReplaced() {
        val pieces = ArrayDeque(listOf("so <<710 - 40 - 80=999>> junk", "590 rupees are left.\nQuestion:"))
        val out = CalcSteps.generate("Q") { pieces.removeFirst() }
        assertEquals("so <<710 - 40 - 80=590>>590 rupees are left.", out)
        assertEquals("so 710 - 40 - 80 = 590. 590 rupees are left.", CalcSteps.show(out))
    }

    @Test fun wordProblemsAreRecognised() {
        assertTrue(CalcSteps.isWordProblem("Ravi has 710 rupees. He buys a pen for 40 rupees and a book for 80 rupees. How many rupees are left?"))
        assertTrue(CalcSteps.isWordProblem("आज सोमवार है। 4 दिन बाद कौन सा दिन होगा?"))
        assertTrue(CalcSteps.isWordProblem("Rahul is taller than Priya. Priya is taller than Neha. Who is the shortest?"))
        assertTrue(CalcSteps.isWordProblem("Kya 856 bada hai 949 se? Haan ya nahi mein jawab do."))
        assertTrue(CalcSteps.isWordProblem("Train 1 baje chalti hai aur safar 5 ghante ka hai. Train kitne baje pahunchegi?"))
        assertFalse(CalcSteps.isWordProblem("What is the capital of India?"))
        assertFalse(CalcSteps.isWordProblem("Set an alarm for 6 am"))
    }

    // copyFinal: twin of tests/test_calc_steps.py (cases written here, not from an eval set).
    @Test fun copyFinalFixesTheRetypedResult() {
        assertEquals("<<23 * 37=851>> कुल 851 अंडे हैं।", CalcSteps.copyFinal("<<23 * 37=851>> कुल 891 अंडे हैं।"))
        val right = "<<710 - 40 - 80=590>> 590 rupees are left."
        assertEquals(right, CalcSteps.copyFinal(right))
    }

    @Test fun copyFinalDayAndName() {
        assertEquals("<<Friday + 4=Tuesday>> It is Tuesday.", CalcSteps.copyFinal("<<Friday + 4=Tuesday>> It is Monday."))
        assertEquals("<<last(Ravi > Sita > Rahul)=Rahul>> Rahul is the shortest.",
            CalcSteps.copyFinal("<<last(Ravi > Sita > Rahul)=Rahul>> Sita is the shortest."))
    }

    @Test fun copyFinalWanderingTail() {
        assertEquals("<<Friday + 4=Tuesday>> Tuesday.", CalcSteps.copyFinal("<<Friday + 4=Tuesday>> It is p.m."))
        assertEquals("<<24 / 2=12>> Each gets 12.", CalcSteps.copyFinal("<<24 / 2=12>> Each gets 12, 13, 14, 16, 16"))
        assertEquals("<<5 * 6=30>> कुल 30 हैं।", CalcSteps.copyFinal("<<5 * 6=30>> कुल 30 हैं। कुल 30 हैं। कुल"))
    }

    @Test fun copyFinalLeavesYesNoAndUnread() {
        for (t in listOf("<<454 > 902=no>> No, it is not.", "<<abc=?>> I am not sure.", "No step here, 5 apples."))
            assertEquals(t, CalcSteps.copyFinal(t))
    }
}
