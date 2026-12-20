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

    @Test fun orderNamesReadTheFacts() {
        assertEquals(listOf("किरण", "सलमा", "निधि"), CalcSteps.orderNames("किरण, सलमा से भारी है। निधि, किरण से भारी है। सबसे हल्का कौन है?"))
        assertEquals(listOf("Ravi", "Sita", "Mohan"), CalcSteps.orderNames("Ravi Sita se lamba hai. Sita Mohan se lamba hai. Sabse lamba kaun hai?"))
        assertEquals(emptyList<String>(), CalcSteps.orderNames("What is 5 + 7?"))
    }

    @Test fun orderEndSameWordFirstOtherWordLast() {
        assertEquals("first", CalcSteps.orderEnd("Ravi is taller than Sita. Sita is taller than Mohan. Who is the tallest?"))
        assertEquals("last", CalcSteps.orderEnd("Ravi is taller than Sita. Sita is taller than Mohan. Who is the shortest?"))
        assertEquals("last", CalcSteps.orderEnd("रवि, सीता से भारी है। सीता, मोहन से भारी है। सबसे हल्का कौन है?"))
        assertEquals("first", CalcSteps.orderEnd("Ravi Sita se chhota hai. Sita Mohan se chhota hai. Sabse chhoti kaun hai?"))
        assertEquals(null, CalcSteps.orderEnd("Ravi is taller than Sita. Mohan is shorter than Sita. Who is the tallest?"))
    }

    @Test fun snapOrderFixesNamesAndEnd() {
        val q = "भावना, सुरेश से ताकतवर है। सुरेश, दीपक से ताकतवर है। सबसे ताकतवर कौन है?"
        assertEquals("first(भावना > सुरेश > दीपक)", CalcSteps.snapOrder("last(भावना > सुरेश > दीपूर्वा)", q))
        assertEquals("5 * 4", CalcSteps.snapOrder("5 * 4", q))
        val out = CalcSteps.generate("Q: $q\nA:", question = q) { t -> if (!t.endsWith(">>")) "<<last(भावना > सुरेश > दीपूर्वा)=x>> भावना" else " भावना" }
        assertTrue(out, out.startsWith("<<first(भावना > सुरेश > दीपक)=भावना>>"))
    }

    @Test fun snapDayPutsBackTheNamedDay() {
        val q = "Today is Thursday. What day will it be after 9 days?"
        assertEquals("Thursday + 9", CalcSteps.snapDay("Wednesday + 9", q))
        assertEquals("सोमवार + 10", CalcSteps.snapDay("मंगलवार + 10", "आज सोमवार है। 10 दिन बाद कौन सा दिन होगा?"))
        assertEquals("Friday - 2", CalcSteps.snapDay("Friday - 2", "Monday or Tuesday?"))
        assertEquals("12 * 4", CalcSteps.checkStep("12 * 4", q))
    }

    @Test fun snapDayMisspeltHinglishDay() {
        assertEquals("Guruvar + 20", CalcSteps.snapDay("Gurvar + 20", "Guruvar se 20 din aage kaun sa din hai?"))
        assertEquals("Shanivar + 8", CalcSteps.snapDay("Shan invoice + 8", "Mera exam Shanivar se 8 din baad hai. Exam kis din hai?"))
        assertEquals("Monkey + 8", CalcSteps.snapDay("Monkey + 8", "Mera exam Shanivar se 8 din baad hai."))
    }

    @Test fun snapNumbersUseTheQuestionNumbers() {
        assertEquals("clock(7 + 8)", CalcSteps.snapNumbers("clock(7 + 2)", "It is 7 o'clock now. What will the clock show 8 hours later?"))
        assertEquals("clock(10 + 10)", CalcSteps.snapNumbers("clock(10 + 4)", "अभी 10 बजे हैं। 10 घंटे बाद कितने बजेंगे?"))
        assertEquals("clock(2 - 10)", CalcSteps.snapNumbers("clock(2 - 2)", "It is 2 o'clock now. What did the clock show 10 hours ago?"))
        assertEquals("Friday + 3", CalcSteps.snapNumbers("Friday + 2", "Today is Friday. What day is it after 3 days?"))
        assertEquals("710 - 40 - 80", CalcSteps.snapNumbers("710 - 40 - 80", "She had 710 and spent 40."))
        assertEquals("clock(5 + 2)", CalcSteps.snapNumbers("clock(5 + 2)", "It is 5 o'clock. 8 or 9 hours later?"))
    }

    @Test fun snapSumPutsBackMiscopiedNumbers() {
        val q = "Out of 4920 rupees, Komal spent 1255 rupees on a ticket and 1150 rupees on petrol. How many rupees remain?"
        assertEquals("4920 - 1255 - 1150", CalcSteps.snapSum("4920 - 1123 - 1155", q))
        assertEquals("6 * 140 + 210", CalcSteps.snapSum("6 * 120 + 210", "एक कप चाय 140 रुपये की है। किरण 6 कप चाय और 210 रुपये का समोसा लेती है।"))
        assertEquals("2 * 60", CalcSteps.snapSum("2 * 60", "How many minutes are there in 2 hours?"))
        assertEquals("clock(7 + 2)", CalcSteps.snapSum("clock(7 + 2)", "7 o'clock, 8 hours later"))
    }

    @Test fun generateSnapsOnlyTheFirstStep() {
        val q = "A box has 140 pens. 6 boxes and 210 more pens. How many pens?"
        val pieces = ArrayDeque(listOf("<<6 * 120=", " <<840 + 210=", " 1050 pens."))
        val out = CalcSteps.generate("Q: $q\nA:", question = q) { pieces.removeFirst() }
        assertTrue(out, out.startsWith("<<6 * 140=840>> <<840 + 210=1050>>"))
    }

    @Test fun orderChainFromTheFacts() {
        assertEquals(listOf("Preeti", "Alok", "Raju", "Suresh"),
            CalcSteps.orderChain("Raju is lighter than Suresh. Alok is lighter than Raju. Preeti is lighter than Alok. Who is the heaviest?"))
        assertEquals(listOf("निधि", "किरण", "सलमा"), CalcSteps.orderChain("किरण, सलमा से भारी है। निधि, किरण से भारी है। सबसे हल्का कौन है?"))
        assertEquals(null, CalcSteps.orderChain("A is taller than B. A is taller than C. Who is the tallest?"))
        assertEquals(null, CalcSteps.orderChain("A is taller than B. C is shorter than B. Who is the tallest?"))
    }

    @Test fun snapOrderUsesTheSolvedChain() {
        val q = "Preeti is stronger than Nisha. Gurpreet is stronger than Divya. Nisha is stronger than Gurpreet. Who is the strongest?"
        assertEquals("first(Preeti > Nisha > Gurpreet > Divya)", CalcSteps.snapOrder("first(Gurpreet > Nisha > Gurpreet > Divya)", q))
        assertEquals("last(समीर > हरीश > ज़ोया)", CalcSteps.snapOrder("last(समीर)", "हरीश, ज़ोया से हल्का है। समीर, हरीश से हल्का है। सबसे भारी कौन है?"))
    }

    @Test fun rebuildBrokenWeekdayAndClockSteps() {
        assertEquals("Ravivar + 20", CalcSteps.rebuildBroken("Rav@gmail(20 - 2)", "Ravivar ke 20 din baad kaun sa vaar hoga?"))
        assertEquals("Shanivar - 14", CalcSteps.rebuildBroken("Shan invoice 14", "Shanivar ke 14 din pehle kaun sa vaar tha?"))
        assertEquals("clock(12 - 10)", CalcSteps.rebuildBroken("clock(12 - 10:)", "Film 10 ghante chalke 12 baje khatam hui. Kitne baje shuru hui thi?"))
        assertEquals("clock(3 + 9)", CalcSteps.rebuildBroken("clock3: 9", "It is 3 o'clock now. What will the clock show 9 hours later?"))
        assertEquals("Friday + 3", CalcSteps.rebuildBroken("Friday + 3", "Today is Friday. What day is it after 3 days?"))
        assertEquals("Mon@ 3", CalcSteps.rebuildBroken("Mon@ 3", "Today is Friday. What day is it after 3 days?"))
    }

    @Test fun snapSumFixesANumberCopiedTwice() {
        val rows = "एक कक्षा में 6 कतारें हैं और हर कतार में 8 बच्चे हैं। कुल कितने बच्चे हैं?"
        assertEquals("6 * 8", CalcSteps.checkStep("6 * 6", rows, first = true))
        assertEquals("6 * 6", CalcSteps.checkStep("6 * 6", "A square has a side of 6 m. Find its area.", first = true))
        assertEquals("6 * 8", CalcSteps.checkStep("6 * 8", rows, first = true))
    }

    @Test fun snapSumPutsBackANumberFromNowhere() {
        val q = "131 people sat in a van. 68 got off. Then 163 more sat in it. How many are in it now?"
        assertEquals("131 - 68 + 163", CalcSteps.checkStep("131 - 77 + 163", q, first = true))
        assertEquals("171 / 19", CalcSteps.checkStep("17 / 19", "19 stamps fit in one tray. How many trays do 171 stamps need?", first = true))
        assertEquals("3 * 60", CalcSteps.checkStep("3 * 60", "Asha reads 3 hours a day for 5 days. How many minutes a day is that?", first = true))
        assertEquals("131 - 77", CalcSteps.checkStep("131 - 77", q))
    }

    @Test fun copyFinalJoinsASplitResult() {
        assertEquals("5 times 23. <<5 * 23=115>> The answer is 115.", CalcSteps.copyFinal("5 times 23. <<5 * 23=115>> The answer is 1 15."))
        assertEquals("<<200 + 20=220>> Yaani 220.", CalcSteps.copyFinal("<<200 + 20=220>> Yaani 2 20."))
        assertEquals("<<5 * 23=115>> It is 115 15.", CalcSteps.copyFinal("<<5 * 23=115>> It is 2 15."))
    }

    @Test fun fillLeftTakesAwayEveryAmount() {
        val q = "Asha has 450 rupees. She spends 120 on a bag and 75 on a book. How many rupees are left?"
        assertEquals("450 - 120 - 75", CalcSteps.checkStep("450 - 120", q, first = true))
        assertEquals("450 - 120 - 75", CalcSteps.checkStep("450 - 120 - 75", q, first = true))
        assertEquals("330 - 75", CalcSteps.checkStep("330 - 75", q))
        assertEquals("450 - 120", CalcSteps.checkStep("450 - 120", "Asha has 450 rupees. She earns 75 and spends 120. How many are left?", first = true))
        assertEquals("120 - 75", CalcSteps.checkStep("120 - 75", "A bag costs 120 and a book 75. How much more is the bag?", first = true))
    }

    @Test fun snapCompareFollowsTheQuestion() {
        assertEquals("9559 > 7438", CalcSteps.snapCompare("9559 < 7438", "Kya number 9559, number 7438 se zyada hai? Haan ya nahi batao."))
        assertEquals("1983 > 5719", CalcSteps.snapCompare("8319 > 5719", "Kya 1983 5719 se zyada hai?"))
        assertEquals("1857 < 789", CalcSteps.snapCompare("1857 > 789", "1857, 789 se chhota hai kya?"))
        assertEquals("1065 < 4239", CalcSteps.snapCompare("1065 > 4239", "क्या 1065, 4239 से छोटा है?"))
        assertEquals("5163 > 6325", CalcSteps.snapCompare("5163 > 6325", "5163 and 6325: is 5163 the bigger one?"))
        assertEquals("710 - 40", CalcSteps.snapCompare("710 - 40", "Is 710 more than 40?"))
    }

    @Test fun generateWritesAGarbledOrderStepFromTheFacts() {
        val q = "किरण, सलमा से भारी है। सलमा, दीपक से भारी है। सबसे हल्का कौन है?"
        val pieces = ArrayDeque(listOf("<<last(किरण > सलमा > \"मैं\" और \"राम\" सबसे हल्के हैं।", " सबसे हल्का दीपक है।"))
        val out = CalcSteps.generate("Q: $q\nA:", question = q) { pieces.removeFirst() }
        assertTrue(out, out.startsWith("<<last(किरण > सलमा > दीपक)=दीपक>>"))
        assertEquals("<<12 +", CalcSteps.generate("Q", question = "Ravi has 12 mangoes.") { "<<12 + " })
        assertEquals("last(किरण > सलमा > दीपक)", CalcSteps.snapOrder("first(निसंदेह) > nिसंदेह", q))
    }
}
