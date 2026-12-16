package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Learn mode, Practice, the paper answer sheet and progress: answer checking, line matching, steps and streaks. */
class LearnTest {
    private fun step(type: String, q: String, answer: String, accept: List<List<String>>, options: List<String> = emptyList(), lang: String = "en") =
        Learn.Step("s", 1, "Ch", lang, 1, "c", "A bit.", type, q, options, answer, accept, "hint", "explain")

    // ------------------------------------------------------------------ answers
    @Test fun mcqGoesByTheOptionNamed() {
        val s = step("mcq", "Which nutrient gives energy?", "Carbohydrates", listOf(listOf("carbohydrate", "carbs")),
            listOf("Carbohydrates", "Water", "Fibre"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "Carbohydrates"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "a"))                 // its letter
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "(A)"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(s, "water"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "I think carbohydrates"))
    }

    @Test fun mcqAnswerNamingSeveralOptionsIsAskedToPick() {
        val s = step("mcq", "Which word is the noun in 'Ramu has three goats'?", "goats", listOf(listOf("goats")), listOf("has", "three", "goats"))
        assertEquals(Learn.Verdict.PICK, Learn.judge(s, "Ramu has three goats"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "goats"))
        val l = Lesson("p", "T", "en", 1, "Ch", listOf(s)).answer("Ramu has three goats")
        assertEquals(Lesson.Kind.PICK, l.feedback!!.kind)
        assertEquals(0, l.tries)                                              // no try used
        assertTrue(l.waiting)
    }

    @Test fun mcqOptionsThatDifferOnlyByAnArticle() {
        val s = step("mcq", "Which is right?", "an orange", listOf(listOf("an orange")), listOf("an orange", "a orange", "an mango"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "an orange"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(s, "a orange"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(s, "an mango"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "A"))
    }

    @Test fun mcqMisreadOrMisheardOptionIsTheNearestOne() {
        val s = step("mcq", "Which gives energy?", "कार्बोहाइड्रेट", listOf(listOf("कार्बोहाइड्रेट")), listOf("कार्बोहाइड्रेट", "विटामिन", "खनिज लवण"), "hi")
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "काबोहाइड्रे"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(s, "विटामीन"))
        val n = step("mcq", "What is a web like?", "Like a net", listOf(listOf("net")), listOf("Like a net", "Like a ball", "Like a stick"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(n, "like anet"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(n, "like a bal"))
    }

    @Test fun mcqPartOfAnOption() {
        val s = step("mcq", "Where is -6?", "To the left of 0", listOf(listOf("left")), listOf("To the left of 0", "To the right of 0", "Exactly at 0"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "left"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(s, "right side"))
        val b = step("mcq", "Which has a line of symmetry?", "A butterfly", listOf(listOf("butterfly")), listOf("A butterfly", "The letter F", "The letter J"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(b, "butterfly"))
    }

    @Test fun mcqNumbersKeepTheirSign() {
        val s = step("mcq", "Which is colder?", "-3", listOf(listOf("-3")), listOf("3", "-3", "0"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(s, "−3"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(s, "3"))
        val p = step("mcq", "Perimeter?", "12 cm", listOf(listOf("12")), listOf("12 cm", "60 cm", "9 cm"))
        assertEquals(Learn.Verdict.RIGHT, Learn.judge(p, "12"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(p, "9 cm"))
    }

    @Test fun blankAndShortWords() {
        val b = step("blank", "Plants make food in their ____.", "leaves", listOf(listOf("leaf", "leaves")))
        assertTrue(Learn.right(b, "Leaves."))
        assertTrue(Learn.right(b, "in the leaves"))
        assertFalse(Learn.right(b, "roots"))
        val sh = step("short", "Name one feature of living things that a stone does not show.", "A stone does not grow.",
            listOf(listOf("grow", "breathe", "eat")))
        assertTrue(Learn.right(sh, "a stone does not grow"))
        assertTrue(Learn.right(sh, "It cannot breathe"))
    }

    @Test fun hindiDandaAndMatras() {
        val s = step("blank", "पौधे अपना भोजन ____ में बनाते हैं।", "पत्तियों", listOf(listOf("पत्ती", "पत्तियों", "पत्ते")), lang = "hi")
        assertTrue(Learn.right(s, "पत्तियों।"))                        // danda
        assertTrue(Learn.right(s, "पत्तियो"))                           // a spoken answer without the last matra
        assertTrue(Learn.right(s, "पत्तीयों में"))                       // long vowel for short
        assertFalse(Learn.right(s, "जड़"))
        val w = step("short", "पानी कहाँ जमता है?", "बर्फ़", listOf(listOf("बर्फ़", "बर्फ")), lang = "hi")
        assertTrue(Learn.right(w, "बर्फ"))                               // nukta
        assertTrue(Learn.right(w, "बरफ़"))
        val c = step("short", "चाँद", "चाँद", listOf(listOf("चाँद")), lang = "hi")
        assertTrue(Learn.right(c, "चांद"))                               // chandrabindu as anusvara
        assertTrue(Learn.right(step("short", "q", "पानी", listOf(listOf("पानी")), lang = "hi"), "पानि"))   // long vowel heard short
    }

    @Test fun numbersWithUnitsAndWords() {
        val s = step("short", "Perimeter of a 15 m by 9 m garden?", "48 m", listOf(listOf("48")))
        assertTrue(Learn.right(s, "48 m"))
        assertTrue(Learn.right(s, "48m"))
        assertTrue(Learn.right(s, "2 × (15 + 9) = 48 metres"))
        assertTrue(Learn.right(s, "४८ मीटर"))
        assertTrue(Learn.right(s, "forty eight"))
        assertTrue(Learn.right(s, "अड़तालीस"))
        assertFalse(Learn.right(s, "46 m"))
        assertFalse(Learn.right(s, "148"))
        assertFalse(Learn.right(s, "4.8"))
    }

    @Test fun numbersKeepSignAndFractionOrder() {
        val minus = step("short", "Temperature now?", "-3 °C", listOf(listOf("-3")))
        assertTrue(Learn.right(minus, "-3"))
        assertTrue(Learn.right(minus, "−3 °C"))
        assertTrue(Learn.right(minus, "-3°C"))
        assertTrue(Learn.right(minus, "minus three"))
        assertFalse(Learn.right(minus, "3"))
        assertFalse(Learn.right(minus, "3 °C"))
        val two = step("blank", "Start at -4 and add 6: ____", "2", listOf(listOf("2")))
        assertFalse(Learn.right(two, "-2"))
        assertTrue(Learn.right(two, "2"))
        val f = step("mcq", "Fraction eaten?", "3/8", listOf(listOf("3/8")), listOf("3/8", "5/8", "3/5"))
        assertEquals(Learn.Verdict.WRONG, Learn.judge(f, "8/3"))
        val half = step("short", "1/3 + 1/6?", "1/2", listOf(listOf("1/2", "3/6", "0.5")))
        assertTrue(Learn.right(half, "1/2")); assertTrue(Learn.right(half, "0.5")); assertTrue(Learn.right(half, "2/4"))
        assertFalse(Learn.right(half, "2/1"))
        assertEquals(-3.0, Answers.num("−3 °C")!!, 1e-9)
        assertNull(Answers.num("0 के बाईं ओर"))
        assertNull(Answers.num("2 × 3"))
        // subtraction is not a minus sign
        assertEquals(listOf(5.0, 3.0), Answers.numbers("5-3"))
    }

    @Test fun oppositeWordsNeverMatch() {
        assertFalse(PointCheck.found(listOf("अनवीकरणीय"), "नवीकरणीय"))
        assertFalse(PointCheck.found(listOf("नवीकरणीय"), "अनवीकरणीय"))
        assertFalse(PointCheck.found(listOf("happy"), "unhappy"))
        assertFalse(PointCheck.found(listOf("unhappy"), "happy"))
        assertFalse(PointCheck.found(listOf("renewable"), "non-renewable"))
        assertTrue(PointCheck.found(listOf("non-renewable"), "coal is non renewable"))
        assertTrue(PointCheck.found(listOf("renewable"), "solar energy is renewable"))
        assertFalse(Answers.ok(listOf(listOf("नवीकरणीय")), "अनवीकरणीय"))
    }

    // ------------------------------------------------------------------ lesson flow
    @Test fun lessonRightWrongThenRightWrongTwice() {
        val steps = listOf(
            step("blank", "q1 ____", "leaves", listOf(listOf("leaves"))),
            step("short", "q2", "48", listOf(listOf("48"))),
            step("mcq", "q3", "Water", listOf(listOf("water")), listOf("Water", "Sand", "Oil")))
        var l = Lesson("p", "T", "en", 1, "Ch", steps)
        l = l.answer("leaves"); assertEquals(Lesson.Kind.RIGHT, l.feedback!!.kind); l = l.next()
        l = l.answer("46"); assertEquals(Lesson.Kind.RETRY, l.feedback!!.kind); assertTrue(l.feedback!!.text.contains("hint"))
        l = l.answer("48"); assertEquals(Lesson.Kind.RIGHT, l.feedback!!.kind); l = l.next()
        l = l.answer("Sand"); assertEquals(Lesson.Kind.RETRY, l.feedback!!.kind)
        l = l.answer("Oil"); assertEquals(Lesson.Kind.REVEAL, l.feedback!!.kind); assertTrue(l.feedback!!.text.contains("Water"))
        l = l.next()
        assertTrue(l.done)
        assertEquals(2, l.stars)
        assertEquals(listOf("q2", "q3"), l.revisit.map { it.q })
        assertTrue(l.summary().contains("2 of 3"))
    }

    @Test fun praiseVariesInBothLanguages() {
        assertTrue((0 until 8).map { Learn.praise("en", it) }.toSet().size >= 6)
        assertTrue((0 until 8).map { Learn.praise("hi", it) }.all { it.any { c -> c in 'ऀ'..'ॿ' } })
    }

    // ------------------------------------------------------------------ steps made from chunks
    private val chunk = StudyPack.Chunk("c6sci_en_03_01", "Mindful Eating", "Nutrients", "en",
        "Food gives us nutrients. Carbohydrates in rice and roti give us energy. Proteins in dal build and repair the body. " +
            "Vitamins and minerals keep us healthy.", "nutrients carbohydrates protein proteins vitamins energy", "anulm_written", 3)
    private val other = StudyPack.Chunk("c6sci_en_04_01", "Exploring Magnets", "Poles", "en",
        "A magnet has a north pole and a south pole. Like poles repel and unlike poles attract.", "magnet poles attract repel", "anulm_written", 4)

    @Test fun fallbackStepsFromAChunk() {
        val st = Learn.fromChunks(listOf(chunk), listOf(chunk, other))
        assertTrue(st.size in 2..5)
        assertEquals("mcq", st.first().type)
        assertTrue(st.first().options.contains(st.first().answer))
        for (s in st) {
            assertEquals(1, Regex("____").findAll(s.q).count())
            assertFalse(s.q.replace("____", " ").split(' ').any { it.equals(s.answer, true) })   // never gives itself away
            assertTrue(s.bit.length <= 220)
            assertTrue(Learn.right(s, s.answer))
        }
        assertEquals(st.size, st.map { it.answer.lowercase() }.distinct().size)
    }

    @Test fun fallbackBlanksTheResultOfASum() {
        val (q, a) = Learn.blank("Its perimeter = 2 × (10 + 6) = 32 cm.", emptyList())!!
        assertEquals("32", a); assertEquals("Its perimeter = 2 × (10 + 6) = ____ cm.", q)
    }

    // ------------------------------------------------------------------ practice and the paper sheet
    @Test fun paperLabels() {
        assertEquals(1 to "Carbohydrates", Paper.label("1. Carbohydrates"))
        assertEquals(2 to "48 m", Paper.label("2) 48 m"))
        assertEquals(3 to "leaves", Paper.label("Q3 leaves"))
        assertEquals(3 to "leaves", Paper.label("Q.3: leaves"))
        assertEquals(4 to "पत्तियाँ", Paper.label("४. पत्तियाँ"))
        assertEquals(5 to "x", Paper.label("(5) x"))
        assertEquals(6 to "उत्तर", Paper.label("प्र.6 उत्तर"))
        assertEquals(1 to "sun", Paper.label("l. sun"))                    // a 1 read as l
        assertNull(Paper.label("2 × 23 = 46"))
        assertNull(Paper.label("= 2 × 24"))
        assertNull(Paper.label("0.875 is the answer"))
        assertNull(Paper.label("10 = 2 × 5"))
    }

    @Test fun paperSplitsAndCarriesOn() {
        val lines = listOf("Name: Asha", "1. Carbohydrates", "2) 2 × (15 + 9)", "= 2 × 24", "= 48 m", "Q3 leaves", "3. again")
        val by = Paper.split(lines, 3)
        assertEquals(listOf("Carbohydrates"), by[1])
        assertEquals(listOf("2 × (15 + 9)", "= 2 × 24", "= 48 m"), by[2])
        assertEquals(listOf("leaves", "3. again"), by[3])                 // a number seen again goes on the answer
    }

    @Test fun paperNumberWrittenCloseToTheAnswer() {
        // OCR reads "4. 9 x 9" written close as "4.9 x 9": question 4 when 4 comes next, else a decimal going on
        val by = Paper.split(listOf("1. 16", "2. 10", "3.9 cm", "4.9 x 9 = 81", "2.5 m more", "5.6 x 10 = 60"), 5)
        assertEquals(listOf("9 cm"), by[3])
        assertEquals(listOf("9 x 9 = 81", "2.5 m more"), by[4])
        assertEquals(listOf("6 x 10 = 60"), by[5])
    }

    @Test fun paperCheckMarksEachQuestion() {
        val qs = listOf(
            Practice.Q(1, "mcq", "Which gives energy?", listOf("Carbohydrates", "Water", "Fibre"), "Carbohydrates", listOf(listOf("carbohydrate")), 1, "a"),
            Practice.Q(2, "short", "Perimeter of 15 m by 9 m?", emptyList(), "48 m", listOf(listOf("48")), 2, "b",
                numbers = listOf(48.0), steps = listOf("2 × (15 + 9)", "= 2 × 24", "= 48 m")),
            Practice.Q(3, "short", "Why do we need protein?", emptyList(), "Dal; it builds the body.", emptyList(), 2, "c",
                points = listOf(listOf("dal", "egg", "milk"), listOf("build", "repair", "grow"))),
            Practice.Q(4, "blank", "Plants make food in ____.", emptyList(), "leaves", listOf(listOf("leaf", "leaves")), 1, "d"))
        val lines = listOf("1. b", "2. 2 × (15 + 9)", "= 2 × 23", "= 46 m", "3. eggs and milk", "4) leaves")
        val m = Paper.check(qs, lines, "en")
        assertEquals(listOf(0, 0, 1, 1), m.map { it.score })          // the slip is in the first worked line: no step marks
        assertTrue(m[0].note.contains("Water"))
        assertTrue(m[1].note.contains("2 × 23"))
        assertTrue(m[2].note.contains("build"))
        assertEquals(2 to 6, Practice.total(m))
        assertTrue(Paper.report(m, false).contains("Total: 2 / 6"))
    }

    @Test fun practiceFromAPage() {
        val lines = listOf("Chapter 6: Perimeter and Area", "Perimeter is the distance around a shape.", "To find it, add the lengths of all sides.",
            "Rectangle: perimeter = 2 × (length + breadth)", "Example: a card is 10 cm long and 6 cm wide.", "Its perimeter = 2 × (10 + 6) = 32 cm.",
            "All four sides of a square are equal.", "Square: perimeter = 4 × side", "Its perimeter = 4 × 15 = 60 cm.")
        val ss = Practice.pageSentences(lines)
        assertFalse(ss.any { it.startsWith("Chapter") })
        val qs = Practice.fromPage(lines, "en", null)
        assertTrue(qs.size >= 4)
        assertTrue(qs.any { it.answer == "32" })
        for (q in qs) assertEquals(q.marks, Practice.mark(q, q.answer, "en").score)
        assertEquals((1..qs.size).toList(), qs.map { it.no })
    }

    @Test fun practiceMarksPointsAndNumbers() {
        val pts = Practice.Q(1, "short", "Why protein?", emptyList(), "Dal builds the body.", emptyList(), 2, "x",
            points = listOf(listOf("dal", "egg"), listOf("build", "repair")))
        assertEquals(2, Practice.mark(pts, "Dal repairs the body", "en").score)
        assertEquals(1, Practice.mark(pts, "Dal", "en").score)
        val num = Practice.Q(2, "short", "6 × 7?", emptyList(), "42", listOf(listOf("42")), 1, "y", numbers = listOf(42.0))
        assertEquals(1, Practice.mark(num, "42", "en").score)
        assertEquals(0, Practice.mark(num, "", "en").score)
        assertEquals(3, Practice.stars(9, 10)); assertEquals(0, Practice.stars(1, 10))
    }

    // ------------------------------------------------------------------ progress and streaks
    @Test fun streakRules() {
        assertEquals(1, Progress.next(null, 0, 100))
        assertEquals(3, Progress.next(100, 3, 100))       // same day
        assertEquals(4, Progress.next(99, 3, 100))        // next day
        assertEquals(1, Progress.next(97, 3, 100))        // a gap
        assertEquals(3, Progress.current(99, 3, 100))     // yesterday: still alive today
        assertEquals(0, Progress.current(98, 3, 100))
    }

    private class Mem : Progress.Store { var s: String? = null; override fun read() = s; override fun write(s: String) { this.s = s } }

    @Test fun progressIsKeptAndBestScoresStay() {
        val mem = Mem()
        var t = 1_700_000_000_000L
        val p = Progress(mem) { t }
        p.learned("class6_maths", 6, 5, 5, 4, listOf("q2"))
        p.practised("class6_maths", 6, 7, 10)
        p.practised("class6_maths", 6, 5, 10)                 // a worse score does not replace the best
        val c = p.chapter("class6_maths", 6)
        assertEquals(5, c.stepsDone); assertEquals(70, c.bestPracticePct); assertEquals(4 + 2, c.stars)
        assertEquals(1, p.streakDays())
        t += 86_400_000L; p.studied()
        assertEquals(2, p.streakDays())
        t += 3 * 86_400_000L
        assertEquals(0, p.streakDays())
        val again = Progress(mem) { t }                       // read back from the store
        assertEquals(6, again.totalStars())
        assertEquals(1, again.subject("class6_maths").chaptersDone)
        assertTrue(again.version.value == 0 && p.version.value > 0)
    }
}
