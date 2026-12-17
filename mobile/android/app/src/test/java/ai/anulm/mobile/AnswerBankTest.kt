package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The answer bank, the best-sentence fallback and the live/clock guard (AnswerBank.kt), on the real Class 6 packs.
 *  The questions here are our own rewordings, written for this test; none is from a private eval. */
class AnswerBankTest {
    private val packs = File("src/main/assets/packs").listFiles { f -> f.name.startsWith("class6_") && f.name.endsWith(".pack") }!!
        .sortedBy { it.name }.map { f -> f.inputStream().use { StudyPack.read(it) } }
    private fun pack(s: String) = packs.first { it.id == "class6_$s" }
    private fun langOf(q: String) = if (q.any { it in 'ऀ'..'ॿ' }) "hi" else "en"

    /** The best row over all packs, as Assistant.fromBank picks it. */
    private fun match(q: String, ps: List<StudyPack> = packs): AnswerBank.Match? =
        ps.mapNotNull { p -> AnswerBank.best(q, langOf(q), p.bank) }.maxByOrNull { it.score }

    // question -> a piece of the bank question it must match
    private val close = listOf(
        "What happens when we break a magnet into two pieces?" to "break",
        "why should we keep a compass away from iron things" to "compass",
        "Is a woollen sweater warm because it makes heat?" to "sweater",
        "In the fraction 3/8 what do 3 and 8 tell us" to "3/8",
        "which two continents are called Eurasia" to "Eurasia",
        "what does perseverance mean" to "perseverance",
        "चुंबक को बीच से तोड़ दें तो क्या होगा" to "तोड़",
        "यात्रा वृत्तांत किसे कहते हैं" to "यात्रा",
        "टीम भावना का क्या मतलब है" to "टीम भावना",
        "डिजिटल तापमापी के क्या फायदे हैं" to "डिजिटल",
    )
    private val far = listOf(
        "What is the capital of France?", "Who is the Prime Minister of India?", "भारत की राजधानी क्या है?",
        "How many legs does a spider have?", "मेरा नाम क्या है?", "What colour is the sky at night?",
        "Find the perimeter of a rectangle 13 cm long and 11 cm wide", "5 रोटियाँ 4 बच्चों में बाँटनी हैं, हर बच्चे को कितनी मिलेगी?",
        "Who won the battle of Panipat?", "What is a black hole?", "how do airplanes fly",
    )

    @Test fun report() {
        val out = StringBuilder()
        for ((q, _) in close) out.append("CLOSE $q -> ${match(q)?.let { "%.2f %s".format(it.score, it.qa.question) }}\n")
        for (q in far) out.append("FAR $q -> ${match(q)?.let { "%.2f %s".format(it.score, it.qa.question) }}\n")
        File("build/answer_bank_report.txt").writeText(out.toString())
    }

    @Test fun closeQuestionsGetTheirBankAnswer() {
        for ((q, want) in close) {
            val m = match(q)
            assertNotNull("no match for: $q", m)
            assertTrue("$q -> ${m!!.qa.question}", m.qa.question.contains(want, ignoreCase = true))
        }
    }

    @Test fun otherQuestionsGetNone() {
        for (q in far) assertNull("$q -> ${match(q)?.qa?.question}", match(q))
    }

    @Test fun everyBankQuestionFindsItself() {
        var n = 0; var self = 0
        for (p in packs) for (r in p.bank) {
            val m = AnswerBank.best(r.question, r.lang, p.bank) ?: continue
            n++; if (m.qa.question == r.question) self++
        }
        val all = packs.sumOf { it.bank.size }
        assertTrue("bank rows $all", all > 4000)
        assertTrue("matched $n of $all", n >= all * 0.95)
        assertTrue("self $self of $n", self >= n * 0.95)
    }

    @Test fun anExampleFromAChapter() {
        val sci = pack("science")
        val ch = sci.chunks.first { it.lang == "en" && it.chapter.contains("Magnet") }
        val en = AnswerBank.forChapter("Give me an example from ${ch.chapter}", "en", sci.bank, ch.chapterNo, ch.chapter)
        assertNotNull(en); assertTrue(en!!.chapterLevel); assertEquals(ch.chapterNo, en.qa.chapterNo)
        val hiCh = sci.chunks.first { it.lang == "hi" && it.chapterNo == ch.chapterNo }
        val hi = AnswerBank.forChapter("${hiCh.chapter} का एक उदाहरण दो", "hi", sci.onlyChapter(ch.chapterNo).bank, ch.chapterNo, hiCh.chapter)
        assertNotNull(hi); assertEquals("hi", hi!!.qa.lang)
        assertNull("a real question is not chapter-level",
            AnswerBank.forChapter("Give an example of a magnetic material from ${ch.chapter}", "en", sci.bank, ch.chapterNo, ch.chapter))
        assertNull(AnswerBank.forChapter("${ch.chapter}", "en", sci.bank, ch.chapterNo, ch.chapter))
    }

    @Test fun bestSentences() {
        val t = "Magnets pull iron. A magnet has two poles, north and south. Like poles repel and unlike poles attract. " +
            "For example, a fridge magnet sticks to the steel door. Magnets are used in compasses."
        assertEquals("A magnet has two poles, north and south. Like poles repel and unlike poles attract.",
            AnswerBank.sentences("Which poles repel?", t))
        assertTrue(AnswerBank.sentences("What are the poles of a magnet?", t).contains("two poles"))
        assertTrue(AnswerBank.sentences("Give an example of magnets", t).contains("fridge"))
        assertEquals("Magnets pull iron. A magnet has two poles, north and south.", AnswerBank.sentences("zzz qqq", t))
        assertEquals("एक। दो।", AnswerBank.sentences("तीन", "एक। दो।"))
        assertEquals(AnswerBank.Ask.EXAMPLE, AnswerBank.ask("चुंबकों की खोज का एक उदाहरण दो"))
        assertEquals(AnswerBank.Ask.EXPLAIN, AnswerBank.ask("Explain magnets in simple words"))
        assertEquals(AnswerBank.Ask.FACT, AnswerBank.ask("What is the unit of current?"))
    }

    @Test fun liveQuestionsAreRefused() {
        for (q in listOf("आज क्रिकेट मैच कौन जीता?", "Who won the match today?", "What is the weather today?", "aaj ka mausam kaisa hai",
                "latest news", "आज की खबर सुनाओ", "आज सोने का भाव क्या है?", "What's the score now?", "कल का मैच कौन जीता"))
            assertTrue(q, LiveGuard.isLive(q))
        for (q in listOf("मौसम क्या होता है?", "Who won the battle of Plassey?", "भारत ने पहला क्रिकेट विश्व कप कब जीता?",
                "Today Ravi bought 3 pens at a price of 5 rupees each. How much did he pay?",
                "आज हमने कक्षा में मौसम के बारे में पढ़ा, मौसम क्या है?", "What is the price of 4 pens if one costs 6 rupees?",
                "कलम का दाम 10 रुपये है तो 3 कलम का दाम?", "Now explain what a magnet is", "What is a cricket bat made of?"))
            assertFalse(q, LiveGuard.isLive(q))
    }

    @Test fun clockQuestions() {
        for (q in listOf("what time is it", "What's the time?", "आज कौन सा दिन है?", "कितने बजे हैं", "आज की तारीख क्या है", "what is the date today"))
            assertTrue(q, LiveGuard.isClock(q))
        for (q in listOf("दिन और रात कैसे होते हैं?", "What is the time taken by the Earth to turn once?", "What day do we celebrate Republic Day?"))
            assertFalse(q, LiveGuard.isClock(q))
        val d = java.util.GregorianCalendar(2026, 11, 16, 21, 40).time
        assertEquals("It is 21:40 now. Today is Wednesday, 16 December 2026 (from the phone's clock).", LiveGuard.clockReply(false, d))
        assertTrue(LiveGuard.clockReply(true, d), LiveGuard.clockReply(true, d).startsWith("अभी 21:40 बजे हैं। आज"))
    }

    /** Our own rewordings and off-topic questions (edtech/packs/vectors/qa_paraphrases.jsonl) with their query
     *  vectors made on the PC by the phone's model (qa_bench.py fixture): keyword match first, then meaning, as
     *  Assistant.fromBank does. */
    private class Para(val q: String, val want: String?, val lang: String, val vec: FloatArray)
    private val paras by lazy {
        javaClass.classLoader!!.getResourceAsStream("qa_paraphrase_vecs.jsonl")!!.bufferedReader(Charsets.UTF_8).readLines()
            .filter { it.isNotBlank() }.map { org.json.JSONObject(it) }.map { o ->
                val a = o.getJSONArray("vec")
                Para(o.getString("q"), o.optString("id").takeIf { !o.isNull("id") && it.isNotEmpty() }, o.getString("lang"),
                    FloatArray(a.length()) { a.getDouble(it).toFloat() })
            }
    }
    private fun bankMatch(p: Para): AnswerBank.Match? =
        packs.mapNotNull { pk -> AnswerBank.best(p.q, p.lang, pk.bank) }.maxByOrNull { it.score }
            ?: packs.mapNotNull { pk -> pk.bankEmbedding?.let { e -> AnswerBank.byMeaning(p.q, p.vec, p.lang, pk.bank, e) } }
                .maxByOrNull { it.score }

    @Test fun packsCarryBankVectors() {
        for (p in packs) {
            assertNotNull("${p.id} has no qa_embedding", p.bankEmbedding)
            assertTrue("${p.id}: a bank row without a vector", p.bank.all { it.vec?.size == p.bankEmbedding!!.dims })
        }
    }

    @Test fun meaningFindsRewordings() {
        val out = StringBuilder()
        var right = 0; var wrong = 0; var farTaken = 0
        for (p in paras) {
            val m = bankMatch(p)
            out.append("${if (p.want == null) "FAR" else "CLOSE"} ${p.q} -> ${m?.let { "%.3f %s %s".format(it.score, it.qa.id, it.qa.question.take(70)) }}\n")
            if (p.want == null) { if (m != null) farTaken++ }
            else if (m?.qa?.id == p.want) right++ else if (m != null) wrong++
        }
        File("build/answer_bank_meaning_report.txt").writeText(out.toString() + "right $right wrong $wrong far taken $farTaken\n")
        val close = paras.count { it.want != null }
        assertEquals("a rewording matched the wrong bank question:\n$out", 0, wrong)
        assertTrue("only $right of $close rewordings found:\n$out", right >= 19)
        assertTrue("$farTaken off-topic questions answered from the bank:\n$out", farTaken <= 1)
    }

    @Test fun meaningRules() {
        val p = pack("science")
        val e = p.bankEmbedding!!
        val row = p.bank.first { it.lang == "en" && AnswerBank.numbers(it.question).isEmpty() }
        // its own vector finds it
        assertEquals(row.id, AnswerBank.byMeaning(row.question, row.vec!!, "en", p.bank, e)?.qa?.id)
        // another language: no match from this row
        assertTrue(AnswerBank.byMeaning(row.question, row.vec, "hi", p.bank, e)?.qa?.id != row.id)
        // a number the bank question does not have: not this row
        assertTrue(AnswerBank.byMeaning(row.question + " 987", row.vec, "en", p.bank, e)?.qa?.id != row.id)
        // a vector far from every row: nothing
        val far = FloatArray(e.dims).also { it[0] = 1f }
        val m = AnswerBank.byMeaning("zzz", far, "en", p.bank, e)
        assertTrue(m == null || m.score >= e.minCosine)
    }
}
