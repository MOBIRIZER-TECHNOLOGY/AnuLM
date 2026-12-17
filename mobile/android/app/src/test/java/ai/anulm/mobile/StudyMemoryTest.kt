package ai.anulm.mobile

import ai.anulm.sdk.memory.MemoryStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

/** The study app's memory (StudyMemory): facts, the study diary, forgetting. Words-only search (no model here). */
class StudyMemoryTest {
    private var clock = 1_765_000_000_000L          // a fixed "now"; days are moved by hand
    private val day = 24L * 3600 * 1000
    private lateinit var file: java.io.File
    private fun memory(): StudyMemory {
        file = Files.createTempDirectory("sm").toFile().resolve("memory.json")
        return StudyMemory(MemoryStore(file, now = { clock }), now = { clock })
    }

    @Test fun rememberAndAskBack() {
        val m = memory()
        val saved = m.reply("याद रखना कि मेरी परीक्षा 20 मार्च को है", hi = true)
        assertNotNull(saved); assertTrue(saved!!, saved.contains("मेरी परीक्षा 20 मार्च को है"))
        assertEquals("तुमने बताया था: मेरी परीक्षा 20 मार्च को है", m.reply("मेरी परीक्षा कब है?", hi = true))
        m.reply("Remember that my best friend is Riya", hi = false)
        assertEquals("You told me: my best friend is Riya", m.reply("Who is my best friend?", hi = false))
    }

    @Test fun studyQuestionsAreNotMemory() {
        val m = memory()
        m.reply("याद रखना कि मेरी परीक्षा 20 मार्च को है", hi = true)
        for (q in listOf("चुंबक के कितने ध्रुव होते हैं?", "What is a magnet?", "मुझे भिन्न समझाओ", "Explain photosynthesis to me",
                         "what is 25 times 4"))
            assertNull(q, m.reply(q, hi = q.any { it in 'ऀ'..'ॿ' }))
    }

    @Test fun ownQuestionsWithNothingSavedAreNotGuessed() {
        val m = memory()
        assertEquals("यह मुझे अभी नहीं पता। बताना हो तो ऐसे बोलो: याद रखना कि …", m.reply("मेरा नाम क्या है?", hi = true))
        assertTrue(m.reply("When is my exam?", hi = false)!!.startsWith("I don't know that yet"))
        // about the lesson, or long: not a question about the child
        assertNull(m.reply("मेरी किताब के पाठ 4 में क्या है?", hi = true))
        assertNull(m.reply("what is the meaning of my in this sentence", hi = false))
    }

    @Test fun memoryScreenListsDeletesAndRestores() {
        val m = memory()
        m.reply("याद रखना कि मेरी परीक्षा 20 मार्च को है", hi = true)
        clock += 1000
        m.reply("Remember that my best friend is Riya", hi = false)
        m.learned("Class 6 Science", "कक्षा 6 विज्ञान", 4, "Exploring Magnets", "चुंबकों की खोज", 8, 10, 2)
        var (facts, diary) = m.entries(hi = true)
        assertEquals(listOf("my best friend is Riya", "मेरी परीक्षा 20 मार्च को है"), facts.map { it.text })   // newest first
        assertEquals(listOf("कक्षा 6 विज्ञान · चुंबकों की खोज — 10 में से 8 कदम"), diary.map { it.text })
        assertTrue(facts.all { it.fact } && diary.none { it.fact })
        assertEquals("Class 6 Science · Exploring Magnets — 8 of 10 steps", m.entries(hi = false).second.single().text)

        // delete one, then undo: the same line comes back, the same day; the diary line keeps updating in place
        val gone = m.forget(facts[1].id)!!
        assertEquals(listOf("my best friend is Riya"), m.entries(true).first.map { it.text })
        assertNull(m.reply("मेरी परीक्षा कब है?", hi = true)?.takeIf { it.startsWith("तुमने बताया था") })
        m.restore(gone)
        assertEquals("तुमने बताया था: मेरी परीक्षा 20 मार्च को है", m.reply("मेरी परीक्षा कब है?", hi = true))
        val d = m.forget(diary[0].id)!!; m.restore(d)
        m.learned("Class 6 Science", "कक्षा 6 विज्ञान", 4, "Exploring Magnets", "चुंबकों की खोज", 10, 10, 3)
        assertEquals(1, m.entries(true).second.size)
        assertNull(m.forget(987654))

        // delete everything: facts and diary; the file stays readable
        assertEquals(3, m.forgetAll())
        m.entries(true).let { (f, dd) -> assertTrue(f.isEmpty() && dd.isEmpty()) }
        assertEquals(0, StudyMemory(MemoryStore(file, now = { clock })).entries(true).let { it.first.size + it.second.size })
    }

    @Test fun diaryByDay() {
        val m = memory()
        clock -= day
        m.learned("Class 6 Science", "कक्षा 6 विज्ञान", 4, "Exploring Magnets", "चुंबकों की खोज", 3, 10, 1)
        m.learned("Class 6 Science", "कक्षा 6 विज्ञान", 4, "Exploring Magnets", "चुंबकों की खोज", 8, 10, 2)   // same day: one line
        clock += day
        m.practised("Class 6 Maths", "कक्षा 6 गणित", 2, "Lines and Angles", "रेखाएँ और कोण", 4, 5)
        val y = m.reply("मैंने कल क्या पढ़ा?", hi = true)!!
        assertTrue(y, y.contains("चुंबकों की खोज") && y.contains("10 में से 8 कदम") && !y.contains("गणित"))
        assertEquals(1, y.lines().count { it.startsWith("•") })
        val t = m.reply("What did I study today?", hi = false)!!
        assertTrue(t, t.contains("Lines and Angles practice — 4 of 5 right") && !t.contains("Magnets"))
        val none = memory().reply("what did I study yesterday?", hi = false)!!
        assertTrue(none, none.startsWith("Nothing studied yesterday"))
    }

    @Test fun forgetting() {
        val m = memory()
        m.reply("remember that my exam is on 20 March", hi = false)
        m.reply("remember that my bus comes at 7", hi = false)
        assertTrue(m.reply("forget that my bus comes at 7", hi = false)!!.contains("bus"))
        assertEquals(listOf("my exam is on 20 March"), m.store.all(MemoryStore.Kind.FACT).map { it.text })
        m.learned("Class 6 Science", "कक्षा 6 विज्ञान", 4, "Exploring Magnets", "चुंबकों की खोज", 3, 10, 1)
        assertTrue(m.reply("सब कुछ भूल जाओ", hi = true)!!.contains("1"))
        assertEquals(0, m.store.all(MemoryStore.Kind.FACT).size)
        assertEquals(1, m.store.all(MemoryStore.Kind.EPISODE).size)   // the diary stays
    }

    @Test fun aQuestionAskedAgainIsOneLineWithEveryCopy() {
        val m = memory()
        m.chatted(1, "What is a magnet?", at = 1_000L)
        m.chatted(2, "what is a  magnet", at = 2_000L)
        m.chatted(3, "Why do plants need sunlight?", at = 3_000L)
        val asked = m.entries(hi = false).second.filter { it.chat }
        assertEquals(listOf("Why do plants need sunlight?", "what is a magnet"), asked.map { it.text })
        assertEquals(2, asked[1].times)
        asked[1].ids.forEach { m.forget(it) }
        assertEquals(listOf("Why do plants need sunlight?"), m.entries(hi = false).second.filter { it.chat }.map { it.text })
    }
}
