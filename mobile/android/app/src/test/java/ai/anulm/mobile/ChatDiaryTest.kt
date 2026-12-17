package ai.anulm.mobile

import ai.anulm.sdk.memory.MemoryStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

/** Past chats as diary lines (StudyMemory.chatted / pastChats): by date and by topic. Words-only (no model here). */
class ChatDiaryTest {
    private var clock = 1_765_000_000_000L
    private val day = 24L * 3600 * 1000
    private fun memory(): StudyMemory {
        val f = Files.createTempDirectory("cd").toFile().resolve("memory.json")
        return StudyMemory(MemoryStore(f, now = { clock }), now = { clock })
    }

    @Test fun noChatsSavedLeavesItToTheChatFiles() {
        assertNull(memory().pastChats("what did I ask yesterday?", emptyList(), hi = false))
    }

    @Test fun byDayAndByTopic() {
        val m = memory()
        m.chatted(1, "चुंबक के कितने ध्रुव होते हैं?", at = clock - day)
        m.chatted(2, "What is photosynthesis?", at = clock - day)
        m.chatted(3, "भिन्न को कैसे जोड़ते हैं?", at = clock)
        val y = m.pastChats("मैंने कल क्या पूछा था?", emptyList(), hi = true)!!
        assertTrue(y, y.startsWith("कल तुमने यह पूछा:"))
        assertTrue(y, y.contains("चुंबक") && y.contains("photosynthesis") && !y.contains("भिन्न"))
        val t = m.pastChats("what did I ask today?", emptyList(), hi = false)!!
        assertTrue(t, t.contains("भिन्न") && !t.contains("चुंबक"))
        val about = m.pastChats("did we talk about photosynthesis before?", listOf("photosynthesis"), hi = false)!!
        assertTrue(about, about.startsWith("You asked about \"photosynthesis\":") && about.contains("What is photosynthesis?"))
        val none = m.pastChats("did we talk about volcanoes?", listOf("volcanoes"), hi = false)!!
        assertEquals("Nothing about \"volcanoes\" in past chats.", none)
    }

    @Test fun oneLinePerChatAndDeletesFollowTheChat() {
        val m = memory()
        m.chatted(7, "What is a magnet?")
        m.chatted(7, "What is a magnet?")              // the same chat saved again after its next answer
        assertEquals(1, m.store.all(MemoryStore.Kind.EPISODE).size)
        m.chatted(8, "📷")                               // a photo with no words: not kept
        assertEquals(1, m.store.all(MemoryStore.Kind.EPISODE).size)
        m.chatGone(7)
        assertEquals(0, m.store.size())
        m.chatted(9, "a"); m.chatted(10, "b"); m.learned("Science", "विज्ञान", 4, "Magnets", "चुंबक", 3, 5, 2)
        m.chatsGone()
        assertEquals(1, m.store.size())                 // the study line stays
    }

    @Test fun backfillOnceAndStudyDiaryStaysStudyOnly() {
        val m = memory()
        assertEquals(2, m.backfillChats(listOf(Triple(1L, "What is a magnet?", clock), Triple(2L, "📷", clock), Triple(3L, "Why is the sky blue?", clock))))
        assertEquals(0, m.backfillChats(listOf(Triple(1L, "What is a magnet?", clock))))
        // "what did I study today?" lists study, not chats
        val d = m.reply("what did I study today?", hi = false)!!
        assertTrue(d, d.startsWith("Nothing studied today"))
        // the memory screen shows the chat lines in their own section ("Questions you asked"), study lines apart
        val (_, diary) = m.entries(hi = false)
        assertTrue(diary.any { it.chat && it.text == "Why is the sky blue?" })
        m.learned("Science", "विज्ञान", 4, "Magnets", "चुंबक", 3, 5, 2)
        assertEquals(1, m.entries(hi = false).second.count { !it.chat })
    }

    @Test fun askingAboutChatsIsNotListedAsAChat() {
        val m = memory()
        m.chatted(1, "What is a magnet?", at = clock)
        m.chatted(2, "what did I ask today?", at = clock)
        val t = m.pastChats("what did I ask today?", emptyList(), hi = false)!!
        assertTrue(t, t.contains("magnet"))
        assertFalse(t, t.contains("what did I ask"))
    }

    @Test fun theTutorAnswersChatQuestionsItself() {
        val m = memory()
        assertEquals("No past chats are saved yet.", m.reply("did we talk about volcanoes before?", hi = false))
        m.chatted(1, "What is a magnet?", at = clock)
        assertTrue(m.reply("what did I ask today?", hi = false)!!.contains("What is a magnet?"))
        assertTrue(m.reply("मैंने आज क्या पूछा?", hi = true)!!.startsWith("आज तुमने यह पूछा:"))
        assertTrue(m.reply("maine aaj kya pucha?", hi = true)!!.contains("magnet"))
        assertEquals("Nothing about \"volcanoes\" in past chats.", m.reply("did we talk about volcanoes before?", hi = false))
        // study questions are still not memory
        for (q in listOf("What is a magnet?", "प्रश्न 3 में क्या पूछा गया है?", "चुंबक के बारे में बताओ"))
            assertNull(q, m.reply(q, hi = q.any { it in 'ऀ'..'ॿ' }))
    }

    @Test fun theSameQuestionIsListedOnce() {
        val m = memory()
        for (i in 1L..5L) m.chatted(i, "What is a magnet?", at = clock - i)
        m.chatted(6, "what is a magnet", at = clock)
        val t = m.pastChats("what did I ask today?", emptyList(), hi = false)!!
        assertEquals(t, 1, t.lines().count { it.startsWith("• ") })
        val a = m.pastChats("did we talk about magnets?", listOf("magnets"), hi = false)!!
        assertEquals(a, 1, a.lines().count { it.startsWith("• ") })
    }
}
