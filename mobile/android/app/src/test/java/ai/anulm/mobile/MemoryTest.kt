package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/** Memory of contacts, facts and past chats (Memory.kt): the same cases as tests/test_memory.py. */
class MemoryTest {
    private val kb = Knowledge(File("src/main/assets/knowledge.json").readText())
    private val a = Agent({ "general_quirky" }, { kb.plan(it).mode }, { Calc.solve(it) })
    private fun plan(q: String) = a.phonePlan(q).map { (it.tool ?: it.kind) to it.args }

    @Test fun saveContact() {
        for ((q, name, number) in listOf(
            Triple("remember Ravi's number is 98765 43210", "Ravi", "9876543210"),
            Triple("रवि का नंबर 9876543210 सेव करो", "रवि", "9876543210"),
            Triple("mummy ka number 9812345678 yaad rakho", "mummy", "9812345678"),
            Triple("save 9876543210 as Ravi Kumar", "Ravi Kumar", "9876543210"),
            Triple("Please save Sunita's mobile number 9988776655", "Sunita", "9988776655"),
            Triple("मेरी दीदी का नंबर 9123456789 याद रखो", "दीदी", "9123456789")))
            assertEquals(q, listOf("save_contact" to mapOf("name" to name, "number" to number)), plan(q))
    }

    @Test fun factsAreNotes() {
        for ((q, text) in listOf(
            "remember that the gas was refilled on the 10th" to "the gas was refilled on the 10th",
            "याद रखना कि चाबी अलमारी में है" to "चाबी अलमारी में है",
            "car ki chaabi drawer mein hai, yaad rakhna" to "car ki chaabi drawer mein hai",
            "keep in mind that papa's BP medicine is at 9 pm" to "papa's BP medicine is at 9 pm"))
            assertEquals(q, listOf("add_note" to mapOf("text" to text)), plan(q))
        assertEquals("set_reminder", plan("remind me to call mom at 5 pm")[0].first)
    }

    private val chats = listOf(
        Memory.Chat(1, listOf(Memory.Turn(true, "How do I apply for a PAN card?"), Memory.Turn(false, "Apply on the NSDL site."))),
        Memory.Chat(2, listOf(Memory.Turn(true, "बिजली बिल कैसे भरें?"), Memory.Turn(false, "ऐप से"))),
        Memory.Chat(3, listOf(Memory.Turn(true, "gas cylinder kaise book kare"), Memory.Turn(false, "app se"))))

    @Test fun searchChats() {
        for ((q, query, found) in listOf(
            Triple("what did I ask about the PAN card last time", "pan card", listOf("How do I apply for a PAN card?")),
            Triple("पिछली बातचीत में बिजली बिल ढूँढो", "बिजली बिल", listOf("बिजली बिल कैसे भरें?")),
            Triple("pehle maine gas ke baare mein kya pucha tha", "gas", listOf("gas cylinder kaise book kare")),
            Triple("search my chats for passport", "passport", emptyList()))) {
            assertEquals(q, listOf("search_chats" to mapOf("query" to query)), plan(q))
            assertEquals(q, found, Memory.searchChats(chats, q).map { it.question })
        }
    }

    @Test fun theQuestionAskedNowIsLeftOut() {
        val c = listOf(Memory.Chat(1, listOf(Memory.Turn(true, "what did I ask about gas"))))
        assertEquals(emptyList<Memory.ChatHit>(), Memory.searchChats(c, "what did I ask about gas"))
    }

    @Test fun matchContacts() {
        val people = listOf(Memory.Person("Ravi Kumar", "1"), Memory.Person("Ravindra", "2"), Memory.Person("रवि", "3"),
            Memory.Person("Maa", "4"), Memory.Person("Bhaiya Delhi", "5"))
        for ((name, found) in listOf("Ravi" to listOf("Ravi Kumar", "रवि"), "रवि" to listOf("रवि", "Ravi Kumar"),
                "mummy" to listOf("Maa"), "मम्मी" to listOf("Maa"), "Ravindra" to listOf("Ravindra"), "Sunita" to emptyList(),
                "मेरे भाई" to listOf("Bhaiya Delhi")))
            assertEquals(name, found, Memory.matchContacts(people, name).map { it.name })
    }

    @Test fun plainCommandsUnchanged() {
        assertEquals(listOf("call" to mapOf("number" to "9876543210")), plan("call 9876543210"))
        assertEquals("answer", plan("How do I apply for a PAN card?")[0].first)
    }
}
