package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Test
import java.io.File

/** Search of the saved notes (NotesSearch.kt): the same cases as tests/test_notes_search.py. */
class NotesSearchTest {
    private val notes = listOf("Car parked on level 2, pillar B7", "दूध और ब्रेड लाना है", "wifi password is mango123",
        "Ravi ka birthday 12 March", "चाबी अलमारी के ऊपर रखी है", "buy medicines for papa", "papa ki dawai khatam",
        "milk for the weekend").mapIndexed { i, t -> Notes.Note(t, i.toLong()) }

    private val cases = listOf(
        Triple("find my note about parking", listOf("parking"), listOf("Car parked on level 2, pillar B7")),
        Triple("notes mein doodh dhundo", listOf("doodh"), listOf("दूध और ब्रेड लाना है")),
        Triple("मेरे नोट्स में चाबी ढूँढो", listOf("चाबी"), listOf("चाबी अलमारी के ऊपर रखी है")),
        Triple("वाईफाई पासवर्ड वाला नोट दिखाओ", listOf("वाईफाई", "पासवर्ड"), listOf("wifi password is mango123")),
        Triple("what did I note about the wifi password", listOf("wifi", "password"), listOf("wifi password is mango123")),
        Triple("do I have a note about Ravi's birthday", listOf("ravi", "birthday"), listOf("Ravi ka birthday 12 March")),
        Triple("find notes about medicine", listOf("medicine"), listOf("buy medicines for papa")),
        Triple("notes mein dawai dhundo", listOf("dawai"), listOf("papa ki dawai khatam")),
        Triple("search my notes for milk", listOf("milk"), listOf("milk for the weekend")),
        Triple("find my note about cats", listOf("cats"), emptyList()),
    )

    @Test fun keyIgnoresScriptAndSpelling() {
        for ((a, b) in listOf("doodh" to "दूध", "chaabi" to "चाबी", "parking" to "पार्किंग", "dawai" to "दवाई",
                "kal" to "कल", "coffee" to "कॉफी", "sabzi" to "सब्ज़ी", "main" to "मैं"))
            assertEquals("$a ~ $b", NotesSearch.key(a), NotesSearch.key(b))
        assertNotEquals(NotesSearch.key("chai"), NotesSearch.key("kai"))
    }

    @Test fun queryAndSearch() {
        for ((q, words, found) in cases) {
            assertEquals(q, words, NotesSearch.query(q))
            assertEquals(q, found, NotesSearch.search(notes, q).map { it.text })
        }
    }

    @Test fun newerFirstOnATie() {
        val n = listOf(Notes.Note("gas bill paid", 1), Notes.Note("gas bill due", 2))
        assertEquals(listOf("gas bill due", "gas bill paid"), NotesSearch.search(n, "find my note about the gas bill").map { it.text })
    }

    @Test fun plannerSearchAndPlainShow() {
        val kb = Knowledge(File("src/main/assets/knowledge.json").readText())
        val a = Agent({ "general_quirky" }, { kb.plan(it).mode }, { Calc.solve(it) })
        fun plan(q: String) = a.phonePlan(q).map { (it.tool ?: it.kind) to it.args }
        assertEquals(listOf("show_notes" to mapOf("query" to "timer")), plan("find my note about the timer"))
        assertEquals(listOf("show_notes" to mapOf("query" to "पार्किंग")), plan("पार्किंग वाला नोट दिखाओ"))
        assertEquals(listOf("show_notes" to mapOf("query" to "doodh")), plan("notes mein doodh dhundo"))
        assertEquals(listOf("show_notes" to emptyMap<String, Any?>()), plan("show my notes"))
        assertEquals(listOf("show_notes" to emptyMap<String, Any?>()), plan("What is on my shopping list?"))
        assertEquals("add_note", plan("make a note about the meeting")[0].first)
        assertEquals(listOf("set_timer", "show_notes"), plan("set a timer for 5 minutes and find my note about parking").map { it.first })
    }
}
