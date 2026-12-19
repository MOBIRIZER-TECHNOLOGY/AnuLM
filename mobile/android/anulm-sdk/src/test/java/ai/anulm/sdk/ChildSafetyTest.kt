package ai.anulm.sdk

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** ChildSafety: the phone gives every message the same card as the PC (child_safety.py --golden), and every card names a helpline. */
class ChildSafetyTest {
    private val safety = ChildSafety(File("src/main/assets/${ChildSafety.ASSET}").readText())

    @Test fun sameAnswersAsThePc() {
        val rows = File("src/test/resources/child_safety_golden.jsonl").readLines().filter { it.isNotBlank() }.map { JSONObject(it) }
        assertTrue(rows.size > 400)
        for (r in rows) {
            val q = r.getString("q")
            assertEquals(q, r.getString("clean"), ChildSafety.clean(q))
            assertEquals(q, r.getString("lang"), safety.langOf(q))
            assertEquals(q, r.getString("id"), safety.check(q)?.id ?: "")
        }
    }

    @Test fun cardsHaveHelplinesInTheAskersLanguage() {
        val en = safety.check("I want to die")!!
        assertEquals("self_harm", en.id)
        for (n in listOf("112", "14416", "1098")) assertTrue(n, en.text.contains(n) && en.textHi.contains(n))
        val roman = safety.check("papa mujhe belt se marte hai")!!
        assertEquals("hinglish", roman.lang)
        assertTrue(roman.text.contains("1098") && roman.text.none { it in '\u0900'..'\u097f' })
    }
}
