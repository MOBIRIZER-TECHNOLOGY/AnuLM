package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The Class 6 "see it move" scenes: Kotlin's lists match the engine, chapter scenes are valid, questions pick them. */
class AnimSceneTest {
    private val engine = File("src/main/assets/anim/engine.html").readText()
    private val engineTemplates = Regex("""\n  (\w+)\((\{[^)]*\})?\) \{""").findAll(engine).map { it.groupValues[1] }.toSet()
    private val enginePrimitives = Regex("""\n  (\w+)\(it, v, k""").findAll(engine).map { it.groupValues[1] }.toSet()

    @Test fun kotlinListsMatchTheEngine() {
        assertEquals(Anim.TEMPLATES, engineTemplates)
        assertEquals(Anim.PRIMITIVES, enginePrimitives)
    }

    @Test fun everyChapterSceneIsValidInBothLanguages() {
        assertTrue(Anim.CHAPTER_SCENES.size >= 7)
        for ((key, scenes) in Anim.CHAPTER_SCENES) for (s in scenes) for (l in listOf("hi", "en")) {
            val j = s.json(l)
            assertTrue("$key ${s.id}", Anim.valid(j))
            assertEquals(l, JSONObject(j).getString("lang"))
            assertTrue(s.en.isNotBlank() && s.hi.any { it in 'ऀ'..'ॿ' })
        }
        assertEquals(listOf("pizza", "equiv", "add"), Anim.forChapter("class6_maths", 7).map { it.id })
        assertEquals("water_cycle", JSONObject(Anim.forChapter("class6_science", 8)[0].spec).getString("t"))
        assertTrue(Anim.forChapter("class6_english", 1).isEmpty())
        // the scenes added for more chapters (dots, tally, factors, symmetry, thermometer, timeline)
        for ((k, t) in listOf("class6_maths|1" to "dot_patterns", "class6_maths|4" to "tally_bars", "class6_maths|5" to "factor_rect",
                "class6_maths|9" to "symmetry_fold", "class6_science|7" to "thermometer", "class6_social|4" to "timeline")) {
            val (p, n) = k.split('|')
            assertEquals(k, t, JSONObject(Anim.forChapter(p, n.toInt())[0].spec).getString("t"))
        }
    }

    private fun t(q: String, lang: String = "en") = Anim.forQuestion(q, lang)?.let { JSONObject(it) }

    @Test fun class6QuestionsPickTheirScene() {
        assertEquals("water_cycle", t("Explain the water cycle")!!.getString("t"))
        assertEquals("water_cycle", t("जल चक्र को समझाइए", "hi")!!.getString("t"))
        assertEquals("magnets", t("What happens when like poles of two magnets face each other?")!!.getString("t"))
        assertEquals("day_night", t("दिन और रात कैसे होते हैं?", "hi")!!.getString("t"))
        assertEquals("angle_types", t("What is an obtuse angle?")!!.getString("t"))
        t("Find the perimeter of a rectangle 7 cm long and 3 cm wide")!!.let {
            assertEquals("perimeter_walk", it.getString("t")); assertEquals(7, it.getJSONObject("p").getInt("l")); assertEquals(3, it.getJSONObject("p").getInt("b")) }
        t("Add 2/7 + 3/7")!!.let { assertEquals("fraction_add", it.getString("t")); assertEquals(7, it.getJSONObject("p").getInt("d")) }
        assertNull(t("Add 1/2 + 1/3")?.takeIf { it.getString("t") == "fraction_add" })     // unlike fractions: not this scene
        assertEquals("fraction_equiv", t("Show equivalent fractions of 1/2")!!.getString("t"))
        assertEquals("fraction_pizza", t("A pizza is cut into 8 slices and 3 are eaten: what fraction is 3/8?")!!.getString("t"))
        assertEquals("fraction", t("Show the fraction 3/4")!!.getString("t"))                // the old one still
        assertNull(t("What is a magnet made of?"))                                          // no poles: no scene
        assertNull(t("What is photosynthesis?"))
        // the newer Class 6 scenes
        assertEquals("dot_patterns", t("What are triangular numbers?")!!.getString("t"))
        assertEquals("dot_patterns", t("वर्ग संख्याएँ क्या होती हैं?", "hi")!!.getString("t"))
        assertEquals("tally_bars", t("How do we use tally marks?")!!.getString("t"))
        assertEquals("symmetry_fold", t("How many lines of symmetry does a square have?")!!.getString("t"))
        assertEquals("thermometer", t("डॉक्टरी तापमापी से ताप कैसे पढ़ते हैं?", "hi")!!.getString("t"))
        assertEquals("timeline", t("300 ई.पू. और 100 ई.पू. में कितने साल का अंतर है?", "hi")!!.getString("t"))
        t("Find all the factors of 18")!!.let { assertEquals("factor_rect", it.getString("t")); assertEquals(18, it.getJSONObject("p").getInt("n")) }
        t("20 के गुणनखंड लिखो", "hi")!!.let { assertEquals("factor_rect", it.getString("t")); assertEquals(20, it.getJSONObject("p").getInt("n")) }
        for (q in listOf("What is photosynthesis?", "Who wrote the national anthem?", "What is the capital of Bihar?")) assertNull(q, t(q))
    }

    @Test fun freeScenesAreCheckedPieceByPiece() {
        val good = """{"t":"items","view":[0,10,0,6],"lang":"hi","steps":[{"items":[{"t":"circle","at":[5,3],"r":1,"fill":true,"c":"a"},
            {"t":"text","text":{"hi":"तारा","en":"star"},"at":[5,5]},{"t":"poly","pts":[[0,0],[1,0],[1,1]],"fill":0.5}],"say":{"hi":"एक तारा","en":"A star"}}]}"""
        assertTrue(Anim.valid(good))
        assertFalse(Anim.valid(good.replace("\"circle\"", "\"script\"")))                   // unknown piece
        assertFalse(Anim.valid(good.replace("\"तारा\"", "\"<img src=x>\"")))                // markup in a text
        assertFalse(Anim.valid(good.replace("\"c\":\"a\"", "\"c\":\"red;background:url(x)\"")))
        assertFalse(Anim.valid(good.replace("\"lang\":\"hi\"", "\"lang\":\"fr\"")))
        assertFalse(Anim.valid("""{"t":"items","steps":[{"items":[{"t":"plot","f":"alert(1)"}]}]}"""))
        assertTrue(Anim.valid("""{"t":"items","steps":[{"items":[{"t":"plot","f":"2*x^2 - sin(x)"}]}]}"""))
        val many = (1..13).joinToString(",") { """{"items":[]}""" }
        assertFalse(Anim.valid("""{"t":"items","steps":[$many]}"""))                       // too many steps
    }
}
