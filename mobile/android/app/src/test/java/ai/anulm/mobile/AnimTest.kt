package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AnimTest {
    private fun t(q: String, lang: String = "en") = Anim.forQuestion(q, lang)?.let { JSONObject(it) }

    @Test fun templatesArePickedWithTheirNumbers() {
        t("sin 30° का मान क्या है?", "hi")!!.let { assertEquals("unit_circle", it.getString("t")); assertEquals(30, it.getJSONObject("p").getInt("deg")) }
        assertEquals("right_triangle", t("Explain Pythagoras theorem with sides 6 and 8")!!.getString("t"))
        t("समांतर श्रेढ़ी 3, 7, 11 का 10वाँ पद", "hi")!!.getJSONObject("p").let { assertEquals(3, it.getInt("a")); assertEquals(4, it.getInt("d")) }
        t("12 V battery with a 4 Ω resistor: find the current")!!.let { assertEquals("ohm", it.getString("t")) }
        t("Draw the graph of y = 2x + 1")!!.let { assertEquals("line_graph", it.getString("t")); assertEquals(2.0, it.getJSONObject("p").getDouble("m"), 1e-9) }
        t("x² − 5x + 6 के शून्यक ज्ञात कीजिए", "hi")!!.getJSONObject("p").let {
            assertEquals(1.0, it.getDouble("a"), 1e-9); assertEquals(-5.0, it.getDouble("b"), 1e-9); assertEquals(6.0, it.getDouble("c"), 1e-9) }
        assertEquals("fraction", t("Show the fraction 3/4")!!.getString("t"))
    }

    @Test fun otherQuestionsGetNone() {
        assertNull(t("What is photosynthesis?"))
        assertNull(t("Set an alarm for 6 am"))
    }

    @Test fun aModelSceneIsChecked() {
        assertTrue(Anim.valid("""{"t":"ohm","p":{"V":6,"R":2},"lang":"hi"}"""))
        assertFalse(Anim.valid("""{"t":"rm -rf","p":{}}"""))
        assertFalse(Anim.valid("""{"t":"ohm","p":{"V":"<script>"}}"""))
    }
}

class AnimSolvedTest {
    @Test fun trigOfOneAngle() {
        assertEquals("sin 30° = 1/2 ≈ 0.5", Anim.solved("sin 30 का मान क्या है?", "hi"))
        assertEquals("tan 45° = 1", Anim.solved("What is tan 45°?", "en"))
        assertNull(Anim.solved("2 sin 30 cos 60 का मान", "hi"))           // more than one: left to the normal answer
    }

    @Test fun currentFromVoltAndOhm() {
        assertEquals("Current I = V ÷ R = 12 ÷ 4 = 3 A (ampere)", Anim.solved("A 12 V battery is connected to a 4 Ω resistor. Find the current.", "en"))
        assertEquals("धारा I = V ÷ R = 6 ÷ 4 = 1.5 ऐम्पियर (A)", Anim.solved("6 वोल्ट और 4 ओम हो तो धारा कितनी होगी?", "hi"))
        assertNull(Anim.solved("What is Ohm's law?", "en"))
    }

    @Test fun zeroesOfAQuadratic() {
        assertEquals("Zeroes: x = 2 and 3", Anim.solved("Find the zeroes of x² − 5x + 6 and draw its graph", "en"))
        assertEquals("शून्यक: x = -5 और 3", Anim.solved("x² + 2x − 15 के शून्यक ज्ञात कीजिए", "hi"))
        assertEquals("It has no real zeroes (b² − 4ac = -4 < 0).", Anim.solved("Find the zeroes of x² + 1", "en"))
        assertNull(Anim.solved("Draw the graph of y = 2x + 1", "en"))
    }
}
