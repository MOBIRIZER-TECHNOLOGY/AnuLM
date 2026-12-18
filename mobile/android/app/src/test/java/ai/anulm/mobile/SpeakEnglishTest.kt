package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class SpeakEnglishTest {
    private val items = SpeakEnglish.parse(File("src/main/assets/speak_en_v1.json").readText())
    private fun item(id: String) = items.first { it.id == id }

    @Test fun everySentenceIsThereWithHindiAndEnglish() {
        assertEquals(48, items.size)
        assertEquals(48, items.map { it.id }.toSet().size)
        assertTrue(items.all { it.hi.isNotBlank() && it.en.isNotEmpty() && it.en.all { e -> e.isNotBlank() } })
    }

    @Test fun anyAcceptedFormCountsAndAllRightGivesThreeStars() {
        val r = SpeakEnglish.check(item("greet02"), "i'm fine thank you")
        assertEquals(100, r.percent); assertEquals(3, r.stars); assertEquals("I'm fine, thank you.", r.target)
    }

    @Test fun aDroppedAmGetsTheBeTipAndOneStar() {
        val r = SpeakEnglish.check(item("me04"), "I eleven years old")
        assertEquals(80, r.percent)
        assertEquals(1, r.stars)
        assertTrue(r.tips.first().contains("am / is / are"))
        val text = SpeakEnglish.report(r, "I eleven years old")
        assertTrue(text, text.contains("○ छूट गया: am"))
    }

    @Test fun halfRightGetsNoStarsAndADroppedTheGetsTheArticleTip() {
        val r = SpeakEnglish.check(item("help01"), "can help")
        assertEquals(0, r.stars)
        assertTrue(SpeakEnglish.report(r, "can help").contains("फिर से") || r.percent < 80)
        val a = SpeakEnglish.check(item("nature04"), "sky is blue")
        assertTrue(a.tips.any { it.contains("a / an / the") })
    }

    private val scenes = SpeakEnglish.parseTalk(File("src/main/assets/talk_en_v1.json").readText())

    @Test fun everySceneHasTurnsAndEverySampleAnswerPasses() {
        assertEquals(8, scenes.size)
        for (sc in scenes) for (t in sc.turns) assertTrue("${sc.id}: ${t.sample}", SpeakEnglish.answers(t, t.sample))
    }

    @Test fun ownWordsCountAndOffTopicDoesNot() {
        val name = scenes.first { it.id == "friend" }.turns[0]
        assertTrue(SpeakEnglish.answers(name, "i am rahul"))
        val shop = scenes.first { it.id == "shop" }.turns[1]
        assertTrue(SpeakEnglish.answers(shop, "the big one please"))
        assertTrue(!SpeakEnglish.answers(shop, "i want a pen"))
        val doctor = scenes.first { it.id == "doctor" }.turns[0]
        assertTrue(SpeakEnglish.answers(doctor, "i have a headache"))
        assertTrue(!SpeakEnglish.answers(doctor, "hello"))
    }

    @Test fun hindiHeardIsNotEnglishAndGetsNoGrammarTip() {
        assertTrue(SpeakEnglish.notEnglish("यह हमारे रूटीन का हिस्सा है"))
        assertTrue(!SpeakEnglish.notEnglish("hello how are you"))
        val r = SpeakEnglish.check(item("greet01"), "यह हमारे रूटीन का हिस्सा है")
        assertTrue(r.tips.isEmpty())
    }

    @Test fun aWordHeardRightButWeakIsAskedToBeSaidMoreClearly() {
        val (f, t) = Pron.FEATURE to Pron.THRESHOLD
        Pron.FEATURE = "lp_min"; Pron.THRESHOLD = -5f
        val r = SpeakEnglish.check(item("greet01"), "hello how are you")
        val p = Pron.Result(listOf(Pron.Word("hello", -0.1f, -0.1f, 0f), Pron.Word("how", -8f, -8f, -6f),
            Pron.Word("are", -0.2f, -0.2f, 0f), Pron.Word("you", -0.1f, -0.1f, 0f)), 0, 0f, 1f)
        assertEquals(listOf("how"), SpeakEnglish.unclear(r, p))
        assertTrue(SpeakEnglish.report(r, "hello how are you", listOf("how")).contains("और साफ़ बोलो: how"))
        assertEquals(emptyList<String>(), SpeakEnglish.unclear(r, null))
        Pron.FEATURE = f; Pron.THRESHOLD = t
    }
}
