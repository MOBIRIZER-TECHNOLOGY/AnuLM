package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The tutorial's pages and first-run rule (Tutorial.kt), with no Android in them. */
class TutorialTest {
    private val devanagari = Regex("[\\u0900-\\u097F]")

    @Test fun fiveOrSixPagesWithDistinctKeys() {
        val n = Tutorial.PAGES.size
        assertTrue("$n pages", n in 5..6)
        assertEquals(n, Tutorial.PAGES.map { it.key }.toSet().size)
    }

    @Test fun everyPageHasATitleAndTwoOrThreeLines() {
        for (p in Tutorial.PAGES) {
            assertTrue(p.key, p.title.en.isNotBlank() && p.title.hi.isNotBlank())
            assertTrue("${p.key}: ${p.lines.size} lines", p.lines.size in 2..3)
            for (l in p.lines) assertTrue(p.key, l.en.isNotBlank() && l.hi.isNotBlank())
            for (e in p.examples) {
                assertTrue(p.key, e.text.en.isNotBlank() && e.text.hi.isNotBlank())
                e.label?.let { assertTrue(p.key, it.en.isNotBlank() && it.hi.isNotBlank()) }
            }
        }
    }

    @Test fun bothLanguagesHaveEveryStringAndTheSameCount() {
        val en = Tutorial.strings("en")
        val hi = Tutorial.strings("hi")
        assertEquals(en.size, hi.size)
        assertTrue(en.size > Tutorial.PAGES.size * 3)
        assertTrue(en.none { it.isBlank() })
        assertTrue(hi.none { it.isBlank() })
        // Titles and lines are translated, not copied: every Hindi title has Devanagari in it, no English one does.
        for (p in Tutorial.PAGES) {
            assertTrue(p.key, devanagari.containsMatchIn(p.title.hi))
            assertFalse(p.key, devanagari.containsMatchIn(p.title.en))
            for (l in p.lines) assertTrue(p.key, devanagari.containsMatchIn(l.hi))
        }
        // An unknown language falls back to English.
        assertEquals(en, Tutorial.strings("fr"))
    }

    @Test fun askPageHasOneExampleInEachLanguage() {
        val ask = Tutorial.PAGES.first { it.key == "ask" }
        assertEquals(3, ask.examples.size)
        assertTrue(ask.examples.all { it.send && it.label != null })
        val (hindi, english, hinglish) = ask.examples.map { it.text.en }
        assertTrue(devanagari.containsMatchIn(hindi))
        assertFalse(devanagari.containsMatchIn(english))
        assertFalse(devanagari.containsMatchIn(hinglish))
        assertTrue(hinglish.contains("kya"))           // Roman-letter Hindi
        // The questions themselves are the same on both screens: the language is the point.
        for (e in ask.examples) assertEquals(e.text.en, e.text.hi)
    }

    @Test fun toolsPageShowsFourOrFiveCommandsThatGoToTheBox() {
        val tools = Tutorial.PAGES.first { it.key == "tools" }
        assertTrue(tools.examples.size in 4..5)
        assertTrue(tools.examples.none { it.send })
        assertTrue(tools.examples.any { it.text.en.contains(" and ") })   // a multi-step command
    }

    @Test fun firstRunFlag() {
        assertTrue(Tutorial.showOnStart(seen = false, open = null))                  // first launch
        assertFalse(Tutorial.showOnStart(seen = true, open = null))                  // seen: not again
        assertTrue(Tutorial.showOnStart(seen = true, open = "tutorial"))             // adb / the menu's intent
        assertFalse(Tutorial.showOnStart(seen = true, open = "something"))           // another extra
        assertFalse(Tutorial.showOnStart(seen = false, open = null, devRun = true))  // never over a test run
        assertTrue(Tutorial.showOnStart(seen = false, open = "tutorial", devRun = true))
        assertEquals("tutorial_seen", Tutorial.PREF_SEEN)
    }
}
