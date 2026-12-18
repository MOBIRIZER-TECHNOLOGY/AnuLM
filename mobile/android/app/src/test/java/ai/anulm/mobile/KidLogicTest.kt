package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate

class ProfileStoreTest {
    @Test fun aNewPhoneHasDefaultsAndNoOnboardingYet() {
        val p = ProfileStore(MapKeyValue()).load()
        assertEquals(Profile(), p)
        assertFalse(p.onboarded)
    }

    @Test fun savesAndLoadsEverything() {
        val kv = MapKeyValue()
        ProfileStore(kv).save(Profile(Profile.BOARD_BIHAR, 8, "  Riya   Kumari ", 4, onboarded = true))
        val p = ProfileStore(kv).load()                                    // a new store over the same values: as after a restart
        assertEquals(Profile(Profile.BOARD_BIHAR, 8, "Riya Kumari", 4, true), p)
    }

    @Test fun readAloudIsOnByDefaultAndKeptWhenTurnedOff() {
        assertTrue(ProfileStore(MapKeyValue()).load().readAloud)
        val kv = MapKeyValue()
        ProfileStore(kv).save(Profile(readAloud = false))
        assertFalse(ProfileStore(kv).load().readAloud)
    }

    @Test fun theLookIsBrightByDefaultAndAnUnknownOneFallsBack() {
        assertEquals(Profile.LOOK_BRIGHT, ProfileStore(MapKeyValue()).load().look)
        val kv = MapKeyValue()
        ProfileStore(kv).save(Profile(look = Profile.LOOK_DARK))
        assertEquals(Profile.LOOK_DARK, ProfileStore(kv).load().look)
        assertEquals(Profile.LOOK_BRIGHT, ProfileStore(MapKeyValue(mutableMapOf("look" to "neon"))).load().look)
    }

    @Test fun badStoredValuesFallBackSafely() {
        val kv = MapKeyValue(mutableMapOf("board" to "icse", "class" to "42", "avatar" to "-3", "onboarded" to "yes", "name" to "a\u0000b"))
        val p = ProfileStore(kv).load()
        assertEquals(Profile.BOARD_CBSE, p.board); assertEquals(6, p.classNo); assertEquals("ab", p.name)
        assertTrue(p.avatar in Avatars.ALL.indices); assertFalse(p.onboarded)
    }

    @Test fun resetShowsOnboardingAgainButKeepsTheAnswers() {
        val st = ProfileStore(MapKeyValue())
        st.save(Profile(classNo = 7, name = "Aman", onboarded = true)); st.markStudied(LocalDate.of(2026, 12, 15))
        st.reset()
        val p = st.load()
        assertFalse(p.onboarded); assertEquals("Aman", p.name); assertEquals(7, p.classNo)
        assertEquals(setOf(LocalDate.of(2026, 12, 15)), st.studiedDays())
    }

    @Test fun namesAreCleanedAndCut() {
        assertEquals("", Profile.cleanName("   "))
        assertEquals("राहुल कुमार", Profile.cleanName(" राहुल\n\tकुमार "))
        assertEquals(Profile.NAME_MAX, Profile.cleanName("a".repeat(50)).length)
        assertEquals(20, Profile.cleanName("🦁".repeat(30)).let { it.codePointCount(0, it.length) })   // emoji are not cut in half
    }

    @Test fun studyDaysKeepTwoMonths() {
        val st = ProfileStore(MapKeyValue())
        val today = LocalDate.of(2026, 12, 16)
        st.markStudied(today.minusDays(90)); st.markStudied(today.minusDays(1)); st.markStudied(today); st.markStudied(today)
        assertEquals(setOf(today.minusDays(1), today), st.studiedDays())
    }

    @Test fun lastPlace() {
        val st = ProfileStore(MapKeyValue())
        assertNull(st.last())
        st.setLast("class6_maths", 7, "learn")
        assertEquals(ProfileStore.Last("class6_maths", 7, "learn"), st.last())
        st.setLast("bad|id", 1)                                             // ignored
        assertEquals("class6_maths", st.last()!!.packId)
    }
}

class StreakTest {
    private val today = LocalDate.of(2026, 12, 16)
    private fun d(back: Long) = today.minusDays(back)

    @Test fun daysInARow() {
        assertEquals(0, Streak.days(emptySet(), today))
        assertEquals(3, Streak.days(setOf(d(0), d(1), d(2), d(4)), today))
        assertEquals(2, Streak.days(setOf(d(1), d(2)), today))                // today not done yet: still alive
        assertEquals(0, Streak.days(setOf(d(2), d(3)), today))                // missed yesterday
    }

    @Test fun calendarIsTheLastFourteenDaysOldestFirst() {
        val cal = Streak.lastDays(setOf(d(0), d(13), d(20)), today, 14)
        assertEquals(14, cal.size)
        assertEquals(d(13) to true, cal.first()); assertEquals(today to true, cal.last())
        assertEquals(2, cal.count { it.second })
    }
}

class NavTest {
    @Test fun startScreens() {
        assertEquals(listOf(Route.Onboarding), NavState.start(onboarded = false, devChat = false).stack)
        assertEquals(listOf(Route.Home), NavState.start(onboarded = true, devChat = false).stack)
        assertEquals(listOf(Route.Chat), NavState.start(onboarded = false, devChat = true).stack)       // adb runs: chat as before
        assertEquals(listOf(Route.Home, Route.Chat), NavState.start(onboarded = true, devChat = false, voice = true).stack)
    }

    @Test fun goAndBack() {
        var n = NavState(listOf(Route.Home))
        n = n.go(Route.Subject("class6_maths")).go(Route.Chapter("class6_maths", 7)).go(Route.Scene("class6_maths", 7))
        assertEquals(4, n.stack.size); assertTrue(n.forward)
        assertEquals(n, n.go(Route.Scene("class6_maths", 7)))                // the same screen again: nothing
        n = n.back()!!
        assertEquals(Route.Chapter("class6_maths", 7), n.top); assertFalse(n.forward)
        n = n.go(Route.Subject("class6_maths"))                             // already in the stack: moved on top, not twice
        assertEquals(listOf(Route.Home, Route.Chapter("class6_maths", 7), Route.Subject("class6_maths")), n.stack)
        assertEquals(listOf(Route.Home), n.go(Route.Home).stack)
        assertNull(NavState(listOf(Route.Home)).back())
        assertEquals(listOf(Route.Home, Route.Practice("p", 2)), NavState(listOf(Route.Home, Route.Learn("p", 2))).replace(Route.Practice("p", 2)).stack)
    }

    @Test fun deeperScreensAreDeeper() {
        assertTrue(NavState.depth(Route.Home) < NavState.depth(Route.Subject("x")))
        assertTrue(NavState.depth(Route.Subject("x")) < NavState.depth(Route.Chapter("x", 1)))
        assertTrue(NavState.depth(Route.Chapter("x", 1)) < NavState.depth(Route.Learn("x", 1)))
    }

    @Test fun debugRoutes() {
        assertEquals(Route.Chapter("class6_maths", 7), NavState.route("chapter:class6_maths:7"))
        assertEquals(Route.Scene("class6_science", 8, 0), NavState.route("scene:class6_science:8"))
        assertEquals(Route.Progress(null), NavState.route("progress"))
        assertEquals(Route.Practice("p", null), NavState.route("practice:p"))
        assertNull(NavState.route("chapter:class6_maths"))
        assertNull(NavState.route("rm -rf"))
    }

    @Test fun onboardingSteps() {
        assertEquals(OnboardStep.LANG, OnboardStep.entries.first())
        assertEquals(OnboardStep.BOARD, OnboardStep.LANG.next())
        assertNull(OnboardStep.NAME.next()); assertNull(OnboardStep.LANG.back())
        assertEquals(OnboardStep.CLASS, OnboardStep.NAME.back())
    }
}

class KidCatalogTest {
    private val man = JSONObject("""{"pack_id":"class6_maths","class":6,"subject":"maths","files":{}}""")
    private val lines = sequenceOf(
        """{"chapter_no":7,"chapter":"Fractions","topic":"Adding fractions","lang":"en"}""",
        """{"chapter_no":7,"chapter":"भिन्न","topic":"भिन्नों का जोड़","lang":"hi"}""",
        """{"chapter_no":2,"chapter":"Lines and Angles","topic":"Types of angles","lang":"en"}""",
        """{"chapter_no":7,"chapter":"Fractions","topic":"Equivalent fractions","lang":"en"}""",
        """{"chapter_no":7,"chapter":"Fractions","topic":"Adding fractions","lang":"en"}""",
        "", "not json", """{"chapter":"no number","lang":"en"}""")

    @Test fun chaptersInOrderWithBothNamesAndTopics() {
        val s = KidCatalog.parse(man, lines, JSONObject("""{"title":{"en":"Class 6 Maths","hi":"कक्षा 6 गणित"}}"""))!!
        assertEquals(listOf(2, 7), s.chapters.map { it.no })
        val f = s.chapter(7)!!
        assertEquals("Fractions", f.title("en")); assertEquals("भिन्न", f.title("hi"))
        assertEquals(listOf("Adding fractions", "Equivalent fractions"), f.topics("en"))
        assertEquals("Lines and Angles", s.chapter(2)!!.title("hi"))           // no Hindi name: the English one
        assertEquals("कक्षा 6 गणित", s.title("hi")); assertTrue(s.demo)
        assertEquals("गणित", s.name("hi"))
    }

    @Test fun aStudyPackWithoutDemoGetsAMadeTitle() {
        val s = KidCatalog.parse(JSONObject("""{"pack_id":"class10_maths_hi","class":10,"subject":"maths"}"""),
            sequenceOf("""{"chapter_no":1,"chapter":"वास्तविक संख्याएँ","topic":"x","lang":"hi"}"""), null)!!
        assertEquals("Class 10 Maths", s.title("en")); assertEquals("कक्षा 10 गणित", s.title("hi")); assertFalse(s.demo)
        assertNull(KidCatalog.parse(man, sequenceOf(""), null))
    }

    @Test fun subjectsForAClassInSubjectOrder() {
        fun k(id: String, c: Int, sub: String) = KidSubject(id, c, sub, id, id, listOf(KidChapter(1, "a", "a", emptyList(), emptyList())), true)
        val all = KidCatalog.sorted(listOf(k("s", 6, "social"), k("m10", 10, "maths"), k("e", 6, "english"), k("m", 6, "maths")))
        assertEquals(listOf("m", "e", "s"), KidCatalog.forClass(all, 6).map { it.packId })
        assertEquals(setOf(6, 10), KidCatalog.classesWithPacks(all))
        assertTrue(KidCatalog.forClass(all, 8).isEmpty())
    }

    @Test fun theRealPacksInTheApp() {
        val dir = java.io.File("src/main/assets/packs")
        val subs = dir.listFiles { f -> f.name.endsWith(".pack") }!!.mapNotNull { f -> f.inputStream().use { KidCatalog.read(it) } }
        val six = KidCatalog.forClass(KidCatalog.sorted(subs), 6)
        assertEquals(listOf("maths", "science", "english", "hindi", "social"), six.map { it.subject })
        assertTrue(six.all { it.chapters.size >= 8 })
        // every chapter that has a "see it move" scene exists in its pack
        for (key in Anim.CHAPTER_SCENES.keys) {
            val (id, no) = key.split('|')
            assertTrue(key, subs.first { it.packId == id }.chapter(no.toInt()) != null)
        }
    }
}

class KidProgressMathTest {
    @Test fun halfLearnHalfPractice() {
        assertEquals(0f, KidProgressMath.chapter(0, 0, -1), 1e-6f)
        assertEquals(0.5f, KidProgressMath.chapter(5, 5, -1), 1e-6f)
        assertEquals(1f, KidProgressMath.chapter(5, 5, 100), 1e-6f)
        assertEquals(0.4f, KidProgressMath.chapter(0, 0, 80), 1e-6f)
        assertEquals(1f, KidProgressMath.chapter(9, 5, 140), 1e-6f)                // never past full
        assertEquals(0.25f, KidProgressMath.subject(listOf(0.5f, 0f)), 1e-6f)
        assertEquals(0f, KidProgressMath.subject(emptyList()), 1e-6f)
    }

    @Test fun wordsAreAlwaysKind() {
        for (f in listOf(0f, 0.1f, 0.5f, 0.9f, 1f)) for (l in listOf("hi", "en")) {
            val w = KidProgressMath.cheer(f, l)
            assertTrue(w.isNotBlank())
            assertFalse(w.contains("fail", true) || w.contains("bad", true) || w.contains("फेल"))
        }
        assertTrue(KidProgressMath.cheer(0.5f, "hi").any { it in 'ऀ'..'ॿ' })
    }
}

class NavSaveTest {
    @Test fun everyRouteSurvivesItsSavedText() {
        val all = listOf(Route.Home, Route.Onboarding, Route.Settings, Route.Memory, Route.Chat, Route.Progress(), Route.Progress("class6_maths"),
            Route.Subject("class6_maths"), Route.Chapter("class6_maths", 7), Route.Learn("class6_science", 4),
            Route.Practice("class6_maths", null), Route.Practice("class6_maths", 2), Route.SheetCheck("class6_maths"),
            Route.Scene("class6_maths", 2, 1))
        for (r in all) assertEquals(r, NavState.route(NavState.spec(r)))
        val stack = NavState(listOf(Route.Home, Route.Subject("class6_maths"), Route.Chapter("class6_maths", 2), Route.Learn("class6_maths", 2)))
        assertEquals(stack.stack, NavState.restore(stack.stack.map(NavState::spec))!!.stack)
    }

    @Test fun aDamagedSavedStackStartsAfresh() {
        assertNull(NavState.restore(null))
        assertNull(NavState.restore(emptyList()))
        assertNull(NavState.restore(listOf("home", "nonsense:1")))
    }
}
