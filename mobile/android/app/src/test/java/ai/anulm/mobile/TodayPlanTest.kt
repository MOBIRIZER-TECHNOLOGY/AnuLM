package ai.anulm.mobile

import ai.anulm.mobile.TodayPlan.Kind
import ai.anulm.mobile.TodayPlan.Step
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate

class TodayPlanTest {
    private fun ch(no: Int) = KidChapter(no, "Ch $no", "अध्याय $no", emptyList(), emptyList())
    private val sci = KidSubject("class6_science", 6, "science", "Science", "विज्ञान", listOf(ch(1), ch(2), ch(3)), true)
    private val maths = KidSubject("class6_maths", 6, "maths", "Maths", "गणित", listOf(ch(1), ch(2)), true)

    @Test fun aNewChildLearnsTheFirstChapterThenItsQuestions() {
        assertEquals(listOf(Step(Kind.LEARN, "class6_maths", 1), Step(Kind.QUIZ, "class6_maths", 1)), TodayPlan.make(null, listOf(maths, sci)))
    }

    @Test fun afterPractiseTheNextLessonWithAReviewOfTheLastOne() {
        val p = TodayPlan.make(ProfileStore.Last("class6_science", 1, "practice"), listOf(maths, sci))
        assertEquals(listOf(Step(Kind.REVIEW, "class6_science", 1), Step(Kind.LEARN, "class6_science", 2), Step(Kind.QUIZ, "class6_science", 2)), p)
    }

    @Test fun aLessonBeingLearnedIsLearnedAgainWithTheOneBeforeReviewed() {
        assertEquals(listOf(Step(Kind.REVIEW, "class6_science", 1), Step(Kind.LEARN, "class6_science", 2), Step(Kind.QUIZ, "class6_science", 2)),
            TodayPlan.make(ProfileStore.Last("class6_science", 2, "learn"), listOf(sci)))
        // the first chapter has none before it to review
        assertEquals(listOf(Step(Kind.LEARN, "class6_science", 1), Step(Kind.QUIZ, "class6_science", 1)),
            TodayPlan.make(ProfileStore.Last("class6_science", 1, "learn"), listOf(sci)))
    }

    @Test fun thePlanStaysForTheDayAndStepsAreTicked() {
        val kv = MapKeyValue()
        val day = LocalDate.of(2026, 12, 18)
        var p = TodayPlan.today(kv, ProfileStore.Last("class6_science", 1, "practice"), listOf(sci), day)
        assertEquals(Kind.REVIEW, p.next!!.kind)
        p = TodayPlan.mark(kv, p, Kind.REVIEW)
        // the child moved on (last changed): today's plan is the same one, with the review ticked
        val again = TodayPlan.today(kv, ProfileStore.Last("class6_science", 2, "learn"), listOf(sci), day)
        assertEquals(p, again); assertEquals(Kind.LEARN, again.next!!.kind); assertFalse(again.finished)
        p = TodayPlan.mark(kv, TodayPlan.mark(kv, again, Kind.LEARN), Kind.QUIZ)
        assertTrue(p.finished)
        // a new day: a new plan from where the child is
        val tomorrow = TodayPlan.today(kv, ProfileStore.Last("class6_science", 2, "practice"), listOf(sci), day.plusDays(1))
        assertEquals(Step(Kind.LEARN, "class6_science", 3), tomorrow.steps[1]); assertTrue(tomorrow.done.isEmpty())
    }
}
