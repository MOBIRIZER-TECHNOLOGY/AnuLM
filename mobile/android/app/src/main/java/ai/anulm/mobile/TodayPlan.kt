package ai.anulm.mobile

import java.time.LocalDate

/**
 * "Today's lesson" on the kid home: one button for the day's study in three steps:
 *  1. REVIEW: the questions of the lesson studied last (what was learned stays fresh),
 *  2. LEARN: the next lesson, in its short steps,
 *  3. QUIZ: that lesson's questions.
 * With nothing studied yet: the first chapter of the first subject, learned then quizzed (no review).
 * The plan is fixed for the day (stored with the date), so it does not move while the child works through it;
 * a step counts as done once it is opened from the card. A new day makes a new plan from where the child is.
 */
object TodayPlan {
    enum class Kind { REVIEW, LEARN, QUIZ }
    data class Step(val kind: Kind, val packId: String, val no: Int)
    data class Plan(val day: Long, val steps: List<Step>, val done: Set<Kind>) {
        val next: Step? get() = steps.firstOrNull { it.kind !in done }
        val finished: Boolean get() = steps.isNotEmpty() && next == null
    }

    /** The day's steps from where the child stopped ([last]) in their class's [subjects]. */
    fun make(last: ProfileStore.Last?, subjects: List<KidSubject>): List<Step> {
        val s = last?.let { l -> subjects.firstOrNull { it.packId == l.packId } }
        if (last == null || s == null) {
            val first = subjects.firstOrNull { it.chapters.isNotEmpty() } ?: return emptyList()
            val no = first.chapters.first().no
            return listOf(Step(Kind.LEARN, first.packId, no), Step(Kind.QUIZ, first.packId, no))
        }
        val nos = s.chapters.map { it.no }
        // A lesson only opened or being learned is learned again today; one already practised moves on.
        val moveOn = last.what == "practice" || last.what == "scene"
        val next = if (moveOn) nos.firstOrNull { it > last.chapterNo } ?: last.chapterNo else last.chapterNo
        val review = if (next != last.chapterNo) last.chapterNo else nos.lastOrNull { it < next }
        return listOfNotNull(review?.let { Step(Kind.REVIEW, s.packId, it) },
            Step(Kind.LEARN, s.packId, next), Step(Kind.QUIZ, s.packId, next))
    }

    /** Today's plan: the stored one when it is from [today], else a new one (stored). */
    fun today(kv: KeyValue, last: ProfileStore.Last?, subjects: List<KidSubject>, today: LocalDate = LocalDate.now()): Plan {
        val day = today.toEpochDay()
        read(kv.getString(KEY))?.takeIf { it.day == day && it.steps.all { st -> subjects.any { s -> s.packId == st.packId } } }?.let { return it }
        return Plan(day, make(last, subjects), emptySet()).also { kv.putString(KEY, write(it)) }
    }

    /** [kind] opened from the card today. */
    fun mark(kv: KeyValue, plan: Plan, kind: Kind): Plan = plan.copy(done = plan.done + kind).also { kv.putString(KEY, write(it)) }

    private const val KEY = "today_plan"

    private fun write(p: Plan): String =
        "${p.day}|${p.steps.joinToString(";") { "${it.kind}:${it.packId}:${it.no}" }}|${p.done.joinToString(",")}"

    private fun read(s: String?): Plan? = runCatching {
        val (d, st, dn) = s!!.split('|').let { Triple(it[0], it[1], it.getOrElse(2) { "" }) }
        val steps = st.split(';').filter { it.isNotBlank() }.map { x -> x.split(':').let { Step(Kind.valueOf(it[0]), it[1], it[2].toInt()) } }
        Plan(d.toLong(), steps, dn.split(',').filter { it.isNotBlank() }.map { Kind.valueOf(it) }.toSet())
    }.getOrNull()
}
