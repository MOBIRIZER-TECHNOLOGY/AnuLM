package ai.anulm.mobile

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.json.JSONArray
import org.json.JSONObject

/**
 * The child's progress, kept only on this phone (one JSON value in the app's SharedPreferences; nothing leaves the
 * phone): per chapter of a pack, Learn steps done and stars, the best practice score and the topics to look at
 * again; and the daily streak (days in a row with any learning). [version] goes up on every change, so screens
 * that read it recompose.
 */
class Progress(private val store: Store, private val now: () -> Long = { System.currentTimeMillis() }) {
    /** Where the JSON lives: SharedPreferences on the phone, a string in tests. */
    interface Store { fun read(): String?; fun write(s: String) }

    data class ChapterProgress(val stepsDone: Int, val stepsTotal: Int, val stars: Int,
                               /** Best practice score in percent; -1 before the first practice. */
                               val bestPracticePct: Int, val weakTopics: List<String>, val lastStudied: Long,
                               val learnStars: Int = 0, val practiceStars: Int = 0)

    data class SubjectProgress(val packId: String, val chaptersStarted: Int, val chaptersDone: Int, val stars: Int,
                               val stepsDone: Int, val stepsTotal: Int, val lastStudied: Long)

    private val _version = MutableStateFlow(0)
    val version: StateFlow<Int> = _version

    private val json: JSONObject = runCatching { JSONObject(store.read() ?: "{}") }.getOrElse { JSONObject() }

    private fun save() { store.write(json.toString()); _version.value = _version.value + 1 }

    private fun chapters(): JSONObject = json.optJSONObject("ch") ?: JSONObject().also { json.put("ch", it) }
    private fun key(packId: String, chapterNo: Int) = "$packId|$chapterNo"

    @Synchronized fun chapter(packId: String, chapterNo: Int): ChapterProgress {
        val o = chapters().optJSONObject(key(packId, chapterNo)) ?: return ChapterProgress(0, 0, 0, -1, emptyList(), 0)
        val ls = o.optInt("lstars"); val ps = o.optInt("pstars")
        return ChapterProgress(o.optInt("done"), o.optInt("total"), ls + ps, o.optInt("pbest", -1),
            o.optJSONArray("weak")?.let { a -> (0 until a.length()).map { a.getString(it) } }.orEmpty(), o.optLong("last"), ls, ps)
    }

    @Synchronized fun subject(packId: String): SubjectProgress {
        val mine = chapters().keys().asSequence().filter { it.substringBefore('|') == packId && it.substringAfter('|').toIntOrNull() != null }
            .map { chapter(packId, it.substringAfter('|').toInt()) }.toList()
        return SubjectProgress(packId, mine.count { it.stepsDone > 0 || it.bestPracticePct >= 0 },
            mine.count { it.stepsTotal > 0 && it.stepsDone >= it.stepsTotal }, mine.sumOf { it.stars },
            mine.sumOf { it.stepsDone }, mine.sumOf { it.stepsTotal }, mine.maxOfOrNull { it.lastStudied } ?: 0)
    }

    @Synchronized fun totalStars(): Int = chapters().keys().asSequence().sumOf { k ->
        chapters().getJSONObject(k).let { it.optInt("lstars") + it.optInt("pstars") } }

    /** Days in a row with any learning, today included (or ending yesterday: today is not over yet). */
    @Synchronized fun streakDays(): Int {
        val s = json.optJSONObject("streak") ?: return 0
        return current(s.optLong("last", Long.MIN_VALUE / 2), s.optInt("count"), day(now()))
    }

    /** Something was learnt today: the streak goes on (or starts again). */
    @Synchronized fun studied() {
        val s = json.optJSONObject("streak")
        val today = day(now())
        val n = next(s?.optLong("last"), s?.optInt("count") ?: 0, today)
        json.put("streak", JSONObject().put("last", today).put("count", n))
        save()
    }

    /** A Learn session: steps done of total, stars, and the steps to look at again (their questions). The best
     *  of each is kept; the weak topics are the latest session's. */
    @Synchronized fun learned(packId: String, chapterNo: Int, stepsDone: Int, stepsTotal: Int, stars: Int, weak: List<String>) {
        val o = chapters().optJSONObject(key(packId, chapterNo)) ?: JSONObject().also { chapters().put(key(packId, chapterNo), it) }
        o.put("done", maxOf(o.optInt("done"), stepsDone)).put("total", maxOf(stepsTotal, 0))
            .put("lstars", maxOf(o.optInt("lstars"), stars)).put("weak", JSONArray(weak.take(5))).put("last", now())
        studied()
    }

    /** A marked practice set on a chapter (null: a scanned page, counted for the streak only). */
    @Synchronized fun practised(packId: String, chapterNo: Int?, score: Int, of: Int, weak: List<String> = emptyList()) {
        if (chapterNo != null && of > 0) {
            val o = chapters().optJSONObject(key(packId, chapterNo)) ?: JSONObject().also { chapters().put(key(packId, chapterNo), it) }
            val pct = score * 100 / of
            o.put("pbest", maxOf(o.optInt("pbest", -1), pct)).put("pstars", maxOf(o.optInt("pstars"), Practice.stars(score, of)))
                .put("last", now())
            if (weak.isNotEmpty()) o.put("weak", JSONArray(weak.take(5)))
        }
        studied()
    }

    companion object {
        /** The local calendar day of [ms] (days since 1970 in the phone's time zone). */
        fun day(ms: Long, tz: java.util.TimeZone = java.util.TimeZone.getDefault()): Long =
            Math.floorDiv(ms + tz.getOffset(ms), 86_400_000L)

        /** The streak after learning on [today]: the same day keeps it, the next day adds one, a gap starts at 1. */
        fun next(last: Long?, count: Int, today: Long): Int = when {
            last == null || count <= 0 -> 1
            last == today -> count
            last == today - 1 -> count + 1
            else -> 1
        }

        /** The streak shown on [today]: alive if the last learning day was today or yesterday, else 0. */
        fun current(last: Long, count: Int, today: Long): Int = if (last == today || last == today - 1) count else 0

        /** On the phone: the app's "progress" preferences. */
        fun prefs(ctx: android.content.Context): Store {
            val p = ctx.getSharedPreferences("progress", android.content.Context.MODE_PRIVATE)
            return object : Store {
                override fun read(): String? = p.getString("json", null)
                override fun write(s: String) { p.edit().putString("json", s).apply() }
            }
        }
    }
}
