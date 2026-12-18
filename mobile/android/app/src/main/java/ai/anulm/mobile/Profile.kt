package ai.anulm.mobile

import java.time.LocalDate

/**
 * The child's profile, kept only on this phone (SharedPreferences "kid"): board, class, name and avatar, plus the
 * days they studied (for the streak calendar) and where they stopped last ("continue" card). Nothing here leaves
 * the phone; there are no photos (avatars are emoji drawn on a coloured circle). The screen language is the app's
 * own (ChatViewModel.lang), so the old language toggle and this profile never disagree.
 */
data class Profile(
    val board: String = BOARD_CBSE,
    val classNo: Int = 6,
    val name: String = "",
    val avatar: Int = 0,
    val onboarded: Boolean = false,
    /** Every answer is read aloud, not only those to a spoken question (for a child who reads slowly). */
    val readAloud: Boolean = true,
    /** The app's look: [LOOK_BRIGHT] (default: a children's study app reads best bright and warm, also on a
     *  phone set to dark), [LOOK_DARK], or [LOOK_PHONE] (follows the phone's setting). */
    val look: String = LOOK_BRIGHT,
    /** How fast the voice reads (UI point 19): [SPEED_SLOW], [SPEED_NORMAL], [SPEED_FAST], or "" (not chosen: slow
     *  up to class 7, normal from class 8). */
    val voiceSpeed: String = "",
) {
    /** The chosen speed, or the class's default when none was chosen. */
    fun speed(): String = voiceSpeed.takeIf { it in SPEEDS } ?: if (classNo <= 7) SPEED_SLOW else SPEED_NORMAL
    /** Android TTS speech rate for [speed]. */
    fun speechRate(): Float = when (speed()) { SPEED_SLOW -> 0.8f; SPEED_FAST -> 1.2f; else -> 1.0f }

    companion object {
        const val BOARD_CBSE = "cbse"
        const val BOARD_BIHAR = "bihar"
        const val LOOK_BRIGHT = "bright"; const val LOOK_DARK = "dark"; const val LOOK_PHONE = "phone"
        val LOOKS = listOf(LOOK_BRIGHT, LOOK_DARK, LOOK_PHONE)
        const val SPEED_SLOW = "slow"; const val SPEED_NORMAL = "normal"; const val SPEED_FAST = "fast"
        val SPEEDS = listOf(SPEED_SLOW, SPEED_NORMAL, SPEED_FAST)
        val BOARDS = listOf(BOARD_CBSE, BOARD_BIHAR)
        val CLASSES = 6..10
        const val NAME_MAX = 20

        /** A name as typed, made safe to show: no control characters or emoji-only junk, one space between words, at
         *  most [NAME_MAX] letters. Empty is fine (the name is optional). */
        fun cleanName(raw: String): String {
            val s = raw.replace(Regex("\\s+"), " ").filter { !it.isISOControl() }.trim()
            if (s.codePointCount(0, s.length) <= NAME_MAX) return s
            return s.substring(0, s.offsetByCodePoints(0, NAME_MAX)).trim()
        }
    }
}

/** The avatars: an emoji on a colour. Index into this list is what the profile stores. */
object Avatars {
    data class Avatar(val emoji: String, val color: Long, val en: String, val hi: String)
    val ALL = listOf(
        Avatar("🦁", 0xFFFFB300, "Lion", "शेर"), Avatar("🐯", 0xFFFF7043, "Tiger", "बाघ"),
        Avatar("🐼", 0xFF78909C, "Panda", "पांडा"), Avatar("🦊", 0xFFFF8A65, "Fox", "लोमड़ी"),
        Avatar("🐘", 0xFF7E57C2, "Elephant", "हाथी"), Avatar("🦉", 0xFF8D6E63, "Owl", "उल्लू"),
        Avatar("🐢", 0xFF26A69A, "Turtle", "कछुआ"), Avatar("🐬", 0xFF29B6F6, "Dolphin", "डॉल्फ़िन"),
        Avatar("🦋", 0xFFEC407A, "Butterfly", "तितली"), Avatar("🚀", 0xFF5C6BC0, "Rocket", "रॉकेट"),
        Avatar("🌻", 0xFFFFCA28, "Sunflower", "सूरजमुखी"), Avatar("🐒", 0xFF9CCC65, "Monkey", "बंदर"),
    )
    fun of(i: Int): Avatar = ALL[i.mod(ALL.size)]
}

/** A tiny key-value store, so the profile logic runs in JVM tests without Android. */
interface KeyValue {
    fun getString(k: String): String?
    fun putString(k: String, v: String?)
    fun getInt(k: String, def: Int): Int = getString(k)?.toIntOrNull() ?: def
    fun putInt(k: String, v: Int) = putString(k, v.toString())
    fun getBool(k: String, def: Boolean): Boolean = getString(k)?.toBooleanStrictOrNull() ?: def
    fun putBool(k: String, v: Boolean) = putString(k, v.toString())
}

class MapKeyValue(private val m: MutableMap<String, String> = HashMap()) : KeyValue {
    override fun getString(k: String) = m[k]
    override fun putString(k: String, v: String?) { if (v == null) m.remove(k) else m[k] = v }
}

/** SharedPreferences under the same interface (everything is stored as a string). */
class PrefsKeyValue(private val sp: android.content.SharedPreferences) : KeyValue {
    override fun getString(k: String): String? = sp.getString(k, null)
    override fun putString(k: String, v: String?) { sp.edit().apply { if (v == null) remove(k) else putString(k, v) }.apply() }

    companion object {
        fun of(ctx: android.content.Context) = PrefsKeyValue(ctx.getSharedPreferences("kid", android.content.Context.MODE_PRIVATE))
    }
}

class ProfileStore(val kv: KeyValue) {
    fun load(): Profile = Profile(
        board = kv.getString(BOARD)?.takeIf { it in Profile.BOARDS } ?: Profile.BOARD_CBSE,
        classNo = kv.getInt(CLASS, 6).takeIf { it in Profile.CLASSES } ?: 6,
        name = Profile.cleanName(kv.getString(NAME).orEmpty()),
        avatar = kv.getInt(AVATAR, 0).mod(Avatars.ALL.size),
        onboarded = kv.getBool(DONE, false),
        readAloud = kv.getBool(READ_ALOUD, true),
        look = kv.getString(LOOK)?.takeIf { it in Profile.LOOKS } ?: Profile.LOOK_BRIGHT,
        voiceSpeed = kv.getString(VOICE_SPEED)?.takeIf { it in Profile.SPEEDS }.orEmpty(),
    )

    fun save(p: Profile) {
        kv.putString(BOARD, p.board.takeIf { it in Profile.BOARDS } ?: Profile.BOARD_CBSE)
        kv.putInt(CLASS, p.classNo.coerceIn(Profile.CLASSES.first, Profile.CLASSES.last))
        kv.putString(NAME, Profile.cleanName(p.name))
        kv.putInt(AVATAR, p.avatar.mod(Avatars.ALL.size))
        kv.putBool(DONE, p.onboarded)
        kv.putBool(READ_ALOUD, p.readAloud)
        kv.putString(LOOK, p.look.takeIf { it in Profile.LOOKS } ?: Profile.LOOK_BRIGHT)
        kv.putString(VOICE_SPEED, p.voiceSpeed.takeIf { it in Profile.SPEEDS }.orEmpty())
    }

    /** Shows onboarding again on the next start; keeps the answers (they are the defaults), the days and stars. */
    fun reset() = kv.putBool(DONE, false)

    // ---------------------------------------------------------------- study days (streak calendar)
    fun studiedDays(): Set<LocalDate> = kv.getString(DAYS).orEmpty().split(',').mapNotNull { it.trim().toLongOrNull() }
        .map { LocalDate.ofEpochDay(it) }.toSet()

    /** Marks [day] as a study day; keeps the last [KEEP_DAYS] days. */
    fun markStudied(day: LocalDate = LocalDate.now()) {
        val all = (studiedDays() + day).filter { !it.isBefore(day.minusDays(KEEP_DAYS.toLong())) }.map { it.toEpochDay() }.sorted()
        kv.putString(DAYS, all.joinToString(","))
    }

    // ---------------------------------------------------------------- where the child stopped
    data class Last(val packId: String, val chapterNo: Int, val what: String)

    fun last(): Last? {
        val s = kv.getString(LAST) ?: return null
        val p = s.split('|')
        if (p.size < 2) return null
        return Last(p[0], p[1].toIntOrNull() ?: return null, p.getOrElse(2) { "chapter" })
    }

    fun setLast(packId: String, chapterNo: Int, what: String = "chapter") {
        if (packId.isBlank() || '|' in packId) return
        kv.putString(LAST, "$packId|$chapterNo|${what.replace("|", "")}")
    }

    companion object {
        private const val BOARD = "board"; private const val CLASS = "class"; private const val NAME = "name"
        private const val AVATAR = "avatar"; private const val DONE = "onboarded"; private const val DAYS = "days"
        private const val LAST = "last"; private const val READ_ALOUD = "read_aloud"; private const val LOOK = "look"
        private const val VOICE_SPEED = "voice_speed"
        const val KEEP_DAYS = 60
    }
}

/** Streak maths: pure, so it is tested on the PC. */
object Streak {
    /** Days in a row up to [today]; a streak survives until the end of today even when today is not done yet. */
    fun days(studied: Set<LocalDate>, today: LocalDate = LocalDate.now()): Int {
        var d = if (today in studied) today else today.minusDays(1)
        var n = 0
        while (d in studied) { n++; d = d.minusDays(1) }
        return n
    }

    /** The last [n] days, oldest first, each with whether it was a study day (the calendar strip). */
    fun lastDays(studied: Set<LocalDate>, today: LocalDate = LocalDate.now(), n: Int = 14): List<Pair<LocalDate, Boolean>> =
        (n - 1 downTo 0).map { today.minusDays(it.toLong()) }.map { it to (it in studied) }
}

/** The onboarding steps, in order (language first, so the rest is read in it); [next] and [back] are pure so the flow is tested without a screen. */
enum class OnboardStep { LANG, BOARD, CLASS, NAME;
    fun next(): OnboardStep? = entries.getOrNull(ordinal + 1)
    fun back(): OnboardStep? = entries.getOrNull(ordinal - 1)
}
