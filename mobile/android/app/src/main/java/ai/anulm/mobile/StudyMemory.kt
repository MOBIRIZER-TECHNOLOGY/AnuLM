package ai.anulm.mobile

import ai.anulm.sdk.memory.MemoryStore
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Locale

/**
 * The study app's memory, on the phone only (ai.anulm.sdk.memory.MemoryStore, the app's private memory.json):
 *
 *  - facts the child asks it to keep (semantic memory): "याद रखना कि मेरी परीक्षा 20 मार्च को है" -> saved;
 *    "मेरी परीक्षा कब है?" -> "तुमने बताया था: मेरी परीक्षा 20 मार्च को है।" (found by meaning when the
 *    EmbeddingGemma model is on the phone, by words otherwise);
 *  - a study diary (episodic memory): every Learn session and marked practice set is one line per chapter and
 *    day; "मैंने कल क्या पढ़ा?" / "what did I study today?" lists them;
 *  - "सब कुछ भूल जाओ" / "forget everything" removes the facts; "forget that …" the one fact that fits.
 *
 * [reply] answers only these; any other question goes on to the study answer as before (null).
 */
class StudyMemory(val store: MemoryStore, private val now: () -> Long = { System.currentTimeMillis() }) {

    /** A Learn step or a practice set, written to the diary ([Progress] events). */
    fun learned(packTitleEn: String, packTitleHi: String, chapterNo: Int, chapterEn: String, chapterHi: String,
                stepsDone: Int, stepsTotal: Int, stars: Int) {
        val day = Progress.day(now())
        store.upsert(MemoryStore.Kind.EPISODE, "learn|$packTitleEn|$chapterNo|$day",
            "Learn: $packTitleEn · $chapterEn, $stepsDone of $stepsTotal steps, $stars stars",
            mapOf("type" to "learn", "pack_en" to packTitleEn, "pack_hi" to packTitleHi, "ch" to "$chapterNo",
                "ch_en" to chapterEn, "ch_hi" to chapterHi, "done" to "$stepsDone", "of" to "$stepsTotal", "stars" to "$stars"), embedNow = false)
    }

    fun practised(packTitleEn: String, packTitleHi: String, chapterNo: Int, chapterEn: String, chapterHi: String, score: Int, of: Int) {
        val day = Progress.day(now())
        store.upsert(MemoryStore.Kind.EPISODE, "practice|$packTitleEn|$chapterNo|$day",
            "Practice: $packTitleEn · $chapterEn, $score of $of right",
            mapOf("type" to "practice", "pack_en" to packTitleEn, "pack_hi" to packTitleHi, "ch" to "$chapterNo",
                "ch_en" to chapterEn, "ch_hi" to chapterHi, "done" to "$score", "of" to "$of"), embedNow = false)
    }

    /** The answer when [q] is a memory request, else null. */
    fun reply(q: String, hi: Boolean): String? {
        val f = Agent.fold(q)
        if (FORGET_ALL.containsMatchIn(f)) {
            val n = store.all(MemoryStore.Kind.FACT).size
            store.clear(MemoryStore.Kind.FACT)
            return if (hi) "ठीक है, मैंने तुम्हारी बताई $n बातें भुला दीं। (पढ़ाई की डायरी बनी रहेगी।)"
            else "Done: I forgot the $n things you told me. (Your study diary stays.)"
        }
        FORGET_ONE.find(f)?.let { m ->
            val what = q.substring(minOf(q.length, m.range.last + 1)).trim(' ', '.', '!', '।')
            val hit = store.search(what.ifEmpty { q }, k = 1, kinds = setOf(MemoryStore.Kind.FACT)).firstOrNull()
                ?: return if (hi) "मुझे ऐसी कोई बात याद नहीं।" else "I don't have anything like that saved."
            store.forget(hit.item.id)
            return if (hi) "ठीक है, भुला दिया: ${hit.item.text}" else "Done, I forgot: ${hit.item.text}"
        }
        if (Memory.REMEMBER.containsMatchIn(f)) {
            val fact = Memory.rememberText(q)
            if (fact.isBlank()) return if (hi) "क्या याद रखूँ? ऐसे बोलो: याद रखना कि मेरी परीक्षा 20 मार्च को है।"
                else "What should I remember? Say: remember that my exam is on 20 March."
            store.add(MemoryStore.Kind.FACT, fact)
            return if (hi) "ठीक है, याद रख लिया: $fact\n(यह सिर्फ़ इस फ़ोन में रहेगा।)"
            else "OK, I'll remember: $fact\n(It stays on this phone only.)"
        }
        if (DIARY.containsMatchIn(f)) return diary(f, hi)
        if (PERSONAL.containsMatchIn(f) && store.all(MemoryStore.Kind.FACT).isNotEmpty()) {
            val hits = store.search(q, k = 2, kinds = setOf(MemoryStore.Kind.FACT))
            val hit = hits.firstOrNull()?.takeIf { h ->
                h.words >= 0.5 || (!h.cosine.isNaN() && (h.cosine >= FACT_COSINE ||
                    (h.cosine >= FACT_COSINE_LOW && (hits.getOrNull(1)?.cosine?.takeIf { !it.isNaN() }?.let { h.cosine - it >= FACT_MARGIN } ?: true))))
            }
            if (hit != null) return if (hi) "तुमने बताया था: ${hit.item.text}" else "You told me: ${hit.item.text}"
        }
        // "मेरा नाम क्या है?", "when is my exam?" with nothing saved about it: say so, never guess (the model would)
        if (OWN_QUESTION.containsMatchIn(f) && words(f) <= 8 && !LESSON.containsMatchIn(f))
            return if (hi) "यह मुझे अभी नहीं पता। बताना हो तो ऐसे बोलो: याद रखना कि …" else "I don't know that yet. To tell me, say: remember that …"
        return null
    }

    /** One line of the "What I remember" screen (MemoryScreen.kt). */
    class Entry(val id: Long, val fact: Boolean, val text: String, val date: String)

    /** Everything saved, for the memory screen: the facts the child told, then the study diary; newest first. */
    fun entries(hi: Boolean): Pair<List<Entry>, List<Entry>> {
        val fmt = SimpleDateFormat("d MMM", if (hi) Locale("hi", "IN") else Locale.ENGLISH)
        val facts = store.all(MemoryStore.Kind.FACT).asReversed().map { Entry(it.id, true, it.text, fmt.format(java.util.Date(it.at))) }
        val diary = store.all(MemoryStore.Kind.EPISODE).asReversed().map { Entry(it.id, false, line(it, hi, null), fmt.format(java.util.Date(it.at))) }
        return facts to diary
    }

    /** Deletes one saved line; returns it, so the screen can put it back ("undo"). */
    fun forget(id: Long): MemoryStore.Item? = store.all().firstOrNull { it.id == id }?.also { store.forget(id) }

    /** Puts back a line [forget] removed (same words, tags and time; a new id). */
    fun restore(item: MemoryStore.Item) {
        val key = item.tags["key"]
        if (key != null) store.upsert(item.kind, key, item.text, item.tags - "key", item.at, embedNow = false)
        else store.add(item.kind, item.text, item.tags, item.at, embedNow = false)
    }

    /** "Delete everything": the facts and the study diary. Stars and progress (Progress) are kept. */
    fun forgetAll(): Int = store.size().also { store.clear() }

    private fun diary(f: String, hi: Boolean): String {
        val cal = Calendar.getInstance().apply { timeInMillis = now() }
        cal.set(Calendar.HOUR_OF_DAY, 0); cal.set(Calendar.MINUTE, 0); cal.set(Calendar.SECOND, 0); cal.set(Calendar.MILLISECOND, 0)
        val today = cal.timeInMillis
        val day = 24L * 3600 * 1000
        val all = store.all(MemoryStore.Kind.EPISODE)
        val (rows, whenEn, whenHi) = when {
            YESTERDAY.containsMatchIn(f) -> Triple(all.filter { it.at in (today - day) until today }, "yesterday", "कल")
            TODAY.containsMatchIn(f) -> Triple(all.filter { it.at >= today }, "today", "आज")
            WEEK.containsMatchIn(f) -> Triple(all.filter { it.at >= today - 6 * day }, "this week", "इस हफ़्ते")
            else -> Triple(all.takeLast(1), "last time", "पिछली बार")
        }
        if (rows.isEmpty()) return if (hi) "$whenHi की पढ़ाई का कोई रिकॉर्ड नहीं है। चलो, अभी कोई अध्याय शुरू करें!"
            else "Nothing studied $whenEn yet. Let's start a chapter now!"
        val fmt = SimpleDateFormat(if (hi) "d MMM" else "d MMM", if (hi) Locale("hi", "IN") else Locale.ENGLISH)
        val lines = rows.takeLast(6).map { e -> line(e, hi, fmt) }
        val head = if (hi) "$whenHi तुमने यह पढ़ा:" else "What you studied $whenEn:"
        return head + "\n" + lines.joinToString("\n") { "• $it" }
    }

    private fun line(e: MemoryStore.Item, hi: Boolean, fmt: SimpleDateFormat?): String {
        val t = e.tags
        val pack = if (hi) t["pack_hi"].orEmpty().ifEmpty { t["pack_en"].orEmpty() } else t["pack_en"].orEmpty()
        val ch = if (hi) t["ch_hi"].orEmpty().ifEmpty { t["ch_en"].orEmpty() } else t["ch_en"].orEmpty()
        val date = fmt?.let { " (" + it.format(java.util.Date(e.at)) + ")" } ?: ""
        val done = t["done"].orEmpty(); val of = t["of"].orEmpty()
        return when (t["type"]) {
            "learn" -> if (hi) "$pack · $ch — $of में से $done कदम$date" else "$pack · $ch — $done of $of steps$date"
            "practice" -> if (hi) "$pack · $ch का अभ्यास — $of में से $done सही$date" else "$pack · $ch practice — $done of $of right$date"
            else -> "${e.text}$date"
        }
    }

    companion object {
        /** A fact answers a personal question by meaning from this cosine (EmbeddingGemma query vs document). */
        const val FACT_COSINE = 0.60
        /** Or from this cosine when it beats the next fact by [FACT_MARGIN] (on our own checks a right fact scored
         *  0.48-0.71 and a wrong one at most 0.41: edtech/packs/vectors, 17 Dec). */
        const val FACT_COSINE_LOW = 0.45
        const val FACT_MARGIN = 0.06

        private fun words(f: String) = f.split(Regex("""\s+""")).count { it.isNotBlank() }
        /** "my …" with a question word: a question about the child, not the lesson. */
        val OWN_QUESTION = Regex("""(?=.*(\b(my|mera|meri|mere)\b|मेरा|मेरी|मेरे))(?=.*(\b(what|when|where|who|which|kab|kahan|kaun|kya)\b|क्या|कब|कहाँ|कहां|कौन|किस|कितन))""")
        private val LESSON = Regex("""\b(chapter|lesson|book|class|page|example|explain|meaning)\b|पाठ|अध्याय|किताब|पुस्तक|कक्षा|पेज|पन्न|उदाहरण|समझाओ|मतलब|अर्थ""")

        // Agent.fold'ed text: lower case, nukta dropped
        val FORGET_ALL = Regex("""\bforget\s+(everything|all)\b|सब\s*(कुछ)?\s*भूल\s*जा|सारी\s+बातें\s+भूल|\bsab\s*(kuch)?\s*bhool\s*ja""")
        val FORGET_ONE = Regex("""\bforget\s+(that|about)\b|भूल\s*जाओ\s+कि|\bbhool\s*jao\s+ki\b""")
        private val ME = """(\b(i|my|me)\b|मैंने|मैं|मेरा|मेरी|मेरे|मुझे|\b(maine|mera|meri|mere|mujhe)\b)"""
        private val STUDY = """(\b(studied|learnt|learned|practi[sc]ed|revised)\b|\bdid\s+(i|we)\s+(study|learn|read|practi[sc]e|revise)\b""" +
            """|पढ़ा|पढा|पढ़ाई|पढाई|सीखा|अभ्यास|\b(padha|padhai|seekha|sikha)\b)"""
        val DIARY = Regex("""(?=.*$ME)(?=.*$STUDY)(?=.*(\b(what|which|kya)\b|क्या|कौन|कितना))""")
        val PERSONAL = Regex(ME)
        val YESTERDAY = Regex("""\byesterday\b|कल\b|\bkal\b""")
        val TODAY = Regex("""\btoday\b|आज|\baaj\b""")
        val WEEK = Regex("""\bthis\s+week\b|इस\s+हफ्ते|इस\s+सप्ताह|\bis\s+hafte\b""")
    }
}
