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

    /** A chat, as one diary line: its first question, at the time of its last answer (episodic memory, so
     *  "what did I ask yesterday?" and "did I ask about magnets?" find it by date and by meaning). Photos with
     *  no words are not kept. */
    fun chatted(chatId: Long, firstQuestion: String, at: Long = now()) {
        val q = firstQuestion.trim().replace(Regex("""\s+"""), " ").take(200)
        if (q.none { it.isLetterOrDigit() }) return
        store.upsert(MemoryStore.Kind.EPISODE, "chat|$chatId", q, mapOf("type" to "chat", "chat" to "$chatId"), at, embedNow = false)
    }

    /** The chat was deleted: its diary line goes too. */
    fun chatGone(chatId: Long) {
        store.all(MemoryStore.Kind.EPISODE).filter { it.tags["key"] == "chat|$chatId" }.forEach { store.forget(it.id) }
    }

    /** Every chat was deleted. */
    fun chatsGone() {
        store.all(MemoryStore.Kind.EPISODE).filter { it.tags["type"] == "chat" }.forEach { store.forget(it.id) }
    }

    /** Chats saved before this memory existed (one line each, once); returns how many were added. */
    fun backfillChats(chats: List<Triple<Long, String, Long>>): Int {
        val have = store.all(MemoryStore.Kind.EPISODE).mapNotNull { it.tags["chat"] }.toSet()
        var n = 0
        for ((id, title, at) in chats) if ("$id" !in have && title.any { it.isLetterOrDigit() }) { chatted(id, title, at); n++ }
        return n
    }

    /** "What did I ask yesterday?", "did I ask about magnets before?": past chats by date, then by meaning (or by
     *  words without the embedding model). [topic] is the question without its chat words ([Memory.chatQuery]).
     *  Null when no chat is saved here (the caller then reads the chat files). */
    fun pastChats(q: String, topic: List<String>, hi: Boolean): String? {
        val all = store.all(MemoryStore.Kind.EPISODE).filter { it.tags["type"] == "chat" && !Memory.CHATS.containsMatchIn(Agent.fold(it.text)) }
        if (all.isEmpty()) return null
        val ids = all.map { it.id }.toSet()
        val f = Agent.fold(q)
        val (since, until, whenEn, whenHi) = window(f)
        val fmt = SimpleDateFormat("d MMM", if (hi) Locale("hi", "IN") else Locale.ENGLISH)
        val inTime = all.filter { it.at in since until until }
        val topic = topic.filter { Agent.fold(it) !in TIME_WORDS }     // "today", "कल": the date, not the topic
        val rows = (if (topic.isEmpty()) inTime.asReversed()
        else {
            val hits = store.search(topic.joinToString(" "), k = 40, kinds = setOf(MemoryStore.Kind.EPISODE), since = since, until = until - 1)
                .filter { h -> h.item.id in ids && (h.words >= 0.5 || (!h.cosine.isNaN() && h.cosine >= CHAT_COSINE)) }
            hits.map { it.item }
        }).distinctBy { Agent.fold(it.text).filter { c -> c.isLetterOrDigit() } }.take(6)   // the same question asked again: once
        val about = topic.joinToString(" ")
        if (rows.isEmpty()) return when {
            about.isNotEmpty() -> if (hi) "पिछली बातचीत में \"$about\" के बारे में कुछ नहीं मिला${if (whenHi.isEmpty()) "" else " ($whenHi)"}।"
                else "Nothing about \"$about\" in past chats${if (whenEn.isEmpty()) "" else " $whenEn"}."
            else -> if (hi) "${whenHi.ifEmpty { "अभी तक" }} कोई बातचीत नहीं हुई।" else "No chats ${whenEn.ifEmpty { "yet" }}."
        }
        val head = when {
            about.isNotEmpty() -> if (hi) "\"$about\" के बारे में तुमने यह पूछा था:" else "You asked about \"$about\":"
            whenEn.isNotEmpty() -> if (hi) "$whenHi तुमने यह पूछा:" else "What you asked $whenEn:"
            else -> if (hi) "हाल में तुमने यह पूछा:" else "What you asked recently:"
        }
        return head + "\n" + rows.joinToString("\n") { "• " + fmt.format(java.util.Date(it.at)) + ": " + it.text }
    }

    private data class Window(val since: Long, val until: Long, val en: String, val hi: String)

    private fun window(f: String): Window {
        val cal = Calendar.getInstance().apply { timeInMillis = now() }
        cal.set(Calendar.HOUR_OF_DAY, 0); cal.set(Calendar.MINUTE, 0); cal.set(Calendar.SECOND, 0); cal.set(Calendar.MILLISECOND, 0)
        val today = cal.timeInMillis
        val day = 24L * 3600 * 1000
        return when {
            YESTERDAY.containsMatchIn(f) -> Window(today - day, today, "yesterday", "कल")
            TODAY.containsMatchIn(f) -> Window(today, Long.MAX_VALUE, "today", "आज")
            WEEK.containsMatchIn(f) -> Window(today - 6 * day, Long.MAX_VALUE, "this week", "इस हफ़्ते")
            else -> Window(0, Long.MAX_VALUE, "", "")
        }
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
        // "what did I ask today?", "did we talk about magnets?", "मैंने आज क्या पूछा?": past chats (in study mode no
        // agent tool runs, so the tutor answers this itself; the model made up "Yes, we talked about volcanoes").
        if (Memory.CHATS.containsMatchIn(f) || ASKED.containsMatchIn(f)) {
            pastChats(q, Memory.chatQuery(q), hi)?.let { return it }
            return if (hi) "अभी कोई पुरानी बातचीत सेव नहीं है।" else "No past chats are saved yet."
        }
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
    class Entry(val id: Long, val fact: Boolean, val text: String, val date: String, val chat: Boolean = false,
                val ids: List<Long> = listOf(id)) {
        /** How many times this question was asked (its copies are shown once). */
        val times get() = ids.size
    }

    /** Everything saved, for the memory screen: the facts the child told, then the study diary; newest first. */
    fun entries(hi: Boolean): Pair<List<Entry>, List<Entry>> {
        // "17 दिसंबर", not the clipped "17 दिस॰"
        val fmt = SimpleDateFormat(if (hi) "d MMMM" else "d MMM", if (hi) Locale("hi", "IN") else Locale.ENGLISH)
        val facts = store.all(MemoryStore.Kind.FACT).asReversed().map { Entry(it.id, true, it.text, fmt.format(java.util.Date(it.at))) }
        val items = store.all(MemoryStore.Kind.EPISODE).asReversed()
        // The same question asked again (a new chat each time) is one line, newest date, with every copy's id so a
        // delete removes them all: the OPPO showed "What is a magnet?" twice.
        val copies = items.filter { it.tags["type"] == "chat" }.groupBy { sameQuestion(it.text) }
        val diary = items.mapNotNull {
            val chat = it.tags["type"] == "chat"
            val ids = if (chat) copies[sameQuestion(it.text)]!!.map { c -> c.id } else listOf(it.id)
            if (chat && ids.first() != it.id) null
            else Entry(it.id, false, if (chat) it.text else line(it, hi, null), fmt.format(java.util.Date(it.at)), chat, ids)
        }
        return facts to diary
    }

    private fun sameQuestion(t: String) = Agent.fold(t).filter { it.isLetterOrDigit() }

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
        val all = store.all(MemoryStore.Kind.EPISODE).filter { it.tags["type"] != "chat" }   // study only, not chats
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
            "chat" -> (if (hi) "पूछा: " else "Asked: ") + e.text + date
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
        /** A past chat found by meaning alone (no word in common) needs this cosine. */
        const val CHAT_COSINE = 0.55
        private val TIME_WORDS = setOf("today", "yesterday", "week", "this", "aaj", "kal", "hafte", "आज", "कल", "हफ्ते",
            "हफ़्ते", "सप्ताह", "इस", "is")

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
        /** "मैंने आज क्या पूछा?", "what did I ask?", "maine kal kya pucha": a question about the child's own past questions. */
        val ASKED = Regex("""(?=.*$ME)(?=.*(\b(asked?|pucha|poocha|puchha|puchhi)\b|पूछा|पूछी|पूछे|पूछ\s+रह))(?=.*(\b(what|which|kya|when|kab)\b|क्या|कौन|कब|किस))""")
        val YESTERDAY = Regex("""\byesterday\b|कल\b|\bkal\b""")
        val TODAY = Regex("""\btoday\b|आज|\baaj\b""")
        val WEEK = Regex("""\bthis\s+week\b|इस\s+हफ्ते|इस\s+सप्ताह|\bis\s+hafte\b""")
    }
}
