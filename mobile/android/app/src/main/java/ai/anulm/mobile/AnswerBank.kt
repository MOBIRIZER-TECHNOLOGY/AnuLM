package ai.anulm.mobile

import kotlin.math.ln

/**
 * Written answers from the study packs, for the questions the extractive reader cannot answer well.
 *
 * The reader (Assistant.readOnce) copies a short span out of a passage. That works for "what is the unit of
 * current?" but not for "explain magnets in simple words" or "give an example from Exploring Magnets": its span
 * fails the grounding check and the child saw only the book passage, with no answer written.
 *
 * - [best]: a question close to one in the pack's answer bank (qa.jsonl, our own Class 6 Q&A) gets that
 *   answer. Close means: at least two shared words, which carry at least 75% of the question's word weight and
 *   at least half of the bank question's or of one of its sentences (40% when every word of the question is in it) (weights are IDF over the bank, so a rare word the bank never uses
 *   pulls the match down), and every number in the question is in the bank question too.
 * - [forChapter]: "give an example from <chapter>" / "<chapter> आसान शब्दों में समझाओ" with nothing else asked:
 *   an example (or concept) row of that chapter.
 * - [sentences]: otherwise the passage's own sentences that fit the question best (for an example, the ones
 *   that give one: "जैसे", "for example", "such as"), so there is always a written answer from the book.
 */
object AnswerBank {
    enum class Ask { EXAMPLE, EXPLAIN, FACT }

    private val EXAMPLE = Regex("""(?i)\bexamples?\b|\bfor instance\b|\budaharan\b|उदाहरण|मिसाल""")
    private val EXPLAIN = Regex("""(?i)\bexplain\b|\btell me about\b|\bin simple words\b|\bdescribe\b|\bsamjhao\b|\bke bare me\b|समझाओ|समझाइए|समझाइये|के बारे में|आसान शब्दों|सरल शब्दों""")
    private val GIVES_EXAMPLE = Regex("""(?i)\bfor example\b|\bsuch as\b|\be\.g\.|\bfor instance\b|\blike\b|जैसे|उदाहरण""")

    fun ask(q: String): Ask = when {
        EXAMPLE.containsMatchIn(q) -> Ask.EXAMPLE
        EXPLAIN.containsMatchIn(q) -> Ask.EXPLAIN
        else -> Ask.FACT
    }

    /** Words that ask for something ("give", "उदाहरण", "समझाओ", "chapter") or only hold a sentence together
     *  ("होगा", "we", "happens"), not what is asked about. */
    private val ASKING = ("example examples give me some one simple simply words word explain tell about describe please from " +
        "chapter lesson topic short answer mean means meaning called call happen happens happened we you they our your us " +
        "when if then into can could should would will there their them its has have had did done get gets " +
        "उदाहरण दो दीजिए दीजिये दें दे बताओ बताइए बताइये समझाओ समझाइए समझाइये बारे आसान सरल शब्दों भाषा अध्याय पाठ कोई कुछ " +
        "मतलब अर्थ किसे किस कहते कहा होगा होगी होंगे होता होती होते हो जाता जाती जाते जाए रहा रही रहे तो ने भी ही या अगर जब " +
        "तब हम तुम आप मैं मुझे हमें हमारे अपने सकते सकता सकती चाहिए udaharan samjhao batao matlab")
        .split(' ').flatMap { PageText.words(it) }.toSet()

    private fun stem(w: String): String {
        if (w.any { it !in 'a'..'z' }) return w
        return when {
            w.length > 4 && w.endsWith("ies") -> w.dropLast(3) + "y"
            w.length > 4 && (w.endsWith("ches") || w.endsWith("shes") || w.endsWith("xes") || w.endsWith("sses")) -> w.dropLast(2)
            w.length > 3 && w.endsWith("s") && !w.endsWith("ss") -> w.dropLast(1)
            else -> w
        }
    }

    /** What a question is about: its search words (StudyPack.tokens) without asking words, plurals folded. */
    fun terms(t: String): Set<String> = StudyPack.tokens(t).map(::stem).filter { it !in ASKING && !it.all(Char::isDigit) }.toSet()

    private val NUM = Regex("""\d+(?:[.,/]\d+)*""")
    fun numbers(t: String): Set<String> = NUM.findAll(t).map { it.value.replace(",", "") }.toSet()

    class Match(val qa: StudyPack.Qa, val score: Double, val chapterLevel: Boolean = false)

    /** One word of the question found in [doc]: the same word, or the same word with an ending ("तोड़" / "तोड़ने",
     *  "magnet" / "magnetic"; Hindi is compared without vowel signs, so its stems are short). */
    private fun found(t: String, doc: Set<String>): Boolean = t in doc || doc.any { d ->
        val (a, b) = if (t.length <= d.length) t to d else d to t
        b.startsWith(a) && (a.length >= 4 || (a.length >= 2 && a.first() in 'ऀ'..'ॿ' && b.length - a.length <= 2))
    }

    private val PART = Regex("""(?<=[?।.!])\s+""")

    /** The bank row whose question is closest to [q] in [lang], or null when none is close enough (see above).
     *  A bank question of several sentences ("Riya has … . What …?") is matched by its best sentence too. */
    fun best(q: String, lang: String, rows: List<StudyPack.Qa>): Match? {
        val mine = rows.filter { it.lang == lang }
        if (mine.isEmpty()) return null
        val qt = terms(q)
        if (qt.isEmpty()) return null
        val docs = mine.map { terms(it.question) }
        val df = HashMap<String, Int>()
        for (d in docs) for (t in d) df[t] = (df[t] ?: 0) + 1
        fun idf(t: String) = ln(1.0 + mine.size / (1.0 + (df[t] ?: 0)))
        val qNums = numbers(q)
        val ask = ask(q)
        val qWeight = qt.sumOf(::idf)
        var best: Match? = null
        for ((i, row) in mine.withIndex()) {
            val d = docs[i]
            if (qt.none { it in d }) continue                  // cheap pre-filter: one word exactly in common
            val shared = qt.filter { found(it, d) }
            if (shared.size < 2 && !(qt.size == 1 && shared.size == 1 && d.size <= 2)) continue
            if (!numbers(row.question).containsAll(qNums)) continue
            val qCov = shared.sumOf(::idf) / qWeight
            if (qCov < 0.75) continue
            val parts = listOf(d) + PART.split(row.question).takeIf { it.size > 1 }.orEmpty().map { terms(it) }.filter { it.isNotEmpty() }
            val rCov = parts.maxOf { part -> part.filter { w -> found(w, qt) }.sumOf(::idf) / part.sumOf(::idf) }
            // every word of the question found: the bank question may say more ("… joined together and are
            // sometimes called Eurasia"); otherwise it must not say much more than was asked
            if (rCov < (if (shared.size == qt.size) 0.4 else 0.5)) continue
            var score = qCov + rCov
            if (ask == Ask.EXAMPLE && (EXAMPLE.containsMatchIn(row.question) || row.kind == "real_life")) score += 0.3
            if (ask == Ask.EXPLAIN && row.kind in EXPLAINS) score += 0.1
            if (best == null || score > best.score) best = Match(row, score)
        }
        return best
    }

    /** The bank row whose question MEANS what [q] asks, for a question [best] did not match by its words
     *  ("Why does a huge iron ship float while an iron nail sinks?" / "A big iron ship floats on the sea, but a
     *  small iron nail sinks. How can this be?"). [qv] is the question's EmbeddingGemma vector (Embedder.query),
     *  each row's [StudyPack.Qa.vec] its bank question's. Rules: the same language; cosine at least
     *  [StudyPack.BankEmbedding.minCosine] (0.70, picked on our own rewordings: edtech/packs/vectors/qa_bench.py);
     *  every number in [q] in the bank question (a different sum is a different question); and one word in common,
     *  unless the cosine is very high (a Hinglish question against a Devanagari one shares no spelling). */
    fun byMeaning(q: String, qv: FloatArray, lang: String, rows: List<StudyPack.Qa>, e: StudyPack.BankEmbedding): Match? {
        val v = VecMath.truncate(qv, e.dims)
        if (v.size != e.dims) return null
        val qt = terms(q)
        val qNums = numbers(q)
        var best: Match? = null
        for (row in rows) {
            if (row.lang != lang) continue
            val rv = row.vec ?: continue
            if (rv.size != e.dims) continue
            var s = 0.0
            for (j in 0 until e.dims) s += rv[j] * v[j]
            if (s < e.minCosine || (best != null && s <= best.score)) continue
            if (!numbers(row.question).containsAll(qNums)) continue
            if (s < SURE_COSINE) {
                val d = terms(row.question)
                if (qt.none { found(it, d) }) continue
            }
            best = Match(row, s)
        }
        return best
    }

    /** A cosine this high needs no word in common (see [byMeaning]). */
    const val SURE_COSINE = 0.85

    private val EXPLAINS = setOf("concept", "explain", "short")

    /** "Give me an example from Exploring Magnets": the question names chapter [chapterNo] ([chapterName]) and
     *  asks for an example or an explanation with nothing else; the chapter's first example row (or real-life
     *  row), or its first concept row. Null for a plain question, or when the bank has no such row. */
    fun forChapter(q: String, lang: String, rows: List<StudyPack.Qa>, chapterNo: Int, chapterName: String): Match? {
        val ask = ask(q)
        if (ask == Ask.FACT || chapterNo <= 0) return null
        if (terms(q.replace(chapterName, " ", ignoreCase = true)).isNotEmpty()) return null
        val mine = rows.filter { it.lang == lang && it.chapterNo == chapterNo }
        val pick = if (ask == Ask.EXAMPLE)
            mine.firstOrNull { EXAMPLE.containsMatchIn(it.question) } ?: mine.firstOrNull { it.kind == "real_life" }
        else mine.firstOrNull { it.kind == "concept" } ?: mine.firstOrNull { it.kind in EXPLAINS }
        return pick?.let { Match(it, 1.0, chapterLevel = true) }
    }

    private val SENTENCE = Regex("""(?<=[।.!?])\s+""")

    /** The [k] sentences of [text] that fit [q] best, in their own order: for an example, the ones that give one
     *  first; ties go to the earlier sentence. With no word in common, the first [k] sentences. */
    fun sentences(q: String, text: String, k: Int = 2): String {
        val ss = SENTENCE.split(text.trim()).map { it.trim() }.filter { it.isNotEmpty() }
        if (ss.size <= k) return ss.joinToString(" ")
        val qt = terms(q)
        val wantExample = ask(q) == Ask.EXAMPLE
        val scored = ss.mapIndexed { i, s ->
            val hit = terms(s).count { it in qt }.toDouble() + (if (wantExample && GIVES_EXAMPLE.containsMatchIn(s)) 1.5 else 0.0)
            Triple(i, s, hit)
        }
        if (scored.all { it.third == 0.0 }) return ss.take(k).joinToString(" ")
        return scored.sortedWith(compareByDescending<Triple<Int, String, Double>> { it.third }.thenBy { it.first })
            .take(k).sortedBy { it.first }.joinToString(" ") { it.second }
    }
}

/**
 * Questions the phone cannot know offline: today's news, a match result, the weather, prices. A small model
 * answering them makes things up ("आज क्रिकेट मैच कौन जीता?" got an invented winner), so they get an honest
 * reply instead. And the date and time, which the phone's clock does know.
 *
 * Live: a "when" word (today, now, latest, आज, अभी, ताज़ा, कल …) together with a live topic (news, match, score,
 * won, weather, price, election …), or a fixed phrase ("latest news", "आज की खबर"). Not live: a word problem
 * (two or more numbers: "Today Ravi bought 3 pens at a price of 5 each…"), or a question about a lesson
 * ("आज हमने कक्षा में मौसम के बारे में पढ़ा…").
 */
object LiveGuard {
    private fun words(q: String): List<String> = Regex("""[\p{L}\p{M}\p{N}']+""").findAll(q.lowercase()).map { it.value }.toList()

    private val WHEN = setOf("today", "today's", "todays", "tonight", "now", "latest", "live", "yesterday", "currently",
        "recent", "recently", "aaj", "abhi", "kal", "आज", "अभी", "कल", "ताज़ा", "ताजा", "लाइव", "हाल")
    private val LIVE = setOf("news", "headline", "headlines", "score", "scores", "match", "won", "win", "wins", "winner",
        "weather", "price", "prices", "stock", "stocks", "sensex", "nifty", "election", "elections", "ipl", "cricket",
        "trending", "petrol", "khabar", "samachar", "jeeta", "jeeti", "mausam",
        "ख़बर", "खबर", "ख़बरें", "खबरें", "समाचार", "मैच", "स्कोर", "जीता", "जीती", "जीते", "हारा", "हारी", "मौसम", "भाव",
        "दाम", "कीमत", "क़ीमत", "शेयर", "चुनाव", "क्रिकेट", "आईपीएल", "पेट्रोल")
    private val ALWAYS = Regex("""(?i)\b(latest|breaking) news\b|\blive score\b|\bnews today\b|\btoday'?s news\b|ताज़ा ख़बर|ताजा खबर|आज की ख़बर|आज की खबर|आज का समाचार|आज के समाचार|लाइव स्कोर|aaj ki khabar""")
    private val LESSON = setOf("पढ़ा", "पढ़ाया", "सीखा", "पाठ", "अध्याय", "कक्षा", "learnt", "learned", "studied", "chapter", "lesson", "class")
    private val NUM = Regex("""\d+""")

    fun isLive(q: String): Boolean {
        val w = words(q)
        if (w.any { it in LESSON }) return false
        if (NUM.findAll(q).count() >= 2) return false
        return ALWAYS.containsMatchIn(q) || (w.any { it in WHEN } && w.any { it in LIVE })
    }

    fun liveReply(hi: Boolean): String = if (hi)
        "मैं इंटरनेट के बिना चलता हूँ, इसलिए आज की ख़बरें, मैच के नतीजे, मौसम या भाव मुझे पता नहीं होते। " +
            "इसके लिए अख़बार, रेडियो या टीवी देखो, या किसी बड़े से पूछो। पढ़ाई का कोई सवाल हो तो ज़रूर पूछो!"
    else "I work without the internet, so I can't know today's news, match results, the weather or prices. " +
        "Check a newspaper, the radio or TV, or ask a grown-up. Ask me any study question!"

    private val CLOCK = Regex("""(?i)\bwhat('?s| is) the (time|date)( now| today| right now)?\s*\??\s*$|\bwhat time is it\b|\bwhat day is (it|today)\b|\btoday'?s date\b|\bdate today\b|कितने बजे|कितना बजा|क्या समय (हुआ|है)|क्या टाइम (हुआ|है)|टाइम क्या (हुआ|है)|समय क्या (हुआ|है)|आज (की )?(कौन सी|क्या) (तारीख़?|डेट)|आज (की )?(तारीख़?|डेट) (क्या|कौन सी)|आज कौन सा (दिन|वार)|आज क्या दिन है|\baaj kya date\b|\bkitne baje\b|\btime kya hua\b""")

    fun isClock(q: String): Boolean = CLOCK.containsMatchIn(q)

    /** "अभी 21:40 बजे हैं। आज बुधवार, 16 दिसंबर 2026 है।" from the phone's clock. */
    fun clockReply(hi: Boolean, now: java.util.Date = java.util.Date()): String {
        val loc = if (hi) java.util.Locale("hi", "IN") else java.util.Locale.ENGLISH
        val time = java.text.SimpleDateFormat("HH:mm", java.util.Locale.ENGLISH).format(now)
        val day = java.text.SimpleDateFormat("EEEE, d MMMM yyyy", loc).format(now)
        return if (hi) "अभी $time बजे हैं। आज $day है (फ़ोन की घड़ी से)।" else "It is $time now. Today is $day (from the phone's clock)."
    }
}
