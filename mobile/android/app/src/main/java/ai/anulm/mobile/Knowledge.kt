package ai.anulm.mobile

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.ln

/**
 * The offline knowledge pack (assets/knowledge.json, built by mobile/knowledge/build_asset.py).
 * A port of mobile/knowledge/knowledge.py: same normalisation, stopwords, weights and
 * thresholds, all read from the asset. selfTest() replays the PC's golden plans so the two
 * cannot drift apart.
 *
 * plan(q) -> card (show checked safety text, generate nothing), read (the model reads three
 * passages, its short answer is kept only if grounded in the match) or free (plain answer).
 * This file is pure ASCII on purpose: Hindi text lives in the asset.
 */
class Knowledge(json: String) {
    class Passage(val id: String, val lang: String, val safety: Boolean, val title: String,
                  val text: String, val keys: Set<String>, val titleT: Set<String>, val textT: Set<String>)
    data class Plan(val mode: String, val lang: String, val hits: List<Passage>, val question: String)

    private val cfg = JSONObject(json)
    private val wKeys = cfg.getJSONObject("weights").getDouble("keys")
    private val wTitle = cfg.getJSONObject("weights").getDouble("title")
    private val wText = cfg.getJSONObject("weights").getDouble("text")
    private val readMin = cfg.getDouble("read_min")
    private val cardMin = cfg.getDouble("card_min")
    private val coverMin = cfg.getDouble("cover_min")
    private val strongScore = cfg.getDouble("strong_score")
    private val creative = cfg.getJSONArray("creative").let { a -> (0 until a.length()).map { a.getString(it) }.toHashSet() }
    private val prefixMin = cfg.getInt("prefix_min")
    private val punct = cfg.getString("punct").toSet()
    private val stop = cfg.getJSONArray("stop").let { a -> (0 until a.length()).map { a.getString(it) }.toHashSet() }
    private val fillers = cfg.getJSONObject("fillers")
    val templates: JSONObject = cfg.getJSONObject("templates")
    val labels: JSONObject = cfg.getJSONObject("labels")

    val passages: List<Passage> = cfg.getJSONArray("passages").let { a ->
        (0 until a.length()).map { i ->
            val p = a.getJSONObject(i)
            Passage(p.getString("id"), p.getString("lang"), p.getBoolean("safety"), p.getString("title"),
                p.getString("text"), terms(p.getString("keys")).toSet(), terms(p.getString("title")).toSet(),
                terms(p.getString("text")).toSet())
        }
    }
    private val n = passages.groupingBy { it.lang }.eachCount()
    private val df: Map<String, Map<String, Int>> = passages.groupBy { it.lang }.mapValues { (_, ps) ->
        val m = HashMap<String, Int>()
        for (p in ps) for (t in p.keys + p.titleT + p.textT) m[t] = (m[t] ?: 0) + 1
        m
    }

    // ------------------------------------------------------------ text, as in knowledge.py
    /** Lowercase, strip edge punctuation, drop the nukta, fold chandrabindu into anusvara. */
    fun norm(word: String): String =
        word.lowercase().trim { it in punct }.replace("़", "").replace('ँ', 'ं')

    private fun split(t: String): List<String> =
        t.split(Regex("[\\s\\u00A0]+")).filter { it.isNotEmpty() }

    fun terms(text: String): List<String> = split(text.replace("/", " ").replace("-", " "))
        .map { norm(it) }
        .filter { w -> w.isNotEmpty() && w !in stop && (if (w.all { it.isDigit() }) w.length >= 3 else w.length > 1) }

    private fun match(q: String, field: Set<String>): Boolean {
        if (q in field) return true
        if (q.length >= prefixMin)
            for (f in field) if (f.length >= prefixMin && (f.startsWith(q) || q.startsWith(f))) return true
        return false
    }

    fun langOf(text: String) = if (text.any { it in 'ऀ'..'ॿ' }) "hi" else "en"

    private fun idf(lang: String, t: String): Double = ln(1.0 + n.getValue(lang) / ((df[lang]?.get(t) ?: 0) + 0.5))

    // ------------------------------------------------------------ search and plan
    fun search(question: String, k: Int = 3): List<Pair<Double, Passage>> {
        val lang = langOf(question)
        val qs = terms(question).distinct()
        val scored = ArrayList<Pair<Double, Passage>>()
        for (p in passages) {
            if (p.lang != lang) continue
            var s = 0.0; var hit = 0; var strong = false
            for (q in qs) {
                val w = if (match(q, p.keys)) wKeys else if (match(q, p.titleT)) wTitle
                        else if (match(q, p.textT)) wText else 0.0
                if (w > 0) { s += w * idf(lang, q); hit++; strong = strong || w >= wTitle }
            }
            if (strong && (hit >= coverMin * qs.size - 1e-9 || s >= strongScore)) scored.add(s to p)
        }
        return scored.sortedByDescending { it.first }.take(k)
    }

    private fun searchAll(question: String): List<Passage> {
        val lang = langOf(question)
        val qs = terms(question).distinct()
        return passages.filter { it.lang == lang }.map { p ->
            val all = p.keys + p.titleT + p.textT
            qs.filter { match(it, all) }.sumOf { idf(lang, it) } to p
        }.filter { it.first > 0 }.sortedByDescending { it.first }.map { it.second }
    }

    /** "Tell me a story", "write a poem": something to write, not a fact to look up (knowledge.json "creative"). */
    fun isCreative(question: String): Boolean = split(question).any { norm(it) in creative }

    /** A story or poem to write ("tell me a short story about a farmer", "ek kavita sunao"), not a question about
     *  one in a book ("What is the moral of the story?", "कविता का कवि कौन है?"). */
    fun wantsWriting(question: String): Boolean = isCreative(question) && !ASKS_ABOUT.containsMatchIn(question)
    private val ASKS_ABOUT = Regex("""\b(what|who|whom|whose|why|how|which|when|where|moral|character|poet|author|writer|lesson|chapter|meaning|summary|title|kya|kaun|kyon|kyun|kaise|kab|kahan)\b|क्या|कौन|क्यों|कैसे|कब|कहाँ|पाठ|अर्थ|कवि|लेखक|सार|शीर्षक""", RegexOption.IGNORE_CASE)

    fun plan(question: String): Plan {
        val lang = langOf(question)
        if (isCreative(question)) return Plan("free", lang, emptyList(), question)
        val hits = search(question, 2)
        if (hits.isEmpty() || hits[0].first < readMin) return Plan("free", lang, emptyList(), question)
        if (hits[0].second.safety && hits[0].first >= cardMin) {
            val cards = hits.filter { it.second.safety && it.first >= 0.6 * hits[0].first }.map { it.second }
            return Plan("card", lang, cards, question)
        }
        return Plan("read", lang, listOf(hits[0].second), question)
    }

    /** Three passages: the model was trained on three when the answer is there (two when not). */
    fun readerPassages(plan: Plan, alt: Boolean = false): List<Passage> {
        val right = plan.hits[0]
        val rest = searchAll(plan.question).filter { it !== right }.take(2).toMutableList()
        val f = fillers.getJSONArray(plan.lang)
        for (i in 0 until f.length()) {
            if (rest.size >= 2) break
            val id = f.getString(i)
            if (id != right.id && rest.none { it.id == id })
                rest.add(passages.first { it.lang == plan.lang && it.id == id })
        }
        if (alt) return rest.take(1) + listOf(right) + rest.drop(1)
        return if (plan.lang == "en") listOf(right) + rest else rest + listOf(right)
    }

    /** Two readings agree when the shorter one's words are mostly inside the longer one. */
    fun agree(a: String, b: String): Boolean {
        fun ws(t: String) = split(t.replace("-", " ")).map { norm(it) }.filter { it.isNotEmpty() }
        val wa = ws(a); val wb = ws(b)
        if (wa.isEmpty() || wb.isEmpty()) return false
        val (short, long) = if (wa.size <= wb.size) wa to wb.toSet() else wb to wa.toSet()
        return short.count { it in long } >= 0.8 * short.size
    }

    fun readPrompt(question: String, ps: List<Passage>): String {
        val lang = langOf(question)
        val qword = if (lang == "en") "Question" else "प्रश्न"
        val body = ps.mapIndexed { i, p -> "[${i + 1}] ${p.text}" }.joinToString("\n\n")
        return templates.getString("rc-$lang").replace("{q}", "$body\n\n$qword: $question")
    }

    /** The reader is extractive: keep its answer only if >= 80% of its words are in the passage. */
    fun grounded(answer: String, p: Passage): Boolean {
        fun ws(t: String) = split(Regex("(?<=\\d),(?=\\d)").replace(t, "").replace("-", " "))
            .map { norm(it) }.filter { it.isNotEmpty() }
        val a = ws(answer)
        val low = answer.trim().lowercase()
        if (a.isEmpty() || low.startsWith("not found") || low.startsWith("[") ||
            low.startsWith("अनुच्छेदों में")) return false
        val grams = (0 until maxOf(0, a.size - 3)).map { a.subList(it, it + 4) }
        if (grams.size != grams.toSet().size) return false
        val words = ws(p.text).toSet()
        return a.count { it in words } >= 0.8 * a.size
    }

    /** Replays the PC's plans for the retrieval check questions; returns (passed, total, first failure). */
    fun selfTest(): Triple<Int, Int, String> {
        var ok = 0; var total = 0; var fail = ""
        val g = cfg.getJSONArray("golden_plans")
        for (i in 0 until g.length()) {
            val c = g.getJSONObject(i)
            val pl = plan(c.getString("q"))
            val want = c.getJSONArray("hits").let { a -> (0 until a.length()).map { a.getString(it) } }
            var good = pl.mode == c.getString("mode") && pl.hits.map { it.id } == want
            if (good && pl.mode == "read") {
                val wr = c.getJSONArray("reader").let { a -> (0 until a.length()).map { a.getString(it) } }
                val wa = c.getJSONArray("reader_alt").let { a -> (0 until a.length()).map { a.getString(it) } }
                good = readerPassages(pl).map { it.id } == wr && readerPassages(pl, alt = true).map { it.id } == wa
            }
            total++; if (good) ok++ else if (fail.isEmpty()) fail = "${c.getString("q")} -> ${pl.mode} ${pl.hits.map { it.id }}"
        }
        val gg = cfg.getJSONArray("golden_grounded")
        for (i in 0 until gg.length()) {
            val c = gg.getJSONObject(i)
            val p = passages.first { it.lang == c.getString("lang") && it.id == c.getString("passage") }
            total++
            if (grounded(c.getString("answer"), p) == c.getBoolean("want")) ok++
            else if (fail.isEmpty()) fail = "grounded(${c.getString("answer")})"
        }
        val ga = cfg.getJSONArray("golden_agree")
        for (i in 0 until ga.length()) {
            val c = ga.getJSONObject(i)
            total++
            if (agree(c.getString("a"), c.getString("b")) == c.getBoolean("want")) ok++
            else if (fail.isEmpty()) fail = "agree(${c.getString("a")}, ${c.getString("b")})"
        }
        return Triple(ok, total, fail)
    }
}
