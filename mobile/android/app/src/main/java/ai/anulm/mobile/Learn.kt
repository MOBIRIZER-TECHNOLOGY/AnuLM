package ai.anulm.mobile

import org.json.JSONObject
import java.text.Normalizer

/**
 * Checks a child's answer (typed, spoken or tapped) against a step's `accept` groups: every group must be in the
 * answer, a group counts when one of its words or phrases is there (PointCheck's rule: a long word may differ by
 * one letter or carry an ending). On top of that:
 *  - Hindi: the danda is punctuation; nukta, chandrabindu and long/short vowel signs are not told apart, so a
 *    spoken "पानि" or a typed "पानी।" both count for "पानी".
 *  - Numbers: a numeric alternative ("46", "7/8") is compared as a number with every number in the answer, so
 *    "46 m", "४६", "forty six", "छियालीस" and "0.875" for 7/8 all count; units are ignored.
 * A wrong mcq option never passes: [Learn.judge] goes by the option tapped first.
 */
object Answers {
    private val NUM = Regex("""-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?""")

    /** Devanagari digits to ASCII, "−" to "-". */
    fun ascii(s: String): String = buildString { for (c in s) append(when (c) { in '०'..'९' -> '0' + (c - '०'); '−', '–' -> '-'; else -> c }) }

    /** The number an alternative stands for ("46", "-3", "−3 °C", "7/8", "12 cm", "0.875"), or null when it is
     *  words ("0 के बाईं ओर", "2 × 3"): a number, then at most a short unit of one or two words. */
    fun num(alt: String): Double? {
        val t = ascii(alt).trim().replace(",", "")
        val m = Regex("""^(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)\s*(.*)$""").find(t) ?: return null
        val tail = m.groupValues[2].trim()
        if (tail.isNotEmpty() && (tail.any { it.isDigit() } || tail.split(Regex("\\s+")).size > 2 || tail.length > 16 ||
                tail.first() in "+-*/×÷=x")) return null
        return frac(m.groupValues[1].replace(" ", ""))
    }

    private fun frac(t: String): Double? = if ('/' in t) t.split('/').let { p ->
        val a = p[0].trim().toDoubleOrNull(); val b = p[1].trim().toDoubleOrNull()
        if (a == null || b == null || b == 0.0) null else a / b } else t.toDoubleOrNull()

    /** Every number in an answer, in order: digits (Devanagari too; the sign kept, so "-3" is not 3), fractions as
     *  their value ("3/8" is not "8/3"); when there are no digits, number words in English or Hindi. */
    fun numbers(s: String): List<Double> {
        val t = ascii(s).replace(Regex("""(?<=\d),(?=\d{3})"""), "")
        val out = NUM.findAll(t).mapNotNull { m ->
            // "5-3": a minus between two numbers is subtraction, not the sign of 3
            val sub = m.value.startsWith("-") && m.range.first > 0 && t.substring(0, m.range.first).trimEnd().lastOrNull()?.let { it.isDigit() || it == ')' } == true
            frac(m.value.replace(" ", "").let { if (sub) it.removePrefix("-") else it })
        }.toList()
        return out.ifEmpty { wordNumbers(t) }
    }

    /** The child's number: the last number written ("1 + 2 + 3 + 4 = 10", "-3 °C"), or the first when the answer
     *  starts with it and goes on in words ("10, because ..."). */
    fun answerNumbers(s: String): List<Double> {
        val all = numbers(s)
        if (all.isEmpty()) return emptyList()
        val first = Regex("""^\s*-?\d""").containsMatchIn(ascii(s)) && !Regex("""^\s*-?[\d./\s]+[+\-*/×÷=x]""").containsMatchIn(ascii(s))
        return listOfNotNull(all.last(), if (first) all.first() else null).distinct()
    }

    fun same(a: Double, b: Double): Boolean {
        if (kotlin.math.abs(a - b) <= 1e-6 * maxOf(1.0, kotlin.math.abs(b))) return true
        // A non-whole answer written to two places: 0.88 for 7/8
        return b != kotlin.math.floor(b) && kotlin.math.abs(a - b) < 0.0051 && a.toString().substringAfter('.').length <= 2
    }

    private val EN_UNITS = listOf("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
    private val EN_TENS = mapOf("twenty" to 20, "thirty" to 30, "forty" to 40, "fourty" to 40, "fifty" to 50, "sixty" to 60, "seventy" to 70, "eighty" to 80, "ninety" to 90)
    private val HI_WORDS: Map<String, Int> by lazy {
        val list = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस " +
            "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस " +
            "इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ " +
            "इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी " +
            "इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे").split(' ')
        val m = HashMap<String, Int>()
        list.forEachIndexed { i, w -> m[soft(w)] = i }
        for ((w, v) in listOf("छः" to 6, "छे" to 6, "पांच" to 5, "पन्द्रह" to 15)) m[soft(w)] = v
        m
    }

    /** Numbers said in words: "forty six", "one hundred and twenty", "छियालीस", "एक सौ बीस". */
    fun wordNumbers(s: String): List<Double> {
        val words = Regex("""[\p{L}\p{M}]+""").findAll(s.lowercase()).map { it.value }.toList()
        val out = ArrayList<Double>()
        var total = 0L; var cur = 0L; var any = false; var neg = false
        fun flush() { if (any) out += (if (neg) -1 else 1) * (total + cur).toDouble(); total = 0; cur = 0; any = false; neg = false }
        for (w in words) {
            val sw = soft(w)
            val small = EN_UNITS.indexOf(w).takeIf { it >= 0 } ?: EN_TENS[w] ?: HI_WORDS[sw]
            when {
                small != null -> { cur += small; any = true }
                (w == "hundred" || sw == soft("सौ")) && any -> cur = maxOf(cur, 1) * 100
                (w == "thousand" || sw == soft("हज़ार") || sw == soft("हजार")) && any -> { total += maxOf(cur, 1) * 1000; cur = 0 }
                w == "and" && any -> {}
                (w == "minus" || w == "negative" || sw == soft("माइनस") || sw == soft("ऋण")) && !any -> neg = true
                else -> flush()
            }
        }
        flush()
        return out
    }

    /** Hindi spelled loosely: no nukta, chandrabindu as anusvara, long vowels as short ones; English lower case. */
    fun soft(s: String): String {
        val n = Normalizer.normalize(s.lowercase(), Normalizer.Form.NFC)
        val b = StringBuilder()
        for (c in Normalizer.normalize(n, Normalizer.Form.NFD)) when (c) {
            '़' -> {}                       // nukta
            'ँ' -> b.append('ं')       // ँ -> ं
            'ी' -> b.append('ि'); 'ू' -> b.append('ु'); 'ई' -> b.append('इ'); 'ऊ' -> b.append('उ')
            '।', '॥' -> b.append(' ')  // danda
            else -> b.append(c)
        }
        return Normalizer.normalize(b.toString(), Normalizer.Form.NFC)
    }

    fun words(s: String): List<String> = PointCheck.norm(soft(ascii(ai.anulm.sdk.rag.TextNorm.clean(s)))).split(' ').filter { it.isNotEmpty() }

    private val NEG = setOf("non", "un", "dis")

    /** One alternative's words are all in [given] (loose Hindi, one letter off for words of 5+, endings for 4+). */
    private fun has(alt: String, given: List<String>): Boolean {
        val ws = words(alt)
        if (ws.isEmpty()) return false
        return ws.all { w -> given.indices.any { k -> val t = given[k]
            (t == w || (!PointCheck.negated(t, w) && ((w.length >= 5 && PointCheck.edit1(t, w)) || (w.length >= 4 && t.startsWith(w))))) &&
                !(k > 0 && given[k - 1] in NEG && given[k - 1] !in ws) } }
    }

    fun group(alts: List<String>, given: String): Boolean {
        val nums = alts.mapNotNull { num(it) }
        if (nums.isNotEmpty() && answerNumbers(given).any { g -> nums.any { same(g, it) } }) return true
        val text = alts.filter { num(it) == null }
        if (text.isEmpty()) return false
        if (PointCheck.found(text, given)) return true
        val gw = words(given)
        return text.any { has(it, gw) }
    }

    /** Right when every accept group is in the answer. */
    fun ok(accept: List<List<String>>, given: String): Boolean =
        given.isNotBlank() && accept.isNotEmpty() && accept.all { group(it, given) }
}

/** Learn mode: a chapter taught in small steps (the pack's learn.jsonl, or steps made from its chunks). */
object Learn {
    class Step(val id: String, val chapterNo: Int, val chapter: String, val lang: String, val step: Int, val chunk: String,
               val bit: String, val type: String, val q: String, val options: List<String>, val answer: String,
               val accept: List<List<String>>, val hint: String, val explain: String, val made: Boolean = false)

    fun parse(o: JSONObject): Step = Step(o.getString("id"), o.optInt("chapter_no"), o.optString("chapter"), o.optString("lang", "hi"),
        o.optInt("step", 1), o.optString("chunk"), o.getString("bit"), o.optString("type", "short"), o.getString("q"),
        mixed(o.getString("id"), o.optJSONArray("options")?.let { a -> (0 until a.length()).map { a.getString(it) } }.orEmpty()), o.optString("answer"),
        o.optJSONArray("accept")?.let { a -> (0 until a.length()).map { i -> a.getJSONArray(i).let { x -> (0 until x.length()).map { x.getString(it) } } } }.orEmpty(),
        o.optString("hint"), o.optString("explain"))

    /** The pack's options in a fixed mixed order per step (the same on every open and after turning the phone): the
     *  learn.jsonl files list the right answer first, and a child should not learn that "A" is always right. */
    fun mixed(id: String, options: List<String>): List<String> =
        if (options.size < 2) options else options.shuffled(java.util.Random(id.hashCode().toLong() * 31 + 17))

    /** Small words left out when matching an answer to an option ("A butterfly" = "butterfly"). */
    private val FILLER = setOf("a", "an", "the", "of", "to", "is", "it", "its", "my", "answer", "ans", "option",
        "के", "की", "का", "है", "हैं", "में", "से", "उत्तर", "विकल्प").map { Answers.soft(it) }.toSet()

    private fun content(s: String): List<String> = Answers.words(s).filter { it !in FILLER }

    /** What an answer says about an mcq's options. */
    sealed interface Pick { data class One(val i: Int) : Pick; data object Several : Pick; data object None : Pick }

    /** The option an answer names: its letter ("b", "(b)", "ख"), the same number ("-3" is not "3"), the option's
     *  words all in the answer, or the answer's words all in just one option ("left" for "To the left of 0").
     *  [Pick.Several] when it fits more than one ("Ramu has three goats" for options Ramu / three / goats). */
    fun option(options: List<String>, given: String): Pick {
        val g = content(given)
        if (given.isBlank()) return Pick.None
        // the very words of one option first (also before a letter: options "The", "A", "An"; articles count here: "a orange" is not "an orange")
        fun plain(t: String) = Answers.words(t).joinToString(" ")
        options.indices.filter { plain(options[it]) == plain(given) }.let { if (it.size == 1) return Pick.One(it[0]) }
        val letter = Regex("""^\(?\s*([a-dA-Dकखगघ])\s*[).]?$""").find(given.trim())?.groupValues?.get(1)?.lowercase()
        if (letter != null) {
            val i = "abcd".indexOf(letter).takeIf { it >= 0 } ?: "कखगघ".indexOf(letter)
            if (i in options.indices) return Pick.One(i)
        }
        val gn = Answers.answerNumbers(given)
        val nums = options.map { Answers.num(it) }
        if (nums.all { it != null } && gn.isNotEmpty()) {
            val hit = options.indices.filter { i -> gn.any { Answers.same(it, nums[i]!!) } }
            return if (hit.size == 1) Pick.One(hit[0]) else if (hit.isEmpty()) Pick.None else Pick.Several
        }
        options.indices.filter { content(options[it]) == g }.let { if (it.size == 1) return Pick.One(it[0]) }
        val inAnswer = options.indices.filter { i -> content(options[i]).let { ws -> ws.isNotEmpty() && Answers.group(listOf(ws.joinToString(" ")), given) } }
        if (inAnswer.size == 1) return Pick.One(inAnswer[0])
        if (inAnswer.size > 1) {
            // one option holding all the others' words ("left of 0" and "0"): the longest one
            val longest = inAnswer.maxBy { content(options[it]).size }
            return if (inAnswer.all { it == longest || content(options[longest]).containsAll(content(options[it])) }) Pick.One(longest) else Pick.Several
        }
        if (g.isEmpty()) return Pick.None
        val holds = options.indices.filter { i -> val ow = content(options[i]); g.all { w -> ow.any { o -> o == w || (w.length >= 4 && o.startsWith(w)) } } }
        return when (holds.size) { 1 -> Pick.One(holds[0]); 0 -> near(options, given); else -> Pick.Several }
    }

    /** Last try for a misread or misheard option ("काबोहाइड्रे" for "कार्बोहाइड्रेट", "like anet" for "Like a net"):
     *  letters only, spaces ignored; the one option within a third of its length in edits, clearly nearer than the rest. */
    private fun near(options: List<String>, given: String): Pick {
        val g = Answers.words(given).joinToString("")
        if (g.length < 4) return Pick.None
        val d = options.map { o -> Answers.words(o).joinToString("").let { edits(it, g).toDouble() / maxOf(it.length, g.length, 1) } }
        val best = d.indices.minBy { d[it] }
        val second = d.indices.filter { it != best }.minOfOrNull { d[it] } ?: 1.0
        return if (d[best] <= 0.34 && second - d[best] >= 0.2) Pick.One(best) else Pick.None
    }

    private fun edits(a: String, b: String): Int {
        var prev = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            val cur = IntArray(b.length + 1); cur[0] = i
            for (j in 1..b.length) cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
            prev = cur
        }
        return prev[b.length]
    }

    enum class Verdict { RIGHT, WRONG, PICK }

    /** Is [given] right for [s]? An mcq goes by the option the answer names (never straight by `accept`: a quoted
     *  sentence may hold the right word and the wrong ones); one that names several options is [Verdict.PICK],
     *  and one that names none is checked with `accept`. Other steps: `accept` (numbers by value). */
    fun judge(s: Step, given: String): Verdict {
        if (given.isBlank()) return Verdict.WRONG
        if (s.type == "mcq" && s.options.isNotEmpty()) when (val p = option(s.options, given)) {
            is Pick.One -> return if (s.options[p.i] == s.answer) Verdict.RIGHT else Verdict.WRONG
            Pick.Several -> return Verdict.PICK
            Pick.None -> {}
        }
        val ok = if (s.accept.isEmpty()) content(given) == content(s.answer) else Answers.ok(s.accept, given)
        return if (ok) Verdict.RIGHT else Verdict.WRONG
    }

    fun right(s: Step, given: String): Boolean = judge(s, given) == Verdict.RIGHT

    // ------------------------------------------------------------------ steps made from chunks
    private val SENT = Regex("""(?<=[।.!?])\s+""")
    private val WORD = Regex("""[\p{L}\p{M}\p{N}]+""")
    private val STOP = setOf("the", "and", "with", "from", "that", "this", "have", "your", "them", "they", "into", "when", "what",
        "which", "there", "their", "about", "also", "more", "very", "like", "make", "made", "word", "words", "thing", "things",
        "होता", "होती", "होते", "करते", "करती", "जाता", "जाती", "जाते", "इसलिए", "जैसे", "उसका", "उसकी", "हमारे", "अपने", "सकते", "कहते", "शब्द")

    fun sentences(text: String): List<String> = SENT.split(text.trim()).map { it.trim() }.filter { it.isNotEmpty() }

    /** A blank in [sentence]: the last number after "=" (maths), else the longest of [keys] that is a whole word of
     *  the sentence, used once in it; null when none fits. Returns (question with ____, answer). */
    fun blank(sentence: String, keys: Collection<String>, avoid: Set<String> = emptySet()): Pair<String, String>? {
        Regex("""=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)(?!.*=)""").find(sentence)?.let { m ->
            val g = m.groups[1]!!
            if (g.value !in avoid) return sentence.replaceRange(g.range, "____") to g.value
        }
        val toks = WORD.findAll(sentence).toList()
        val counts = toks.groupingBy { it.value.lowercase() }.eachCount()
        val best = keys.map { it.lowercase() }.filter { k -> (k.length >= 3 || (k.length >= 2 && k.any { it in 'ऀ'..'ॿ' })) &&
                k !in STOP && k !in avoid && counts[k] == 1 && k.toDoubleOrNull() == null }
            .maxByOrNull { it.length } ?: return null
        val tok = toks.first { it.value.lowercase() == best }
        return sentence.replaceRange(tok.range, "____") to tok.value
    }

    fun keyWords(c: StudyPack.Chunk): List<String> = WORD.findAll(c.keys).map { it.value }.distinct().toList()

    /** Key words of other chunks of the same language and script, as wrong options for an mcq on [answer]. */
    fun distractors(answer: String, own: StudyPack.Chunk?, others: List<StudyPack.Chunk>, n: Int, seed: Int): List<String> {
        val dev = answer.any { it in 'ऀ'..'ॿ' }
        val numeric = Answers.num(answer)
        if (numeric != null) {
            val v = numeric
            val cands = listOf(v + 1, v - 1, v * 2, v + 10, v / 2).filter { it != v && it >= 0 }.map { fmt(it) }.distinct()
            return cands.take(n)
        }
        val ownText = own?.text?.lowercase().orEmpty()
        val pool = others.filter { it.id != own?.id }.flatMap { c -> keyWords(c).filter { k ->
            WORD.findAll(c.text.lowercase()).any { it.value == k.lowercase() } } }
            .filter { k -> k.length >= 3 && k.lowercase() != answer.lowercase() && k.lowercase() !in STOP &&
                k.any { it in 'ऀ'..'ॿ' } == dev && WORD.findAll(ownText).none { it.value == k.lowercase() } }
            .distinctBy { it.lowercase() }
        if (pool.isEmpty()) return emptyList()
        val r = java.util.Random(seed.toLong() * 31 + answer.hashCode())
        return pool.shuffled(r).take(n)
    }

    fun fmt(v: Double): String = if (v == kotlin.math.floor(v)) v.toLong().toString() else "%.2f".format(java.util.Locale.ROOT, v).trimEnd('0')

    /** Steps for a chapter with no learn.jsonl: each chunk's text in bits of one or two sentences (at most 220
     *  characters); each bit asks for one of its words: the first as an mcq (wrong options from other chunks' key
     *  words), the others as fill-in-the-blanks. At most [max] steps; a bit with no word to ask about is skipped. */
    fun fromChunks(chunks: List<StudyPack.Chunk>, others: List<StudyPack.Chunk>, max: Int = 5): List<Step> {
        val out = ArrayList<Step>()
        for (c in chunks) {
            val ss = sentences(c.text)
            var i = 0
            val keys = keyWords(c) + WORD.findAll(c.topic).map { it.value }
            while (i < ss.size && out.size < max) {
                var bit = ss[i]; var j = i + 1
                if (j < ss.size && bit.length + ss[j].length + 1 <= 220 && bit.length < 90) { bit += " " + ss[j]; j++ }
                val used = out.map { it.answer.lowercase() }.toSet()
                // ask about a sentence of the bit, preferring one with "= number" or a key word
                val made = ss.subList(i, j).firstNotNullOfOrNull { s -> blank(s, keys, used)?.let { s to it } }
                i = j
                if (made == null || bit.length > 260) continue
                val (q, ans) = made.second
                val n = out.size + 1
                val mcq = out.none { it.type == "mcq" }
                val opts = if (mcq) distractors(ans, c, others, 2, n).let { d -> if (d.size < 2) null else (d + ans).shuffled(java.util.Random(n.toLong() + c.id.hashCode())) } else null
                val hi = c.lang == "hi"
                out += Step("auto_${c.id}_$n", 0, c.chapter, c.lang, n, c.id, bit, if (opts != null) "mcq" else "blank", q,
                    opts.orEmpty(), ans, listOf(listOf(ans)),
                    if (hi) "ऊपर का हिस्सा फिर से पढ़ो: जवाब उसी में है।" else "Read the bit above again: the answer is in it.",
                    if (hi) "सही शब्द है \"$ans\"।" else "The right word is \"$ans\".", made = true)
            }
            if (out.size >= max) break
        }
        return out
    }

    /** A chapter's steps in [lang]: the pack's own (learn.jsonl) in step order, else made from its chunks. */
    fun steps(p: StudyPack, chapterNo: Int, lang: String): List<Step> {
        val own = p.learn.filter { it.chapterNo == chapterNo && it.lang == lang }.sortedBy { it.step }
        if (own.isNotEmpty()) return own
        val chunks = p.chunks.filter { it.chapterNo == chapterNo && it.lang == lang }
        return fromChunks(chunks, p.chunks.filter { it.lang == lang }).map { s ->
            Step(s.id, chapterNo, s.chapter, s.lang, s.step, s.chunk, s.bit, s.type, s.q, s.options, s.answer, s.accept, s.hint, s.explain, true) }
    }

    /** The chapters a pack teaches in [lang]: (number, name), in order. */
    fun chapters(p: StudyPack, lang: String): List<Pair<Int, String>> {
        val mine = p.chunks.filter { it.lang == lang }.ifEmpty { p.chunks }
        return mine.map { it.chapterNo to it.chapter }.distinctBy { it.first }.sortedBy { it.first }
    }

    // ------------------------------------------------------------------ words for the child
    private val PRAISE_EN = listOf("Well done!", "Super!", "Yes, that's right!", "Great thinking!", "Shabash! Spot on.",
        "Brilliant!", "Correct! Keep going.", "You got it!")
    private val PRAISE_HI = listOf("शाबाश!", "बहुत बढ़िया!", "हाँ, बिल्कुल सही!", "वाह, क्या बात है!", "सही जवाब!", "एकदम सही!",
        "बढ़िया सोचा!", "ऐसे ही चलते रहो!")
    private val AGAIN_EN = listOf("Not quite. ", "Almost! ", "Good try. ")
    private val AGAIN_HI = listOf("थोड़ा सा चूक गए। ", "लगभग! ", "अच्छी कोशिश। ")

    fun praise(lang: String, n: Int): String = (if (lang == "hi") PRAISE_HI else PRAISE_EN).let { it[Math.floorMod(n, it.size)] }
    fun again(lang: String, n: Int): String = (if (lang == "hi") AGAIN_HI else AGAIN_EN).let { it[Math.floorMod(n, it.size)] }
}

/**
 * One Learn session, immutable (each answer gives a new Lesson, for the screen): the steps, where the child is,
 * how each finished step went (1 right first time, 2 right the second time, 0 shown the answer) and what to say now.
 */
data class Lesson(val packId: String, val title: String, val lang: String, val chapterNo: Int, val chapter: String,
                  val steps: List<Learn.Step>, val i: Int = 0, val tries: Int = 0, val results: List<Int> = emptyList(),
                  val feedback: Feedback? = null) {
    enum class Kind { RIGHT, RETRY, REVEAL, PICK }
    data class Feedback(val kind: Kind, val text: String, val given: String)

    val done: Boolean get() = i >= steps.size
    val step: Learn.Step? get() = steps.getOrNull(i)
    /** One star for each step answered right (first or second try). */
    val stars: Int get() = results.count { it > 0 }
    /** Waiting for the child's answer (not showing a result). */
    val waiting: Boolean get() = !done && (feedback == null || feedback.kind == Kind.RETRY || feedback.kind == Kind.PICK)
    /** Steps to look at again: missed, or right only at the second try. */
    val revisit: List<Learn.Step> get() = results.mapIndexedNotNull { k, r -> if (r != 1) steps[k] else null }

    fun answer(given: String): Lesson {
        val s = step ?: return this
        if (!waiting || given.isBlank()) return this
        val hi = lang == "hi"
        val v = Learn.judge(s, given)
        if (v == Learn.Verdict.PICK) return copy(feedback = Feedback(Kind.PICK,
            if (hi) "तुम्हारे जवाब में एक से ज़्यादा विकल्प हैं। ऊपर से सही वाला चुनो।" else "Your answer fits more than one option. Tap the one you mean.", given))
        return when {
            v == Learn.Verdict.RIGHT -> copy(results = results + (if (tries == 0) 1 else 2),
                feedback = Feedback(Kind.RIGHT, Learn.praise(lang, i * 3 + stars) + " ⭐", given))
            tries == 0 -> copy(tries = 1, feedback = Feedback(Kind.RETRY, Learn.again(lang, i) + s.hint +
                (if (hi) " फिर से कोशिश करो।" else " Try again."), given))
            else -> copy(results = results + 0, feedback = Feedback(Kind.REVEAL, (if (hi) "कोई बात नहीं। " else "That's okay. ") +
                s.explain + (if (hi) "\nसही उत्तर: " else "\nRight answer: ") + s.answer, given))
        }
    }

    fun next(): Lesson = if (feedback == null || feedback.kind == Kind.RETRY || feedback.kind == Kind.PICK) this else copy(i = i + 1, tries = 0, feedback = null)

    fun summary(): String {
        val hi = lang == "hi"
        val total = steps.size
        val head = if (hi) "अध्याय पूरा! ⭐ $stars / $total सितारे।" else "Chapter done! ⭐ $stars of $total stars."
        val again = revisit
        val tail = if (again.isEmpty()) (if (hi) " सब पहली बार में सही, शाबाश!" else " All right the first time, well done!")
            else (if (hi) "\nइन्हें फिर से देखो:\n" else "\nLook at these again:\n") + again.joinToString("\n") { "• " + it.q }
        return head + tail
    }
}

/** A pack's chapter for the chapter list: its number, its name in English and Hindi, and its topics. */
data class ChapterInfo(val no: Int, val titleEn: String, val titleHi: String, val topics: List<String>, val topicsHi: List<String> = emptyList()) {
    fun title(lang: String) = if (lang == "hi") titleHi.ifEmpty { titleEn } else titleEn.ifEmpty { titleHi }

    companion object {
        /** Every chapter of [p] with chunks, in order (a Hindi-only pack has the Hindi name in both). */
        fun of(p: StudyPack): List<ChapterInfo> = p.chunks.groupBy { it.chapterNo }
            .toSortedMap().map { (no, cs) ->
                val en = cs.filter { it.lang == "en" }; val hi = cs.filter { it.lang == "hi" }
                ChapterInfo(no, en.firstOrNull()?.chapter ?: hi.first().chapter, hi.firstOrNull()?.chapter ?: en.first().chapter,
                    (en.ifEmpty { hi }).map { it.topic }.distinct(), (hi.ifEmpty { en }).map { it.topic }.distinct())
            }
    }
}
