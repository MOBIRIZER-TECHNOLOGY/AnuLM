package ai.anulm.mobile

/** Calculator steps inside a reasoning answer, as anulm/inference/calc_steps.py: the model writes the working up
 *  to "=" ("<<710 - 40 - 80="), the calculator writes the result and ">>", the model gives the answer. The model
 *  picks the numbers and the operation; the sum is exact (a 400M model learns the format, not the arithmetic).
 *  A step holds a sum (+ - * x × / and brackets), clock(h) for a 12-hour clock, "<day> ± n" in English, Hindi or
 *  Hinglish, a comparison a > b / a < b (yes / no), or first(A > B > C) / last(A > B > C): an order the model
 *  put together from the facts, whose top or bottom the calculator picks. */
object CalcSteps {
    val DAYS = mapOf(
        "en" to listOf("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
        "hi" to listOf("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"),
        "hl" to listOf("Somvar", "Mangalvar", "Budhvar", "Guruvar", "Shukravar", "Shanivar", "Ravivar"),
    )
    private val CLOCK = Regex("""clock\((.+)\)""")
    private val ORDER = Regex("""(first|last)\((.+)\)""")
    private val COMPARE = Regex("""(.+?)\s*([<>])\s*(.+)""")
    private val SUM = Regex("""[\d\s.+\-*/()]+""")
    private val STEP_END = Regex("""<<(?:(?!<<|>>)[^=\n])*=""")

    private fun digits(s: String) = buildString { for (c in s) append(if (c in '०'..'९') '0' + (c - '०') else c) }

    private fun num(v: Double): String =
        if (v == Math.floor(v) && !v.isInfinite()) v.toLong().toString()
        else "%.4f".format(java.util.Locale.ROOT, v).trimEnd('0').trimEnd('.')

    private fun arith(e0: String): Double {
        val e = digits(e0).replace('×', '*').replace('x', '*').replace('X', '*').replace('÷', '/').replace(",", "")
        require(e.isNotBlank() && SUM.matches(e)) { "not a sum: $e0" }
        return Calc.Parser(e).parse()
    }

    /** The result text of one step; throws IllegalArgumentException when the calculator cannot read it. */
    fun evaluate(expr: String): String {
        val e = expr.trim()
        ORDER.matchEntire(e)?.let { m ->
            val names = m.groupValues[2].split('>').map { it.trim() }
            require(names.size >= 2 && names.all { it.isNotEmpty() } && names.toSet().size == names.size) { "not an order: $e" }
            return if (m.groupValues[1] == "first") names.first() else names.last()
        }
        CLOCK.matchEntire(e)?.let { m -> return num((((Math.round(arith(m.groupValues[1])) - 1) % 12 + 12) % 12 + 1).toDouble()) }
        for ((_, days) in DAYS) for ((i, d) in days.withIndex()) {
            val m = Regex(Regex.escape(d) + """\s*([+-])\s*([\d०-९]+)""", RegexOption.IGNORE_CASE).matchEntire(e) ?: continue
            val n = digits(m.groupValues[2]).toInt()
            return days[(((i + if (m.groupValues[1] == "+") n else -n) % 7) + 7) % 7]
        }
        COMPARE.matchEntire(e)?.let { m ->
            val a = arith(m.groupValues[1]); val b = arith(m.groupValues[3])
            return if (if (m.groupValues[2] == ">") a > b else a < b) "yes" else "no"
        }
        val v = arith(e)
        require(!v.isNaN() && !v.isInfinite()) { "no value: $e" }
        return num(v)
    }

    private val WORD = Regex("""[\p{L}\p{M}\p{N}_]+""")

    /** The people an order question compares (twin of calc_steps.order_names): each fact's first word and the
     *  word after "than" or before "से" / "se". */
    fun orderNames(question: String): List<String> {
        val names = mutableListOf<String>()
        for (sent in question.split(Regex("[.।?!]"))) {
            val words = WORD.findAll(sent).map { it.value }.toList()
            if (words.size < 3 || words.none { it.lowercase() in setOf("than", "se", "से") }) continue
            val found = mutableListOf(words[0])
            for ((i, w) in words.withIndex()) {
                if (w.lowercase() == "than" && i + 1 < words.size) found += words[i + 1]
                if ((w == "से" || w == "se") && i > 0) found += words[i - 1]
            }
            for (n in found) if (n !in names) names += n
        }
        return names
    }

    private fun dist(a: String, b: String): Int {
        val row = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            var prev = row[0]; row[0] = i
            for (j in 1..b.length) {
                val cur = row[j]
                row[j] = minOf(row[j] + 1, row[j - 1] + 1, prev + if (a[i - 1].lowercaseChar() == b[j - 1].lowercaseChar()) 0 else 1)
                prev = cur
            }
        }
        return row[b.length]
    }

    private fun stem(w0: String): String {
        val w = w0.lowercase()
        for (suf in listOf("est", "er", "ा", "ी", "े", "a", "i", "e"))
            if (w.endsWith(suf) && w.length > suf.length + 1) return w.dropLast(suf.length)
        return w
    }

    /** Which end of the chain the question asks for (twin of calc_steps.order_end): "first" when it asks for
     *  the most of the facts' one trait word ("heaviest" for "heavier"), "last" for another word ("lightest");
     *  null when the facts mix words or no asked word is found. */
    fun orderEnd(question: String): String? {
        val facts = mutableSetOf<String>(); var asked: String? = null
        for (sent in question.split(Regex("[.।?!]"))) {
            val low = WORD.findAll(sent).map { it.value.lowercase() }.toList()
            for ((i, w) in low.withIndex()) when {
                w == "than" && i > 0 -> facts += stem(low[i - 1])
                (w == "से" || w == "se") && i + 1 < low.size -> facts += stem(low[i + 1])
                (w == "सबसे" || w == "sabse") && i + 1 < low.size -> asked = stem(low[i + 1])
                w.endsWith("est") && w.length > 4 -> asked = stem(w)
            }
        }
        if (facts.size != 1 || asked == null) return null
        return if (asked in facts) "first" else "last"
    }

    private val NOT_A_FACT = setOf("who", "kaun", "कौन", "सबसे", "sabse", "inmein", "इनमें")

    /** The whole chain an order question's facts make (twin of calc_steps.order_chain): one trait word, every
     *  person linked into one line, written as the facts read ("a is lighter than b" puts a first); null when
     *  the facts branch, loop or mix words. */
    fun orderChain(question: String): List<String>? {
        val pairs = mutableListOf<Pair<String, String>>(); val traits = mutableSetOf<String>()
        for (sent in question.split(Regex("[.।?!]"))) {
            val words = WORD.findAll(sent).map { it.value }.toList()
            val low = words.map { it.lowercase() }
            if (words.size < 3 || low[0] in NOT_A_FACT) continue
            for ((i, w) in low.withIndex()) when {
                w == "than" && i > 0 && i < words.size - 1 -> { pairs += words[0] to words[i + 1]; traits += stem(low[i - 1]) }
                (w == "से" || w == "se") && i > 0 && i + 1 < low.size -> { pairs += words[0] to words[i - 1]; traits += stem(low[i + 1]) }
            }
        }
        if (pairs.isEmpty() || traits.size != 1) return null
        val next = mutableMapOf<String, String>()
        for ((a, b) in pairs) { if (a == b || a in next) return null; next[a] = b }
        val heads = next.keys - next.values.toSet()
        if (heads.size != 1) return null
        val chain = mutableListOf(heads.first())
        while (chain.last() in next && chain.size <= pairs.size) chain += next.getValue(chain.last())
        return if (chain.size == pairs.size + 1 && chain.toSet().size == chain.size) chain else null
    }

    /** An order step checked against its question (twin of calc_steps.snap_order): when the facts make one line
     *  (orderChain) the step's chain is that line; else misspelt names are put back to the nearest name in the
     *  question. The end is set by orderEnd. Other steps come back unchanged. */
    /** The order step a question's facts fix on their own, when they make one line and say which end is asked
     *  for (twin of calc_steps.order_step); else null. */
    fun orderStep(question: String): String? {
        val chain = orderChain(question) ?: return null
        val end = orderEnd(question) ?: return null
        return "$end(${chain.joinToString(" > ")})"
    }

    fun snapOrder(expr: String, question: String): String {
        // the facts make one line: the calculator's chain is that line, also when the model's own is garbled
        if (Regex("""^\s*(first|last)\s*\(""").containsMatchIn(expr)) orderStep(question)?.let { return it }
        val m = ORDER.matchEntire(expr.trim()) ?: return expr
        val names = orderNames(question)
        if (names.isEmpty()) return expr
        val fixed = m.groupValues[2].split('>').map { it.trim() }.map { n -> if (n in names) n else names.minBy { dist(n, it) } }
        return "${orderEnd(question) ?: m.groupValues[1]}(${fixed.joinToString(" > ")})"
    }

    private val ALL_DAYS = DAYS.values.flatten()

    /** The one weekday a question names (any spelling), else null. */
    private fun namedDay(question: String): String? =
        ALL_DAYS.filter { question.contains(it, ignoreCase = true) }.toSet().singleOrNull()

    /** A weekday step from a day the question never names, put back to the one day it names (twin of
     *  calc_steps.snap_day): "Wednesday + 9" for "Today is Thursday…" -> "Thursday + 9"; a misspelt day that
     *  starts like it ("Gurvar + 20", "Shan invoice + 8") too. */
    fun snapDay(expr: String, question: String): String {
        val m = Regex("""\s*([^\d+\-()<>=]+?)\s*([+-]\s*[\d०-९]+)\s*""").matchEntire(expr) ?: return expr
        val day = namedDay(question) ?: return expr
        val head = m.groupValues[1]
        val isDay = ALL_DAYS.any { it.equals(head, ignoreCase = true) }
        if (head.equals(day, ignoreCase = true) || (!isDay && !head.take(3).equals(day.take(3), ignoreCase = true))) return expr
        return "$day ${m.groupValues[2]}"
    }

    private fun nums(t: String) = Regex("""[\d०-९]+""").findAll(t).map { digits(it.value) }.toList()

    private fun minus(a: List<String>, b: List<String>): List<String> {
        val left = b.toMutableList()
        return a.filter { !left.remove(it) }
    }

    /** A clock or weekday step uses only the question's own numbers (twin of calc_steps.snap_numbers): a made-up
     *  number ("clock(7 + 2)" for "7 o'clock … 8 hours later") is put back to the one question number left
     *  unused. Sums are not touched. */
    fun snapNumbers(expr: String, question: String): String {
        val clock = CLOCK.matchEntire(expr.trim()) != null
        val day = Regex("""\s*(\S+)\s*[+-]\s*[\d०-९]+\s*""").matchEntire(expr)
        if (!clock && !(day != null && ALL_DAYS.any { it.equals(day.groupValues[1], ignoreCase = true) })) return expr
        val q = nums(question); val used = nums(expr)
        val stray = minus(used, q); val left = minus(q, used)
        if (stray.size != 1 || left.size != 1) return expr
        val hit = Regex("""[\d०-९]+""").findAll(expr).last { digits(it.value) == stray[0] }   // the later one
        return expr.substring(0, hit.range.first) + left[0] + expr.substring(hit.range.last + 1)
    }

    private val KNOWN = setOf("2", "7", "10", "12", "24", "30", "60", "100", "365", "1000")      // right without being in the question

    /** The first step of a sum uses the question's own numbers (twin of calc_steps.snap_sum): a number copied
     *  wrong ("4920 - 1123" for 1255) is put back to the unused question number of the same length that differs
     *  from it in the fewest places, if at least one digit agrees in place; a number with no such partner (60
     *  minutes in an hour) is the model's own and stays. */
    fun snapSum(expr: String, question: String): String {
        if (!Regex("""[\d०-९\s.+\-*/x×÷()<>,]+""").matches(expr) || expr.none { it.isDigit() }) return expr
        val q = nums(question); val used = nums(expr)
        val left = minus(q, used).toMutableList()
        val extra = minus(used, q).groupingBy { it }.eachCount().toMutableMap()
        if (extra.isEmpty() || left.isEmpty()) return expr
        val dup = used.size == q.size && left.size == 1                 // "6 * 6" for 6 rows of 8: a number copied twice
        var out = expr
        for (sp in Regex("""[\d०-९]+""").findAll(expr).toList().reversed()) {        // later copies first
            val n = digits(sp.value)
            if ((extra[n] ?: 0) <= 0) continue
            fun diff(c: String) = c.indices.count { c[it] != n[it] }
            val twice = dup && left.isNotEmpty() && (n in q || n !in KNOWN)  // the repeat, or a number from nowhere, takes the one left unused
            val best = (if (twice) left[0] else left.filter { it.length == n.length }
                .minWithOrNull(compareBy<String>({ diff(it) }, { Math.abs(it.toLong() - n.toLong()) }))) ?: continue
            if (!twice && diff(best) >= n.length) continue
            extra[n] = extra[n]!! - 1
            left.remove(best)
            out = out.substring(0, sp.range.first) + best + out.substring(sp.range.last + 1)
        }
        return out
    }

    /** A step checked against its question before the calculator runs it: snapOrder, snapDay, snapNumbers, and
     *  for the answer's first step (later ones may use earlier results) snapSum. */
    private val LATER = Regex("""\b(after|later|from now|baad|aage|mein|pahunch\w*)\b|बाद|आगे|में|पहुँच|पहुंच""", RegexOption.IGNORE_CASE)
    private val EARLIER = Regex("""\b(before|ago|pehle|peeche|shuru)\b|पहले|पीछे|शुरू""", RegexOption.IGNORE_CASE)
    private val HOUR = Regex("""([\d०-९]+)\s*(baje|बजे|o'?clock)""", RegexOption.IGNORE_CASE)

    /** The direction of a rebuilt step: the question's words when they say one, else the step's one operator. */
    private fun sign(expr: String, question: String): String? {
        val later = LATER.containsMatchIn(question); val earlier = EARLIER.containsMatchIn(question)
        if (later != earlier) return if (later) "+" else "-"
        val plus = '+' in expr; val minus = '-' in expr
        return if (plus && !minus) "+" else if (minus && !plus) "-" else null
    }

    /** A weekday or clock step the calculator cannot read ("Rav@gmail(20 - 2)", "clock(12 - 10:)", "clock3: 9")
     *  rebuilt from the question's one named day or clock hour and its one other number (twin of
     *  calc_steps.rebuild_broken). A readable step, or one the question cannot rebuild, comes back unchanged. */
    fun rebuildBroken(expr: String, question: String): String {
        try { evaluate(expr); return expr } catch (e: Exception) { }
        val ns = nums(question)
        val day = namedDay(question)
        val head = expr.filter { it.isLetterOrDigit() || it == '_' || it in '\u0900'..'\u097F' }.take(3).lowercase()
        if (day != null && ns.size == 1 && head.isNotEmpty() && head == day.take(3).lowercase()) {
            val s = sign(expr.replace(Regex("[\\d०-९]"), ""), question) ?: return expr
            return "$day $s ${ns[0]}"
        }
        if (expr.trim().lowercase().startsWith("clock") && ns.size == 2) {
            val h = digits(HOUR.find(question)?.groupValues?.get(1) ?: return expr)
            val rest = minus(ns, listOf(h))
            val s = sign(expr.replace(Regex("[\\d०-९:]"), ""), question) ?: return expr
            return if (rest.size == 1) "clock($h $s ${rest[0]})" else expr
        }
        return expr
    }

    private val MORE = Regex("""\b(more|greater|larger|bigger|higher|zyada|jyada|adhik|bada|badi)\b|अधिक|ज़्यादा|ज्यादा|बड़ा|बड़ी""", RegexOption.IGNORE_CASE)
    private val LESS = Regex("""\b(less|smaller|lower|fewer|kam|chhota|chhoti)\b|कम|छोटा|छोटी""", RegexOption.IGNORE_CASE)
    private val COMPARE_STEP = Regex("""\s*[\d०-९,.]+\s*[<>]\s*[\d०-९,.]+\s*""")

    /** A yes/no comparison step written as the question asks it (twin of calc_steps.snap_compare): its two
     *  numbers in its order, the sign its word gives ("zyada" ->, "kam" / "chhota" <). Unchanged otherwise. */
    fun snapCompare(expr: String, question: String): String {
        if (!COMPARE_STEP.matches(expr)) return expr
        val q = nums(question)
        val more = MORE.containsMatchIn(question); val less = LESS.containsMatchIn(question)
        if (q.size != 2 || more == less) return expr
        return "${q[0]} ${if (more) ">" else "<"} ${q[1]}"
    }

    private val LEFT = Regex("""\b(left|remain\w*|bache|bacha|bachi|baaki|baki)\b|बच|बाकी|बाक़ी""", RegexOption.IGNORE_CASE)
    private val GAIN = Regex("""\b(earn\w*|gets?|got|gives?|gave|receiv\w*|adds?|added|more|plus|mile|mila|mili|kamaye|kamaya)\b|मिल|कमा|और दिए|जोड़""", RegexOption.IGNORE_CASE)
    private val TAKE_AWAY = Regex("""\s*[\d०-९]+(\s*-\s*[\d०-९]+)+\s*""")

    /** Twin of calc_steps.fill_left: the first step of a "how much is left" question takes away every amount the
     *  question names ("450 - 120" -> "450 - 120 - 75"), only when it subtracts question numbers alone, starts
     *  from the largest, and the question has no word that adds. */
    fun fillLeft(expr: String, question: String): String {
        if (!TAKE_AWAY.matches(expr) || !LEFT.containsMatchIn(question) || GAIN.containsMatchIn(question)) return expr
        val q = nums(question); val used = nums(expr)
        val left = minus(q, used)
        if (left.isEmpty() || minus(used, q).isNotEmpty() || used[0].toLong() != q.maxOf { it.toLong() }) return expr
        return expr.trimEnd() + left.joinToString("") { " - $it" }
    }

    fun checkStep(expr: String, question: String, first: Boolean = false): String {
        val e = snapCompare(rebuildBroken(snapNumbers(snapDay(snapOrder(expr, question), question), question), question), question)
        return if (first) fillLeft(snapSum(e, question), question) else e
    }

    /** cont(text) -> the model's continuation of text. Each step's own "=..." is cut and the calculator's
     *  result put in; returns the answer after the prompt (one line). With the question, order steps are
     *  checked first (checkStep). */
    fun generate(prompt: String, maxSteps: Int = 4, question: String = "", cont: (String) -> String): String {
        var out = ""
        repeat(maxSteps + 1) {
            val piece = cont(prompt + out)
            val m = STEP_END.find(piece)
            if (m == null) {
                // A first step opened and never closed: an order question whose facts fix the step gets that
                // step, and the model goes on from its result (twin of calc_steps.generate).
                val k = piece.indexOf("<<")
                val forced = (if (question.isNotEmpty() && k >= 0 && !out.contains(">>")) orderStep(question) else null)
                    ?: return (out + piece).substringBefore('\n').trim()
                val res = try { evaluate(forced) } catch (e: Exception) { "?" }
                out += piece.substring(0, k) + "<<" + forced + "=" + res + ">>"
                return@repeat
            }
            out += piece.substring(0, m.range.last + 1)
            val i = out.lastIndexOf("<<")
            var step = out.substring(i + 2, out.length - 1)
            if (question.isNotEmpty()) {
                step = checkStep(step, question, first = !out.substring(0, i).contains(">>"))
                out = out.substring(0, i + 2) + step + "="
            }
            val res = try { evaluate(step) } catch (e: Exception) { "?" }
            out += "$res>>"
        }
        return out.substringBefore('\n').trim()
    }

    private val SPLIT_REST = Regex("""^\s+([\d०-९]+)""")
    private val NUM = Regex("""-?[\d०-९][\d०-९,]*(?:\.\d+)?""")
    private val STEP = Regex("""<<(.*?)=([^>]*)>>""")

    /** The answer after the last step states that step's result, as the calculator gave it (twin of
     *  calc_steps.copy_final). A small model writes the right step and then retypes the result wrong
     *  ("<<23 * 37=851>> 891 eggs") or wanders off ("<<Friday + 4=Tuesday>> It is p.m."). Keep the first
     *  sentence after the last step; put the result in place of its first number (number results) or its
     *  first day / order name (word results); end it at the result if a list follows; write the result
     *  alone when the sentence never states it. yes/no and "?" steps are left alone. */
    fun copyFinal(text: String): String {
        val last = STEP.findAll(text).lastOrNull() ?: return text
        val expr = last.groupValues[1]; val res = last.groupValues[2].trim()
        if (res in setOf("?", "yes", "no", "")) return text
        val head = text.substring(0, last.range.last + 1)
        var tail = firstSentence(text.substring(last.range.last + 1))
        if (Regex("""-?\d+(?:\.\d+)?""").matches(res)) {
            val n = NUM.find(tail)
            if (n != null && digits(n.value).replace(",", "") != res) {
                val rest = SPLIT_REST.find(tail.substring(n.range.last + 1))             // "1 15" for 115: both halves go
                val split = rest != null && digits(n.value + rest.groupValues[1]) == res
                tail = tail.substring(0, n.range.first) + res + tail.substring(n.range.last + 1 + if (split) rest!!.value.length else 0)
            }
        } else {
            val all = DAYS.values.flatten()
            val o = ORDER.matchEntire(expr.trim())
            val words = if (res in all) all else o?.groupValues?.get(2)?.split(">")?.map { it.trim() } ?: listOf(res)
            val pat = Regex(words.filter { it.isNotEmpty() }.sortedByDescending { it.length }
                .joinToString("|") { Regex.escape(it) }, RegexOption.IGNORE_CASE)
            val w = pat.find(tail)
            if (w != null && w.value != res) tail = tail.substring(0, w.range.first) + res + tail.substring(w.range.last + 1)
        }
        return head + state(tail, res)
    }

    private fun firstSentence(t: String): String {
        val m = Regex("""[।!?]|\.(?=\s|$)|\n""").find(t) ?: return t
        return if (m.value == "\n") t.substring(0, m.range.first) else t.substring(0, m.range.last + 1)
    }

    private fun state(t: String, res: String): String {
        val k = t.indexOf(res)
        if (k < 0) return " $res."
        val end = Regex("""[,;]""").find(t, k + res.length) ?: return t
        return t.substring(0, end.range.first) + "."
    }

    /** "<<710 - 40 - 80=590>> 590 rupees are left." -> "710 - 40 - 80 = 590. 590 rupees are left." */
    fun show(answer: String): String =
        Regex("""<<([^=]+)=([^>]*)>>\s*""").replace(answer) { m ->
            val e = m.groupValues[1].trim(); val r = m.groupValues[2].trim()
            when {
                e.startsWith("clock(") -> "${e.removePrefix("clock(").removeSuffix(")")} → $r. "
                ORDER.matches(e) -> "${ORDER.matchEntire(e)!!.groupValues[2].trim()}. "   // the chain; the answer names the end
                e.contains('>') || e.contains('<') -> ""            // the answer word says it
                else -> "$e = $r. "
            }
        }.trim()

    // A word problem: a question with two numbers, a day and a count, or people compared ("X is taller than Y").
    private val DAY_WORDS = DAYS.values.flatten().joinToString("|") { Regex.escape(it) }
    private val COMPARED = Regex("""\b(taller|shorter|older|younger|heavier|lighter|faster|slower|richer|than)\b|से\s+(लंबा|लंबी|बड़ा|बड़ी|छोटा|छोटी|भारी|हल्का|हल्की|तेज़|धीमा|धीमी|ज़्यादा|कम|अमीर|ग़रीब|ताकतवर|कमज़ोर)|\bse\s+(lamba|lambi|bada|badi|chhota|chhoti|bhaari|halka|halki|tez|dheema|dheemi|zyada|kam|ameer|gareeb|taakatwar|kamzor)\b""", RegexOption.IGNORE_CASE)
    private val ASKS = Regex("""\?|\b(how many|how much|what|which|who|when|is|kitne|kitna|kitni|kaun|kya)\b|कितने|कितना|कितनी|कौन|क्या""", RegexOption.IGNORE_CASE)

    fun isWordProblem(q: String): Boolean {
        val nums = Regex("""[\d०-९]+""").findAll(q).count()
        val day = Regex(DAY_WORDS, RegexOption.IGNORE_CASE).containsMatchIn(q) && nums >= 1
        return ASKS.containsMatchIn(q) && (nums >= 2 || day || COMPARED.containsMatchIn(q))
    }
}
