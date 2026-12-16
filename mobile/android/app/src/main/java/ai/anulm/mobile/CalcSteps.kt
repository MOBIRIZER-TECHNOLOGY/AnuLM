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

    /** cont(text) -> the model's continuation of text. Each step's own "=..." is cut and the calculator's
     *  result put in; returns the answer after the prompt (one line). */
    fun generate(prompt: String, maxSteps: Int = 4, cont: (String) -> String): String {
        var out = ""
        repeat(maxSteps + 1) {
            val piece = cont(prompt + out)
            val m = STEP_END.find(piece) ?: return (out + piece).substringBefore('\n').trim()
            out += piece.substring(0, m.range.last + 1)
            val i = out.lastIndexOf("<<")
            val res = try { evaluate(out.substring(i + 2, out.length - 1)) } catch (e: Exception) { "?" }
            out += "$res>>"
        }
        return out.substringBefore('\n').trim()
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
