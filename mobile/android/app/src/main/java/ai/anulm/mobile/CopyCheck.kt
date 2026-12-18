package ai.anulm.mobile

/**
 * Checks a student's written working (copy / answer sheet), line by line, from the text read off a photo.
 *
 * A line with "=" is checked as maths: plain sums are worked out on both sides; a line with the unknown
 * (x, y …) is checked by putting the right answer in: every correct step of a solution stays true at the
 * right answer, so the first line that turns false is where the working went wrong. Lines that cannot be
 * read as maths are shown but never cost marks (the photo may have been misread). The final answer is the
 * last number written (or the one after "उत्तर" / "Ans"). Marks are an estimate for practice, worked out
 * here, not by the model.
 */
object CopyCheck {
    /** GIVEN: the question's own equation, copied at the top (not judged; a misread of it costs nothing).
     *  UNCLEAR: false as read, but the photo read it with low confidence and a later line is right again,
     *  so it is most likely a misread, not a slip: shown, never marked down. */
    enum class Mark { RIGHT, WRONG, UNCHECKED, GIVEN, UNCLEAR }
    class Line(val text: String, val mark: Mark, val note: String = "")
    class Result(val lines: List<Line>, val final: Double?, val finalOk: Boolean?, val score: Int, val marks: Int,
                 val firstWrong: Int?)

    private val SUPERS = mapOf('²' to "^2", '³' to "^3")

    /** OCR text -> arithmetic the parser reads: Devanagari digits, ×, ÷, −, "2x" -> "2*x", powers. */
    fun normal(s0: String): String {
        var s = buildString { for (c in s0) append(if (c in '०'..'९') ('0' + (c - '०')) else c) }
        for ((k, v) in SUPERS) s = s.replace(k.toString(), v)
        s = s.replace('×', '*').replace('÷', '/').replace('−', '-').replace('–', '-').replace(':', '/')
            .replace("\\s+".toRegex(), "")
        s = s.replace(Regex("""(?<=\d)[xX](?=\d)"""), "*")                 // 3x4 written for 3 × 4
        s = s.replace(Regex("""(?<=[\d)])(?=[a-zA-Z(])"""), "*")          // 2x, 3(x+1)
        s = s.replace(Regex("""(?<=[a-zA-Z)])(?=\()"""), "*")              // x(x+1)
        return s
    }

    private val VAR = Regex("""[a-zA-Z]""")

    /** The value of an expression with the unknown set to [x]; null when it is not maths. */
    fun value(expr: String, x: Double? = null): Double? {
        var e = normal(expr)
        if (e.isEmpty()) return null
        val vars = VAR.findAll(e).map { it.value.lowercase() }.toSet()
        if (vars.isNotEmpty()) {
            if (x == null || vars.size > 1) return null
            e = e.replace(VAR, "($x)")
        }
        if (!Regex("""[\d.+\-*/^()]+""").matches(e)) return null
        return try { Calc.Parser(e).parse().takeIf { !it.isNaN() && !it.isInfinite() } } catch (_: Exception) { null }
    }

    private fun same(a: Double, b: Double) = kotlin.math.abs(a - b) <= 1e-6 + 0.01 * maxOf(kotlin.math.abs(a), kotlin.math.abs(b)) * 0.5

    /** One written line: "2x + 3 = 11", "= 4 + 6 = 10", "x = 4". [xs]: the right answers (a quadratic has
     *  two): a line is right when it holds for one of them. */
    fun checkLine(line0: String, xs: List<Double>): Mark {
        val line = UNIT.replace(ANSWER.replace(line0, ""), "")
        // A side that is only words ("कुल = 250 + 175") is a label: left out.
        val sides = line.split('=').map { it.trim() }.filter { it.isNotEmpty() && (it.any { c -> c.isDigit() } || VAR.containsMatchIn(it)) }
        if (sides.size < 2) return Mark.UNCHECKED
        var unread = false
        for (x in xs.ifEmpty { listOf(null) }) {
            val v = sides.map { value(it, x) }
            if (v.any { it == null }) { unread = true; continue }
            if (v.zipWithNext().all { (a, b) -> same(a!!, b!!) }) return Mark.RIGHT
        }
        return if (unread && xs.size <= 1) Mark.UNCHECKED else if (unread) Mark.UNCHECKED else Mark.WRONG
    }

    /** A unit after a number ("46 m", "120 cm", "25 sq cm", "80 मी"): left out, so "m" is not read as an unknown.
     *  A one-letter unit needs a space before it ("2m" in algebra stays 2 × m). */
    private val UNIT = Regex("""(?<=\d)(?:\s*(?:sq\.?\s*)?(?:cm|mm|km|kg|ml|cm²|m²)|\s+(?:sq\.?\s*)?(?:m|g|l|kg|cm|mm|km|ml|metres?|meters?|units?|rs\.?|मी\.?|सेमी\.?|किमी\.?|मीटर|सेंटीमीटर|रुपये|रु\.?))(?:²|2(?!\d))?(?![\p{L}\d])""", RegexOption.IGNORE_CASE)

    private val ANSWER = Regex("""(?:उत्तर|उ\.|ans(?:wer)?|अतः)\s*[:.\-]?\s*""", RegexOption.IGNORE_CASE)
    private val NUM = Regex("""-?\d+(?:\.\d+)?(?:/\d+)?""")

    /** The final answer: the number after "उत्तर/Ans", else the last number of the last line with one. */
    fun finalAnswer(lines: List<String>): Double? {
        val norm = lines.map { buildString { for (c in it) append(if (c in '०'..'९') ('0' + (c - '०')) else c) }.replace('−', '-') }
        val src = norm.lastOrNull { ANSWER.containsMatchIn(it) }?.let { it.substring(ANSWER.find(it)!!.range.last + 1) }
            ?: norm.lastOrNull { NUM.containsMatchIn(it) } ?: return null
        val n = (if (src.contains('=')) src.substringAfterLast('=') else src).let { NUM.findAll(it).lastOrNull()?.value } ?: return null
        return if ('/' in n) n.split('/').let { it[0].toDouble() / it[1].toDouble() } else n.toDouble()
    }

    /**
     * [answers]: the right final answer(s) when known (from the question bank or worked out); [marks]: the
     * question's marks. Full marks for the right answer with no wrong step; one mark less for the right answer
     * after a wrong step; a wrong answer earns step marks for the correct lines before the first wrong one,
     * at most marks − 1. Unchecked lines neither add nor cost.
     */
    fun check(text: List<String>, answers: List<Double>, marks: Int, question: String? = null,
              confidence: List<Float>? = null): Result {
        val kept = text.indices.filter { text[it].isNotBlank() }
        val lines = kept.map { text[it].trim() }
        val conf = confidence?.let { c -> kept.map { c.getOrElse(it) { 1f } } }
        val given = question?.let { questionEquation(it) }
        // "= 515" under a line carries that line on: it is checked against the line's last side.
        var marked = lines.mapIndexed { i, l ->
            val full = if (l.startsWith("=") && i > 0) lines[i - 1].substringAfterLast('=') + " " + l else l
            Line(l, checkLine(full, answers))
        }
        // The question copied at the top: not judged (it was given, and a misread of it is not the student's).
        if (given != null) {
            val top = marked.indexOfFirst { it.mark != Mark.UNCHECKED }
            if (top >= 0 && top <= 1 && near(normal(marked[top].text).lowercase(), given)) marked = marked.mapIndexed { i, l -> if (i == top) Line(l.text, Mark.GIVEN) else l }
        }
        // A false line read with low confidence, with a right line after it: most likely a misread.
        // Not when the next line is "= …" carried on from it and right: the student built on that line, so it is
        // what they wrote ("= 2 × 20" then "= 40 m": the mistake is theirs, not the camera's).
        if (conf != null) marked = marked.mapIndexed { i, l ->
            val builtOn = i + 1 < lines.size && lines[i + 1].startsWith("=") && marked[i + 1].mark == Mark.RIGHT
            if (l.mark == Mark.WRONG && conf[i] < UNSURE && !builtOn && marked.drop(i + 1).any { it.mark == Mark.RIGHT }) Line(l.text, Mark.UNCLEAR) else l
        }
        val firstWrong = marked.indexOfFirst { it.mark == Mark.WRONG }.takeIf { it >= 0 }
        val fin = finalAnswer(lines)
        val finalOk = if (answers.isEmpty() || fin == null) null else answers.any { same(fin, it) }
        val checked = marked.count { it.mark == Mark.RIGHT || it.mark == Mark.WRONG }
        val rightBefore = marked.take(firstWrong ?: marked.size).count { it.mark == Mark.RIGHT }
        val score = when {
            finalOk == true && firstWrong == null -> marks
            finalOk == true -> maxOf(0, marks - 1)
            checked == 0 -> 0
            else -> minOf(marks - 1, (marks * rightBefore + checked / 2) / (checked + 1))
        }
        return Result(marked, fin, finalOk, score, marks, firstWrong)
    }

    /** OCR confidence under which a false line followed by right ones counts as a misread. */
    const val UNSURE = 0.8f

    private val EQ = Regex("""[0-9a-zA-Z²³().+\-−×÷*/^\s]+=[0-9a-zA-Z²³().+\-−×÷*/^\s]+""")

    /** The question's equation in [normal] form, lower case, or null. */
    fun questionEquation(q: String): String? = EQ.findAll(q).map { it.value.replace(Regex("""\b[a-zA-Z]{2,}\b"""), " ").trim() }
        .firstOrNull { it.contains(VAR) }?.let { normal(it).lowercase() }

    /** Same up to two characters changed, added or left out (a misread or a copied-out question). */
    private fun near(a: String, b: String): Boolean {
        if (kotlin.math.abs(a.length - b.length) > 2) return false
        var prev = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            val cur = IntArray(b.length + 1); cur[0] = i
            for (j in 1..b.length) cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
            prev = cur
        }
        return prev[b.length] <= 2
    }

    /** The answers of a question with one equation in one unknown ("हल कीजिए: 3x − 5 = 16", "x² − 9x + 20 = 0"):
     *  the roots in −1000..1000, found where the two sides cross, rounded to a simple value. Empty when the
     *  question has no such equation. */
    fun solve(question: String): List<Double> {
        val eq = Regex("""[0-9a-zA-Z²³().+\-−×÷*/^\s]+=[0-9a-zA-Z²³().+\-−×÷*/^\s]+""").findAll(question)
            .map { it.value.replace(Regex("""\b[a-zA-Z]{2,}\b"""), " ").trim() }.firstOrNull { VAR.findAll(normal(it)).map { m -> m.value.lowercase() }.toSet().size == 1 }
            ?: return emptyList()
        val (l, r) = eq.split('=').let { it[0] to it[1] }
        fun f(x: Double): Double? { val a = value(l, x); val b = value(r, x); return if (a == null || b == null) null else a - b }
        if (f(0.5) == null) return emptyList()
        val roots = ArrayList<Double>()
        var x0 = -1000.0; var f0 = f(x0)!!
        val step = 0.25
        while (x0 < 1000) {
            val x1 = x0 + step; val f1 = f(x1) ?: return emptyList()
            if (f0 == 0.0) roots.add(x0)
            else if (f0 * f1 < 0) {
                var a = x0; var b = x1; var fa = f0
                repeat(60) { val m = (a + b) / 2; val fm = f(m)!!; if (fa * fm <= 0) b = m else { a = m; fa = fm } }
                roots.add((a + b) / 2)
            }
            x0 = x1; f0 = f1
        }
        return roots.map { kotlin.math.round(it * 1e6) / 1e6 }.distinct()
    }

    /** Praise for the effort and the method first: a child who wrote steps hears what went right. */
    fun praise(r: Result, hi: Boolean): String {
        val right = r.lines.count { it.mark == Mark.RIGHT }
        return when {
            r.finalOk == true -> if (hi) "शाबाश! पूरा हल सही है। 🌟" else "Well done! The whole working is right. 🌟"
            right == 1 -> if (hi) "अच्छी कोशिश! तुम्हारा एक कदम सही है, और तरीका लिखना बहुत अच्छी आदत है। 👏" else "Good try! One of your steps is right, and writing the method is a great habit. 👏"
            right > 1 -> if (hi) "अच्छी कोशिश! तुम्हारे $right कदम सही हैं, और तरीका लिखना बहुत अच्छी आदत है। 👏" else "Good try! $right of your steps are right, and writing the method is a great habit. 👏"
            else -> if (hi) "अच्छी कोशिश! हर कदम लिखना बहुत अच्छी आदत है। 👏" else "Good try! Writing every step is a great habit. 👏"
        }
    }

    /** The value a plain sum line comes to ("= 2 × 20" -> 40); null for a line with an unknown (an equation's
     *  two sides are not one value) or with no numbers. */
    private fun lastValue(line: String): Double? {
        // "2 x (18 + 12)": an x between a number and a number or bracket is a times sign, not an unknown.
        val t = UNIT.replace(ANSWER.replace(line, ""), "").replace(Regex("""(?<=[\d)])\s*[xX]\s*(?=[\d(])"""), "*")
        if (VAR.containsMatchIn(normal(t))) return null
        return t.split('=').map { it.trim() }.lastOrNull { it.any { c -> c.isDigit() } }?.let { value(it) }
    }

    private fun show(v: Double): String = if (v == Math.rint(v) && kotlin.math.abs(v) < 1e12) v.toLong().toString() else "%.2f".format(java.util.Locale.ROOT, v).trimEnd('0').trimEnd('.')

    /** One hint for the first mistake, without the answer: what the line above comes to and what this line
     *  makes instead ("2 × (18 + 12)" is 60, "= 2 × 20" makes 40); null when there is no mistake or no numbers. */
    fun hint(r: Result, hi: Boolean): String? {
        val w = r.firstWrong ?: return null
        val cur = lastValue(r.lines[w].text)
        val prev = (w - 1 downTo 0).firstNotNullOfOrNull { i -> r.lines[i].takeIf { it.mark != Mark.WRONG && it.mark != Mark.UNCLEAR }?.let { lastValue(it.text) } }
        return if (cur != null && prev != null && !same(cur, prev))
            if (hi) "संकेत: ऊपर वाली पंक्ति ${show(prev)} के बराबर है, पर ✗ वाली पंक्ति से ${show(cur)} बनता है। वहीं का हिसाब फिर से करके देखो।"
            else "Hint: the line above comes to ${show(prev)}, but the ✗ line makes ${show(cur)}. Work that step out again."
        else if (hi) "संकेत: ✗ वाली पंक्ति तक सब ठीक है। उसी पंक्ति का हिसाब फिर से करके देखो।"
        else "Hint: everything is fine up to the ✗ line. Work that line out again."
    }

    /** A short report for the chat, in the question's language. */
    /** The result said aloud (UI point 32): how many steps were right, where the first mistake is, the marks. Short,
     *  numbers in words the voice reads well; the screen has the rest. */
    fun spoken(r: Result, hi: Boolean): String {
        val checked = r.lines.count { it.mark == Mark.RIGHT || it.mark == Mark.WRONG }
        val right = r.lines.count { it.mark == Mark.RIGHT }
        val at = r.firstWrong?.let { w -> r.lines.take(w + 1).count { it.mark != Mark.GIVEN } }
        return buildString {
            if (r.finalOk == true && r.firstWrong == null) append(if (hi) "शाबाश! पूरा हल सही है। " else "Well done! The whole working is right. ")
            else if (checked > 0) append(if (hi) "तुमने $checked में से $right कदम सही किए। " else "You got $right of $checked steps right. ")
            if (at != null) append(if (hi) "पहली गलती $at नंबर की पंक्ति में है, उसे पहले ठीक करो। " else "The first mistake is in line $at; fix that one first. ")
            append(if (hi) "अनुमानित अंक ${r.marks} में से ${r.score}।" else "Estimated marks: ${r.score} of ${r.marks}.")
        }
    }

    fun report(r: Result, hi: Boolean): String = buildString {
        append(praise(r, hi)).append("\n\n")
        for ((i, l) in r.lines.withIndex()) {
            val sign = when (l.mark) { Mark.RIGHT -> "✓"; Mark.WRONG -> "✗"; Mark.UNCHECKED, Mark.GIVEN -> "·"; Mark.UNCLEAR -> "?" }
            append("$sign ${l.text}")
            if (l.mark == Mark.GIVEN) append(if (hi) "   (प्रश्न)" else "   (the question)")
            if (l.mark == Mark.UNCLEAR) append(if (hi) "   (साफ़ नहीं पढ़ा गया: अंक नहीं कटे)" else "   (not read clearly: no marks lost)")
            if (i == r.firstWrong) append(if (hi) "   ← यहाँ गलती" else "   ← mistake here")
            append('\n')
        }
        append('\n')
        when (r.finalOk) {
            true -> append(if (hi) "अंतिम उत्तर सही है। " else "The final answer is right. ")
            false -> append(if (hi) "अंतिम उत्तर सही नहीं है। " else "The final answer is not right. ")
            null -> append(if (hi) "अंतिम उत्तर की जाँच नहीं हो सकी। " else "The final answer could not be checked. ")
        }
        append(if (hi) "अनुमानित अंक: ${r.score}/${r.marks} (अभ्यास के लिए अनुमान)" else "Estimated marks: ${r.score}/${r.marks} (a practice estimate)")
        hint(r, hi)?.let { append("\n\n").append(it) }
        if (r.finalOk != true) append(if (hi) "\n✍️ ठीक करके दोबारा लिखो, फिर \"कॉपी जाँचो\" से फ़ोटो दिखाओ: यही सवाल फिर से जाँचा जाएगा।"
            else "\n✍️ Fix it and write it again, then show the photo with \"Check my copy\": the same question is checked again.")
    }
}
