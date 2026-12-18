package ai.anulm.mobile

import java.text.Normalizer

/**
 * Copy check for a written (not worked-out) answer: science, social science, English or Hindi. The pack's
 * question lists its key points, each as alternative words a child may write ("dal", "pulses", "beans");
 * a point counts when one alternative is in what the photo says. One mark a point; a practice estimate.
 * Same rule as edtech/packs/class6_check.py point_found().
 */
object PointCheck {
    class Point(val label: String, val found: Boolean)
    class Result(val lines: List<String>, val points: List<Point>, val score: Int, val marks: Int)

    private val NON_WORD = Regex("""[^\p{L}\p{N}\p{M}]+""")

    fun norm(s: String): String = NON_WORD.replace(Normalizer.normalize(s.lowercase(), Normalizer.Form.NFC), " ").trim()

    /** One alternative is in [text]: each of its words is there (a word of 5+ letters may differ by one
     *  letter, a misread by the camera; a word of 4+ letters may carry an ending: "repairs" for "repair").
     *  Never the opposite word: no loose match across a negating prefix (अनवीकरणीय / नवीकरणीय, unhappy / happy),
     *  and a word right after "non" / "un" does not count unless the alternative has that word too
     *  ("non-renewable" is not "renewable"). */
    fun found(alts: List<String>, text: String): Boolean {
        val words = norm(text).split(' ').filter { it.isNotEmpty() }
        fun close(t: String, w: String) = t == w || (!negated(t, w) && ((w.length >= 5 && kotlin.math.abs(t.length - w.length) <= 1 && edit1(t, w)) ||
            (w.length >= 4 && t.startsWith(w))))
        fun has(w: String, ws: List<String>) = words.indices.any { k -> close(words[k], w) &&
            !(k > 0 && words[k - 1] in NEG_WORDS && words[k - 1] !in ws) }
        return alts.any { a -> val ws = norm(a).split(' ').filter { it.isNotEmpty() }; ws.isNotEmpty() && ws.all { has(it, ws) } }
    }

    /** Prefixes that turn a word into its opposite, Hindi and English. */
    private val NEG_PREFIX = listOf("अन", "अ", "नि", "बे", "ना", "non", "un", "in", "im", "ir", "il", "dis")
    /** Prefixes written as a separate word ("non-renewable" is read as "non renewable"); not "not": "a stone does not grow" names growing. */
    private val NEG_WORDS = setOf("non", "un", "dis")

    /** [a] is [b] with a negating prefix, or [b] is [a] with one. */
    fun negated(a: String, b: String): Boolean = a != b && NEG_PREFIX.any { p -> a == p + b || b == p + a }

    fun edit1(a: String, b: String): Boolean {
        if (a == b) return true
        if (kotlin.math.abs(a.length - b.length) > 1) return false
        var i = 0; var j = 0; var d = 0
        while (i < a.length && j < b.length) {
            if (a[i] == b[j]) { i++; j++; continue }
            if (++d > 1) return false
            when { a.length > b.length -> i++; b.length > a.length -> j++; else -> { i++; j++ } }
        }
        return d + (a.length - i) + (b.length - j) <= 1
    }

    fun check(lines: List<String>, points: List<List<String>>): Result {
        val text = lines.joinToString(" ")
        val ps = points.map { Point(it.first(), found(it, text)) }
        return Result(lines, ps, ps.count { it.found }, ps.size)
    }

    fun report(r: Result, question: String, model: String, hi: Boolean): String = buildString {
        append(if (hi) "कॉपी जाँच — $question\n(फ़ोटो से पढ़ी पंक्तियाँ)\n\n" else "Copy check — $question\n(lines read from the photo)\n\n")
        append(when {
            r.score == r.marks -> if (hi) "शाबाश! सारी ज़रूरी बातें लिखी हैं। 🌟" else "Well done! Every key point is there. 🌟"
            r.score > 0 -> if (hi) "अच्छी कोशिश! ${r.marks} में से ${r.score} ज़रूरी बातें लिखी हैं। 👏" else "Good try! ${r.score} of ${r.marks} key points are there. 👏"
            else -> if (hi) "अच्छी कोशिश! नीचे देखो कौन-सी बातें जोड़नी हैं।" else "Good try! See below which points to add."
        }).append("\n\n")
        r.lines.forEach { append("  ").append(it).append('\n') }
        append(if (hi) "\nज़रूरी बातें:\n" else "\nKey points:\n")
        r.points.forEach { p -> append(if (p.found) "✓ " else "✗ ").append(p.label)
            append(if (p.found) "" else if (hi) "  ← छूट गया" else "  ← missing").append('\n') }
        append('\n')
        append(if (hi) "अनुमानित अंक: ${r.score}/${r.marks} (अभ्यास का अनुमान)" else "Estimated marks: ${r.score}/${r.marks} (a practice estimate)")
        if (r.score < r.marks) {
            val miss = r.points.filter { !it.found }.joinToString(", ") { it.label }
            append(if (hi) "\n✍️ \"$miss\" जोड़कर दोबारा लिखो और फिर फ़ोटो दिखाओ।" else "\n✍️ Add \"$miss\", write it again and show the photo again.")
        }
        if (model.isNotBlank()) append(if (hi) "\nआदर्श उत्तर: $model" else "\nModel answer: $model")
    }
}
