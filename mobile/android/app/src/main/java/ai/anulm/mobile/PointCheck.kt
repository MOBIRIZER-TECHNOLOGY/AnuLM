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
     *  letter, a misread by the camera; a word of 4+ letters may carry an ending: "repairs" for "repair"). */
    fun found(alts: List<String>, text: String): Boolean {
        val words = norm(text).split(' ').filter { it.isNotEmpty() }
        fun has(w: String) = words.any { t -> t == w || (w.length >= 5 && kotlin.math.abs(t.length - w.length) <= 1 && edit1(t, w)) ||
            (w.length >= 4 && t.startsWith(w)) }
        return alts.any { a -> val ws = norm(a).split(' ').filter { it.isNotEmpty() }; ws.isNotEmpty() && ws.all { has(it) } }
    }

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
        r.lines.forEach { append("  ").append(it).append('\n') }
        append(if (hi) "\nज़रूरी बातें:\n" else "\nKey points:\n")
        r.points.forEach { p -> append(if (p.found) "✓ " else "✗ ").append(p.label)
            append(if (p.found) "" else if (hi) "  ← छूट गया" else "  ← missing").append('\n') }
        append('\n')
        append(if (hi) "अनुमानित अंक: ${r.score}/${r.marks} (अभ्यास का अनुमान)" else "Estimated marks: ${r.score}/${r.marks} (a practice estimate)")
        if (model.isNotBlank()) append(if (hi) "\nआदर्श उत्तर: $model" else "\nModel answer: $model")
    }
}
