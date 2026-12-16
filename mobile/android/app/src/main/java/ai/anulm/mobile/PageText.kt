package ai.anulm.mobile

/**
 * A photographed book page as context for questions (page scan). The words come from the phone's own text
 * recognition (Ocr); here they become readable pieces, and the pieces that best fit a question are found.
 * The page stays on the phone, only for this chat: it is never saved for training and never shown again
 * beyond what the student photographed (book text is not ours to store or show).
 */
object PageText {
    /** OCR lines -> paragraphs -> pieces of about [size] characters, cut at a sentence end (। . ? !). */
    fun pieces(lines: List<String>, size: Int = 420): List<String> {
        val text = lines.map { fixDanda(it.trim()) }.filter { it.isNotEmpty() }
            .joinToString(" ") { it.removeSuffix("-") }
            .replace(Regex("\\s+"), " ").trim()
        if (text.isEmpty()) return emptyList()
        val sentences = Regex("""(?<=[।.!?])\s+""").split(text).filter { it.isNotBlank() }
        val out = ArrayList<String>()
        val cur = StringBuilder()
        for (s in sentences) {
            if (cur.isNotEmpty() && cur.length + s.length > size) { out.add(cur.toString()); cur.clear() }
            if (cur.isNotEmpty()) cur.append(' ')
            cur.append(s)
        }
        if (cur.isNotEmpty()) out.add(cur.toString())
        return out
    }

    private val STOP = setOf("the", "a", "an", "is", "are", "of", "in", "to", "and", "what", "which", "how", "why",
        "does", "do", "on", "for", "it", "this", "that", "by", "with", "be", "was", "were",
        "का", "की", "के", "है", "हैं", "में", "से", "को", "और", "क्या", "कौन", "कैसे", "क्यों", "यह", "वह", "पर", "एक", "होता", "होती", "होते")

    /** Hindi vowel signs and the virama. OCR of a printed page often puts ि after the wrong letter
     *  ("नयिम" for नियम, "वदियुत" for विद्युत), so words are matched on their letters without these. */
    private val SIGNS = Regex("""[\u093A-\u094F\u0955-\u0957\u0900-\u0903]""")

    fun words(t: String): Set<String> = Regex("""[\p{L}\p{M}\p{N}]+""").findAll(t.lowercase())
        .map { it.value }.filter { it.length > 1 && it !in STOP }.map { it.replace(SIGNS, "") }.filter { it.isNotEmpty() }.toSet()

    /** "V =। x R": a capital I read as the danda "।" next to "=" or a times sign. */
    fun fixDanda(line: String): String = line
        .replace(Regex("""(?<==)\s*।"""), " I")
        .replace(Regex("""।(?=\s*[x×*=])"""), "I")

    /** The [k] pieces sharing most words with the question (ties: page order); empty when none shares any. */
    fun best(question: String, pieces: List<String>, k: Int = 2): List<String> {
        val q = words(question)
        return pieces.mapIndexed { i, p -> Triple(i, p, words(p).count { it in q }) }
            .filter { it.third > 0 }.sortedWith(compareByDescending<Triple<Int, String, Int>> { it.third }.thenBy { it.first })
            .take(k).sortedBy { it.first }.map { it.second }
    }
}
