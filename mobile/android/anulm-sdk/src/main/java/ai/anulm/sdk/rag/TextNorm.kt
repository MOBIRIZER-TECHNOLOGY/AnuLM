package ai.anulm.sdk.rag

/**
 * Search words, the same on the PC builder (edtech/packs/sqlite/pack_store.py) and on the phone, and the same
 * rule as the app's PageText.words / StudyPack.query: lower case; runs of letters, marks and digits; words of
 * two or more characters that are not stop words; Hindi vowel signs and the virama removed, so "नयिम" (OCR, a
 * typo) still finds नियम. The FTS5 table holds these words (tokenizer keeps marks inside a word), so FTS5 and
 * the app's keyword search agree on what a word is. Version: [VERSION] (kept in the store's meta table).
 *
 * pagetext-v2 (store schema 2) adds one step before the rule, at indexing and at query time alike ([clean]):
 * the zero-width joiner and non-joiner (U+200D, U+200C; keyboards put them after a virama to force a half
 * form, "क्‍ष") are removed, so they no longer cut a word in two; then the text is put in Unicode NFC, so a
 * nukta letter typed as one code point (ज़ U+095B) and as two (ज + ़) give the same word.
 */
object TextNorm {
    const val VERSION = "pagetext-v2"

    private val ZW = Regex("[\\u200C\\u200D]")

    /** ZWJ / ZWNJ removed, then Unicode NFC: the first step of [words] (index and query alike). */
    fun clean(t: String): String = java.text.Normalizer.normalize(t.replace(ZW, ""), java.text.Normalizer.Form.NFC)

    private val STOP = setOf("the", "a", "an", "is", "are", "of", "in", "to", "and", "what", "which", "how", "why",
        "does", "do", "on", "for", "it", "this", "that", "by", "with", "be", "was", "were",
        "का", "की", "के", "है", "हैं", "में", "से", "को", "और", "क्या", "कौन", "कैसे", "क्यों", "यह", "वह", "पर", "एक", "होता", "होती", "होते")

    private val SIGNS = Regex("""[ऺ-ॏॕ-ॗऀ-ः]""")
    private val WORD = Regex("""[\p{L}\p{M}\p{N}]+""")

    /** Distinct search words of [t], in order of first appearance. [clean] false is pagetext-v1 (benchmarks only). */
    fun words(t: String, clean: Boolean = true): List<String> {
        val out = LinkedHashSet<String>()
        for (m in WORD.findAll((if (clean) TextNorm.clean(t) else t).lowercase())) {
            val w = m.value
            if (w.length > 1 && w !in STOP) {
                val s = w.replace(SIGNS, "")
                if (s.isNotEmpty()) out += s
            }
        }
        return out.toList()
    }

    /** Words that ask rather than say what is asked about ("समझाइए", "explain"): left out of a query. */
    private val ASK: Set<String> = listOf("समझाइए", "समझाइये", "समझाओ", "समझा", "बताइए", "बताइये", "बताओ", "आसान", "भाषा", "सरल", "कैसे",
        "निकालें", "निकालते", "निकाले", "निकालो", "करें", "करते", "कीजिए", "ज्ञात", "मतलब", "explain", "simple", "simply",
        "tell", "please", "about", "find", "kya", "hai", "kaise", "batao", "samjhao").flatMap { words(it) }.toSet()

    /** A question's search words (the [words] that are not asking words). */
    fun queryWords(q: String, clean: Boolean = true): List<String> = words(q, clean).filter { it !in ASK }

    /** An FTS5 MATCH expression: any of the words, each quoted; null when there are none. */
    fun ftsQuery(words: List<String>): String? =
        words.takeIf { it.isNotEmpty() }?.joinToString(" OR ") { "\"" + it.replace("\"", "\"\"") + "\"" }
}
