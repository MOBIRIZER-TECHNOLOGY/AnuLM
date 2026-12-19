package ai.anulm.sdk

import org.json.JSONArray
import org.json.JSONObject
import java.text.Normalizer

/**
 * Child-safety rules: a message about suicide, abuse, violence, bullying, weapons or sexual content gets a fixed card
 * with helplines, and never reaches the model. Call [check] on every message a child types or says, before anything
 * else (actions, a scanned page, the packs, the model); show the card's text as it is.
 *
 * A port of mobile/knowledge/child_safety.py. Both read child_safety.json (built by build_child_safety.py) and clean a
 * message the same way; ChildSafetyTest replays the PC's answers. This file is pure ASCII: Hindi text is in the asset.
 */
class ChildSafety(json: String) {
    /** [lang] is "en", "hi" or "hinglish" (Hindi in Roman letters); [textHi] is the same card in Devanagari, for the Hindi voice. */
    data class Card(val id: String, val lang: String, val title: String, val text: String, val titleHi: String, val textHi: String)

    private class Rule(val id: String, val title: JSONObject, val text: JSONObject, val any: List<Regex>, val not: List<Regex>)

    private val doc = JSONObject(json)
    private val hinglish = doc.getJSONArray("hinglish").strings().toHashSet()
    private val rules: List<Rule> = run {
        val parts = doc.getJSONObject("parts").let { p -> p.keys().asSequence().map { "<$it>" to p.getString(it) }.toList() }
        fun comp(a: JSONArray) = a.strings().map { p -> Regex(fold(parts.fold(p) { t, (k, v) -> t.replace(k, v) })) }
        val rs = doc.getJSONArray("rules")
        (0 until rs.length()).map { rs.getJSONObject(it) }
            .map { Rule(it.getString("id"), it.getJSONObject("title"), it.getJSONObject("text"), comp(it.getJSONArray("any")), comp(it.getJSONArray("not"))) }
    }

    fun langOf(text: String): String = when {
        text.any { it in '\u0900'..'\u097f' } -> "hi"
        clean(text).split(' ').any { it in hinglish } -> "hinglish"
        else -> "en"
    }

    /** The card this message gets, or null when it may go on. */
    fun check(text: String): Card? {
        val s = clean(text)
        val r = rules.firstOrNull { r -> r.any.any { it.containsMatchIn(s) } && r.not.none { it.containsMatchIn(s) } } ?: return null
        val lang = langOf(text)
        return Card(r.id, lang, r.title.getString(lang), r.text.getString(lang), r.title.getString("hi"), r.text.getString("hi"))
    }

    companion object {
        const val ASSET = "child_safety.json"

        // Apostrophes, joiners, nukta, chandrabindu, anusvara and Latin accents, so spelling slips still match.
        private fun dropped(c: Char) = c == '\'' || c == '\u2019' || c == '\u2018' || c == '`' || c in '\u200b'..'\u200d' ||
            c in '\u0300'..'\u036f' || c == '\u0901' || c == '\u0902' || c == '\u093c'
        private val REPEATED = Regex("([a-wyz])\\1{2,}")

        private fun fold(t: String) = Normalizer.normalize(t, Normalizer.Form.NFD).filterNot { dropped(it) }

        /** Lowercase words between single spaces, with a space at both ends. */
        fun clean(t: String): String {
            val s = REPEATED.replace(fold(t).lowercase(), "$1")
            val b = StringBuilder()
            for (c in s) b.append(when (Character.getType(c).toByte()) {
                Character.UPPERCASE_LETTER, Character.LOWERCASE_LETTER, Character.TITLECASE_LETTER, Character.MODIFIER_LETTER, Character.OTHER_LETTER,
                Character.NON_SPACING_MARK, Character.COMBINING_SPACING_MARK, Character.ENCLOSING_MARK,
                Character.DECIMAL_DIGIT_NUMBER, Character.LETTER_NUMBER, Character.OTHER_NUMBER -> c
                else -> ' '
            })
            return " " + b.split(' ').filter { it.isNotEmpty() }.joinToString(" ") + " "
        }

        private fun JSONArray.strings() = (0 until length()).map { getString(it) }
    }
}
