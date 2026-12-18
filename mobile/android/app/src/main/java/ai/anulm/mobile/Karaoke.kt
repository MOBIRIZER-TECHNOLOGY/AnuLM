package ai.anulm.mobile

/**
 * The word being read aloud, found in the text on screen (UI point 18: the spoken word glows, karaoke style).
 * The voice reports each word as it says it, from the text it was given (Speaker.clean: no markdown marks), so the
 * word is looked for in the shown text from just after the last one found: words that repeat light up in order,
 * and a word the screen shows differently is skipped, never jumped back to.
 */
object Karaoke {
    private const val PUNCT = ".,।?!:;\"'()[]{}“”‘’…-–—"

    /** Where [word] is in [text] at or after [from]; null when it is not there (nothing glows for it). */
    fun find(text: String, word: String, from: Int): IntRange? {
        val w = word.trim().trim { it in PUNCT }
        if (w.isEmpty()) return null
        val i = text.indexOf(w, from.coerceIn(0, text.length))
        return if (i < 0) null else i until i + w.length
    }
}
