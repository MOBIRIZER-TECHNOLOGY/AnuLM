package ai.anulm.mobile

/**
 * Hands-free voice: is what the ear heard enough to answer? On the OPPO (17 Dec) live mode heard a
 * lone "यह" from room noise and answered it confidently from a study pack, and a lone "*" got an
 * English "Please type a question" while the app was in Hindi. Too little speech now gets
 * "say it again", in the app's language, and is not sent as a question.
 */
object HeardCheck {
    private val WORD = Regex("""[\p{L}\p{M}\p{N}]+""")

    /** One-word fillers and fragments that are never a question on their own. */
    private val FILLERS = setOf(
        "यह", "ये", "वह", "वो", "हाँ", "हां", "हम्म", "हम", "हूँ", "हूं", "अच्छा", "ओके", "ठीक", "नहीं", "ना", "जी",
        "क्या", "अरे", "उम", "आ", "ए", "ओ", "और", "तो",
        "the", "a", "an", "uh", "um", "umm", "hmm", "mm", "yes", "no", "ok", "okay", "oh", "ah", "yeah", "this",
        "that", "it", "what", "and", "so", "huh",
    )

    fun words(text: String): List<String> = WORD.findAll(text.lowercase()).map { it.value }.toList()

    /** No letters or digits at all ("*", "...", ""). */
    fun junk(text: String): Boolean = words(text).isEmpty()

    /** Junk, a lone filler word, or a lone word of one or two letters. A lone real word ("magnet",
     *  "चुंबक", "photosynthesis") still goes through: the student may want it explained. */
    fun tooLittle(text: String): Boolean {
        val w = words(text)
        if (w.isEmpty()) return true
        if (w.size > 1) return false
        val only = w[0]
        return only in FILLERS || only.count { it.isLetter() } <= 2 && only.none { it.isDigit() }
    }

    fun sayAgain(hi: Boolean): String =
        if (hi) "समझ नहीं आया। फिर से बोलिए।" else "I didn't catch that. Please say it again."
}
