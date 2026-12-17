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

    /** Lines a speech model writes for a short burst of sound or silence (it learned them from video
     *  captions). On the OPPO (17 Dec) an English "this" came back as "इस tutorial में हम सीखेंगे कि:". */
    private val PHANTOMS = listOf(
        "इस tutorial में", "इस ट्यूटोरियल में", "देखने के लिए धन्यवाद", "सब्सक्राइब", "चैनल को",
        "thanks for watching", "thank you for watching", "subscribe", "subtitles by", "amara.org",
    )

    /** A short caption-style line with no question in it: a phantom, not the student. */
    fun phantom(text: String): Boolean {
        val t = text.lowercase()
        return words(text).size <= 8 && PHANTOMS.any { it in t }
    }

    /** Junk, a phantom caption line, a lone filler word, or a lone word of one or two letters. A lone
     *  real word ("magnet", "चुंबक", "photosynthesis") still goes through: the student may want it explained. */
    fun tooLittle(text: String): Boolean {
        val w = words(text)
        if (w.isEmpty()) return true
        if (phantom(text)) return true
        if (w.size > 1) return false
        val only = w[0]
        return only in FILLERS || only.count { it.isLetter() } <= 2 && only.none { it.isDigit() }
    }

    fun sayAgain(hi: Boolean): String =
        if (hi) "समझ नहीं आया। फिर से बोलिए।" else "I didn't catch that. Please say it again."
}
