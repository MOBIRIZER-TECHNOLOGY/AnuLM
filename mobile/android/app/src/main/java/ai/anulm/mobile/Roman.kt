package ai.anulm.mobile

/**
 * Hinglish: Hindi typed in Latin letters ("kal 6 baje alarm laga do"). Such a question is answered
 * in the same script: the app keeps its Hindi text (read aloud with the Hindi voice) and shows it
 * in Roman letters, the casual way people type it ("subah", "karna", "zyada"), not a scholarly scheme.
 */
object Roman {
    // Words that mark Roman Hindi and are not ordinary English words.
    private val MARKERS = setOf(
        "hai", "hain", "kya", "kyu", "kyun", "kaise", "kaisa", "kaisi", "karo", "kardo", "kar", "karna", "karni",
        "karke", "kijiye", "mein", "mai", "main", "mujhe", "mera", "meri", "mere", "humko", "hume", "aap", "aapka",
        "ka", "ki", "ke", "ko", "se", "par", "pe", "nahi", "nahin", "mat", "kal", "aaj", "parso", "subah", "shaam",
        "sham", "raat", "dopahar", "baje", "baja", "bajne", "laga", "lagao", "lagana", "lagado", "bhejo", "bhej",
        "bhejna", "batao", "bata", "bataiye", "yaad", "dilana", "dila", "dilao", "chalu", "jalao", "bujhao", "awaaz",
        "aawaz", "awaz", "zyada", "jyada", "thoda", "wala", "wali", "abhi", "kitne", "kitna", "kitni", "kab", "kahan",
        "kaha", "aur", "bhi", "toh", "tha", "thi", "hoga", "hogi", "chahiye", "ji", "haan", "ek", "minat", "ghante",
        "ghanta", "dikhao", "likho", "likh", "lo", "liye", "liya", "wapas", "phir", "sab", "dawai", "dawa",
    )

    /** Latin script, no Devanagari, and Hindi words: two of them, or one in a line of three words or fewer. */
    fun isHinglish(q: String): Boolean {
        if (q.any { it in 'ऀ'..'ॿ' }) return false
        val words = Regex("[a-zA-Z]+").findAll(q.lowercase()).map { it.value }.toList()
        if (words.isEmpty()) return false
        val hits = words.count { it in MARKERS }
        return hits >= 2 || (hits == 1 && words.size <= 3)
    }

    // English words written in Devanagari read best in their English spelling.
    private val LOAN = mapOf(
        "अलार्म" to "alarm", "टाइमर" to "timer", "कॉल" to "call", "मैसेज" to "message", "ईमेल" to "email",
        "नोट" to "note", "नोट्स" to "notes", "टॉर्च" to "torch", "ड्राफ़्ट" to "draft", "ऐप" to "app",
        "डायलर" to "dialer", "रिमाइंडर" to "reminder", "फ़ोन" to "phone", "नंबर" to "number", "सेव" to "save",
        "ऑफ़लाइन" to "offline", "इंटरनेट" to "internet", "स्क्रीन" to "screen", "मिनट" to "minute",
        "सेकंड" to "second", "कैलेंडर" to "calendar", "लिस्ट" to "list",
    )

    private val CONS = mapOf(
        'क' to "k", 'ख' to "kh", 'ग' to "g", 'घ' to "gh", 'ङ' to "n", 'च' to "ch", 'छ' to "chh", 'ज' to "j",
        'झ' to "jh", 'ञ' to "n", 'ट' to "t", 'ठ' to "th", 'ड' to "d", 'ढ' to "dh", 'ण' to "n", 'त' to "t",
        'थ' to "th", 'द' to "d", 'ध' to "dh", 'न' to "n", 'प' to "p", 'फ' to "ph", 'ब' to "b", 'भ' to "bh",
        'म' to "m", 'य' to "y", 'र' to "r", 'ल' to "l", 'व' to "v", 'श' to "sh", 'ष' to "sh", 'स' to "s",
        'ह' to "h", 'ळ' to "l",
    )
    private val NUKTA = mapOf('क' to "k", 'ख' to "kh", 'ग' to "g", 'ज' to "z", 'ड' to "d", 'ढ' to "dh", 'फ' to "f", 'य' to "y")
    private val PRECOMPOSED = mapOf('\u0958' to "k", '\u0959' to "kh", '\u095A' to "g", '\u095B' to "z", '\u095C' to "d", '\u095D' to "rh", '\u095E' to "f", '\u095F' to "y")
    // Vowel signs and letters; A, I, U are the long vowels, spelt by the syllable they sit in.
    private val SIGN = mapOf('ा' to "A", 'ि' to "i", 'ी' to "I", 'ु' to "u", 'ू' to "U", 'ृ' to "ri", 'े' to "e",
        'ै' to "ai", 'ो' to "o", 'ौ' to "au", 'ॅ' to "e", 'ॉ' to "o")
    private val VOWEL = mapOf('अ' to "a", 'आ' to "A", 'इ' to "i", 'ई' to "I", 'उ' to "u", 'ऊ' to "U", 'ऋ' to "ri",
        'ए' to "e", 'ऐ' to "ai", 'ओ' to "o", 'औ' to "au", 'ऑ' to "o", 'ऍ' to "e")

    /** One syllable piece: a consonant (or none) and its vowel; vowel "" is a dead consonant,
     *  "a" an inherent vowel that may drop, null a lone vowel letter's slot. */
    private class Unit(val cons: String?, var vowel: String, val inherent: Boolean, var nasal: Boolean = false)

    fun roman(text: String): String {
        if (text.none { it in 'ऀ'..'ॿ' }) return text
        val out = StringBuilder()
        var i = 0
        while (i < text.length) {
            if (text[i] in 'ऀ'..'ॿ') {
                var j = i
                while (j < text.length && text[j] in 'ऀ'..'ॿ' && text[j] != '।' && text[j] != '॥' && !text[j].isDigit()) j++
                if (j == i) { out.append(punct(text[i])); i++; continue }
                out.append(word(text.substring(i, j)))
                i = j
            } else { out.append(text[i]); i++ }
        }
        return out.toString()
    }

    private fun punct(c: Char) = when (c) { '।', '॥' -> "."; in '०'..'९' -> (c - '०').toString(); else -> "" }

    private fun word(w: String): String {
        LOAN[w]?.let { return it }
        val units = ArrayList<Unit>()
        var i = 0
        while (i < w.length) {
            val c = w[i]
            when {
                c in PRECOMPOSED || c in CONS -> {
                    var cons = PRECOMPOSED[c] ?: CONS.getValue(c)
                    if (i + 1 < w.length && w[i + 1] == '़') { cons = NUKTA[c] ?: cons; i++ }
                    units += when {
                        i + 1 < w.length && w[i + 1] == '्' -> { i++; Unit(cons, "", false) }
                        i + 1 < w.length && w[i + 1] in SIGN -> { i++; Unit(cons, SIGN.getValue(w[i]), false) }
                        else -> Unit(cons, "a", true)
                    }
                }
                c in VOWEL -> units += Unit(null, VOWEL.getValue(c), false)
                c == 'ं' || c == 'ँ' -> units.lastOrNull()?.nasal = true
                c == 'ः' -> units += Unit("h", "", false)
                else -> {}
            }
            i++
        }
        // Schwa deletion: the last consonant's inherent "a" goes ("kal", "subah"); inside the word,
        // right to left, an "a" between a vowel and a consonant with a vowel goes ("karna", "samajhna").
        if (units.size > 1 && units.last().inherent && !units.last().nasal) units.last().vowel = ""
        for (k in units.size - 2 downTo 1) {
            val u = units[k]
            if (u.inherent && !u.nasal && units[k - 1].vowel.isNotEmpty() && units[k + 1].cons != null && units[k + 1].vowel.isNotEmpty())
                u.vowel = ""
        }
        val sb = StringBuilder()
        for ((k, u) in units.withIndex()) {
            u.cons?.let { sb.append(it) }
            // A long vowel in a closed syllable is doubled ("kaam", "teen"); open, it is single ("laga").
            val next = units.getOrNull(k + 1)
            val closed = next != null && next.cons != null && next.vowel.isEmpty()
            sb.append(when (u.vowel) { "A" -> if (closed || u.nasal) "aa" else "a"; "I" -> if (closed) "ee" else "i"
                "U" -> if (closed) "oo" else "u"; else -> u.vowel })
            if (u.nasal) sb.append(if (next?.cons in setOf("p", "ph", "b", "bh", "m")) "m" else "n")
        }
        return sb.toString()
    }
}
