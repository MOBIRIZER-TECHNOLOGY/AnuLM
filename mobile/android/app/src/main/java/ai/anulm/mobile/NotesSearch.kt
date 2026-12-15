package ai.anulm.mobile

/**
 * Search the saved notes ("find my note about the parking", "पार्किंग वाला नोट दिखाओ", "notes mein doodh
 * dhundo"), offline and with no model. The same code as mobile/agent/notes_search.py; NotesSearchTest.kt
 * and tests/test_notes_search.py check the same cases.
 *
 * - query(q): the words of the request that are not the command; none left means "show all notes".
 * - key(w): a spelling key that ignores script and the usual spelling variation of Hindi in Latin letters
 *   ("doodh" ~ "दूध", "chaabi" ~ "चाबी", "parking" ~ "पार्किंग"): consonants without aspiration (dh -> d,
 *   ph/f -> p, w -> v, z -> j, sh -> s, ch one letter, c before e/i/y -> s, other c/q -> k), vowels to four
 *   (i/ee/ī/ai/ै -> i, u/oo/ū -> u, e, o/au -> o), "a" dropped, nasal marks as n, doubled letters once.
 * - search(notes, q): notes with at least half of the query words, each matched as itself, by key (3+
 *   letters), by its consonants (3+: "password" ~ "पासवर्ड") or by a shared beginning of 4+ letters
 *   ("medicine" ~ "medicines"); best first, newer first on a tie, at most `limit`.
 */
object NotesSearch {
    private val STOP = ("""
        find search look up for through check show read open tell me my the a an any all note notes about on regarding
        mentioning containing with that which where what did i do have saved save wrote write written please can you
        could would anulm zara in of to is was from it there something some list lists and or
        मेरे मेरा मेरी मुझे नोट नोट्स में से वाला वाली वाले ढूंढो ढूँढो ढूंढ ढूँढ खोजो खोज दिखाओ दिखा बताओ बता पढ़ो पढो के बारे
        क्या मैंने लिखा लिखी था थी थे है हैं कौन सा सी जिसमें जिसमे कृपया जरा अनुलम सर्च करो कर दो दीजिए दें कोई सब लिस्ट सूची और या
        mere mera meri mujhe mein me se wala wali wale dhundo dhoondo dhundho dhoondho dhund dhoond khojo khoj dikhao
        dikha batao bata padho ke baare bare kya maine likha likhi tha thi the hai hain kaun sa si jisme jismein search
        karo kar do dijiye koi sab aur ya
    """).trim().split(Regex("""\s+""")).toSet()

    /** A request to search the notes (matched against Agent.fold(q)); checked before every other rule. */
    val FIND = Regex(
        """\b(find|search|look\s+(up|for|through)|check)\b.*\bnotes?\b""" +
        """|\b(show|read|open|find|any|my)\s+(\w+\s+)?notes?\s+(about|on|regarding|mentioning|containing|with)\b""" +
        """|\bwhat\s+did\s+i\s+(note|write|save)\b|\bdo\s+i\s+have\s+(a|any)\s+notes?\b""" +
        """|नोट.*(ढूंढो|ढूँढो|ढूंढ दो|ढूँढ दो|खोजो|खोज दो|सर्च)|(वाला|वाले|वाली)\s+नोट(्स)?\s*(दिखाओ|बताओ|पढ़ो|पढो|ढूंढो|ढूँढो|खोजो)""" +
        """|मैंने\s.*(नोट\s+किया|लिखा)\s+था""" +
        """|\bnotes?\b.*\b(dhundo|dhoondo|dhundho|dhoondho|khojo|search\s+karo|dhund\s+do|dhoond\s+do)\b""" +
        """|\b(wala|wale|wali)\s+notes?\s+(dikhao|batao|padho|dhundo|dhoondo|khojo)\b|\bmaine\b.*\b(note\s+kiya|likha)\s+tha\b""")

    private val CONS = mapOf('क' to "k", 'ख' to "k", 'ग' to "g", 'घ' to "g", 'ङ' to "n", 'च' to "C", 'छ' to "C",
        'ज' to "j", 'झ' to "j", 'ञ' to "n", 'ट' to "t", 'ठ' to "t", 'ड' to "d", 'ढ' to "d", 'ण' to "n", 'त' to "t",
        'थ' to "t", 'द' to "d", 'ध' to "d", 'न' to "n", 'प' to "p", 'फ' to "p", 'ब' to "b", 'भ' to "b", 'म' to "m",
        'य' to "y", 'र' to "r", 'ल' to "l", 'व' to "v", 'श' to "s", 'ष' to "s", 'स' to "s", 'ह' to "h", 'ळ' to "l")
    private val VOW = mapOf('ा' to "", 'ि' to "i", 'ी' to "i", 'ु' to "u", 'ू' to "u", 'ृ' to "ri", 'े' to "e",
        'ै' to "i", 'ो' to "o", 'ौ' to "o", 'ॅ' to "e", 'ॉ' to "o", 'अ' to "", 'आ' to "", 'इ' to "i", 'ई' to "i",
        'उ' to "u", 'ऊ' to "u", 'ऋ' to "ri", 'ए' to "e", 'ऐ' to "i", 'ओ' to "o", 'औ' to "o", 'ऑ' to "o", 'ऍ' to "e",
        'ं' to "n", 'ँ' to "n")
    private val LAT = listOf("chh" to "C", "kh" to "k", "gh" to "g", "ch" to "C", "jh" to "j", "th" to "t", "dh" to "d",
        "ph" to "p", "bh" to "b", "sh" to "s", "ee" to "i", "oo" to "u", "ai" to "i", "au" to "o", "f" to "p", "w" to "v",
        "z" to "j", "q" to "k", "x" to "ks", "ce" to "se", "ci" to "si", "cy" to "sy", "c" to "k", "a" to "")
    private val WORD = Regex("""[0-9a-zऀ-ॣ०-ॿ]+""")
    private val TWICE = Regex("""(.)\1+""")

    /** The command words a search drops (Memory.chatQuery adds its own). */
    val stopWords: Set<String> get() = STOP

    fun fold(s: String): String = Agent.fold(s)

    fun words(s: String): List<String> = WORD.findAll(fold(s)).map { it.value }.toList()

    fun key(w0: String): String {
        val w = fold(w0)
        val out = if (w.any { it in 'ऀ'..'ॿ' })
            w.map { c -> CONS[c] ?: VOW[c] ?: (if (c.code < 128) c.toString() else "") }.joinToString("")
        else LAT.fold(w) { s, (a, b) -> s.replace(a, b) }      // "C" is ch: a "c" left alone is a k ("coffee")
        return TWICE.replace(out, "$1")
    }

    /** The consonants of a key: "password" and "पासवर्ड" differ only in their vowels. */
    fun skeleton(k: String): String = TWICE.replace(k.replace(Regex("[eiou]"), ""), "$1")

    fun query(q: String): List<String> = words(q).filter { it !in STOP && it.length >= 2 }.distinct()

    private fun match(qw: String, nw: String): Double {
        if (qw == nw) return 1.0
        val kq = key(qw); val kn = key(nw)
        if (kq.length >= 3 && kq == kn) return 0.9
        if (minOf(qw.length, nw.length) >= 4 &&
            (qw.startsWith(nw.take(maxOf(4, nw.length - 2))) || nw.startsWith(qw.take(maxOf(4, qw.length - 2))))) return 0.7
        val sq = skeleton(kq); val sn = skeleton(kn)
        if (sq.length >= 3 && sq == sn) return 0.8
        if (minOf(kq.length, kn.length) >= 3 && (kq.startsWith(kn) || kn.startsWith(kq))) return 0.6
        return 0.0
    }

    fun score(qws: List<String>, note: String): Double {
        if (qws.isEmpty()) return 0.0
        val nws = words(note)
        return qws.sumOf { q -> nws.maxOfOrNull { match(q, it) } ?: 0.0 } / qws.size
    }

    /** notes oldest first (as notes.json); the matching ones, best first, newer first on a tie. */
    fun search(notes: List<Notes.Note>, q: String, limit: Int = 5): List<Notes.Note> {
        val qws = query(q)
        if (qws.isEmpty()) return emptyList()
        return notes.map { score(qws, it.text) to it }.filter { it.first >= 0.5 }
            .sortedWith(compareBy({ -it.first }, { -it.second.at })).take(limit).map { it.second }
    }
}
