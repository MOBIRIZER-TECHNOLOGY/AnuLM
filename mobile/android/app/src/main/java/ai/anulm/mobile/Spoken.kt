package ai.anulm.mobile

/**
 * Number words from speech -> digits: "six thirty" -> 6:30, "nine eight seven…" -> 987…,
 * "fifteen percent of two thousand four hundred" -> 15 % of 2400, "साढ़े छह" -> 6:30.
 * A port of agent.py's spoken(); the golden plans (spoken.jsonl) check the two agree.
 * Only the argument finders use it: a message or note keeps the person's own words.
 */
object Spoken {
    private val EN_UNITS = mapOf("zero" to 0, "oh" to 0, "o" to 0, "one" to 1, "two" to 2, "three" to 3, "four" to 4,
        "five" to 5, "six" to 6, "seven" to 7, "eight" to 8, "nine" to 9, "ten" to 10, "eleven" to 11, "twelve" to 12,
        "thirteen" to 13, "fourteen" to 14, "fifteen" to 15, "sixteen" to 16, "seventeen" to 17, "eighteen" to 18,
        "nineteen" to 19)
    private val EN_TENS = mapOf("twenty" to 20, "thirty" to 30, "forty" to 40, "fourty" to 40, "fifty" to 50,
        "sixty" to 60, "seventy" to 70, "eighty" to 80, "ninety" to 90)
    private val EN_SCALE = mapOf("hundred" to 100, "thousand" to 1000, "lakh" to 100000, "lakhs" to 100000,
        "lac" to 100000, "crore" to 10000000, "crores" to 10000000)
    private val HI_NUM = linkedMapOf("शून्य" to 0, "एक" to 1, "दो" to 2, "तीन" to 3, "चार" to 4, "पांच" to 5, "पाँच" to 5,
        "छह" to 6, "छः" to 6, "छे" to 6, "सात" to 7, "आठ" to 8, "नौ" to 9, "दस" to 10, "ग्यारह" to 11, "बारह" to 12,
        "पंद्रह" to 15, "बीस" to 20, "पच्चीस" to 25, "तीस" to 30, "चालीस" to 40, "पैंतालीस" to 45, "पचास" to 50,
        "सौ" to 100, "हजार" to 1000, "हज़ार" to 1000, "लाख" to 100000)
    private val HI_SCALE = setOf("सौ", "हजार", "हज़ार", "लाख")
    private val REPEAT = mapOf("double" to 2, "triple" to 3)
    private val HI_FRAC = linkedMapOf("साढ़े" to (0 to 30), "साढे" to (0 to 30), "सवा" to (0 to 15), "पौने" to (-1 to 45))

    private fun isDigits(w: String) = w.isNotEmpty() && w.all { it in '0'..'9' }

    private fun digit(w: String): String? {
        if (w.length == 1 && w[0] in '0'..'9') return w
        val v = EN_UNITS[w] ?: HI_NUM[w]
        return if (v != null && v < 10) v.toString() else null
    }

    /** 'two thousand four hundred' -> 2400, 'forty five' -> 45; null if not one number. */
    private fun value(ws: List<String>): Int? {
        var total = 0; var cur = 0; var last: Char? = null
        for (w in ws) {
            if (w == "and") continue
            if (isDigits(w)) {
                if (last != null) return null
                cur = w.toInt(); last = 'n'
            } else if ((w in EN_UNITS && w != "o" && w != "oh") || (w in HI_NUM && HI_NUM.getValue(w) < 100)) {
                val v = EN_UNITS[w] ?: HI_NUM.getValue(w)
                if (last == 'u' || last == 'n' || (last == 't' && (v >= 10 || cur % 10 != 0))) return null
                cur += v; last = 'u'
            } else if (w in EN_TENS) {
                if (last == 'u' || last == 't' || last == 'n') return null
                cur += EN_TENS.getValue(w); last = 't'
            } else if (w in EN_SCALE || w in HI_SCALE) {
                val k = EN_SCALE[w] ?: HI_NUM.getValue(w)
                cur = (if (cur == 0) 1 else cur) * k
                if (k >= 1000) { total += cur; cur = 0 }
                last = 's'
            } else return null
        }
        return total + cur
    }

    private fun isNumWord(w: String) = (isDigits(w) && w.length <= 4) || w in EN_UNITS || w in EN_TENS ||
        w in EN_SCALE || w in HI_NUM || w in REPEAT || w == "and"

    private fun run(input: List<String>): List<String> {
        var ws = input
        while (ws.isNotEmpty() && ws.last() == "and") ws = ws.dropLast(1)
        if (ws == listOf("दो")) return ws                 // "लगा दो": the verb "give", not two
        // Read out digit by digit ("nine eight seven…", "double five"): three or more digits.
        val digits = StringBuilder(); var ok = true; var i = 0
        while (i < ws.size) {
            val w = ws[i]
            if (w in REPEAT && i + 1 < ws.size && digit(ws[i + 1]) != null) {
                repeat(REPEAT.getValue(w)) { digits.append(digit(ws[i + 1])) }
                i += 2; continue
            }
            val d = digit(w)
            if (d == null) { ok = false; break }
            digits.append(d); i++
        }
        if (ok && digits.length >= 3 && ws.size >= 3) return listOf(digits.toString())
        ws = ws.filter { it !in setOf("o", "oh", "double", "triple") }.ifEmpty { ws }
        if (ws.all { isDigits(it) }) return ws
        // A clock time: "six thirty", "seven forty five", "eleven fifteen".
        for (cut in 1 until ws.size) {
            val h = value(ws.subList(0, cut)); val m = value(ws.subList(cut, ws.size))
            if (h != null && m != null && h in 1..12 && m in 10..59 && !isDigits(ws[cut]) && ws[cut] !in EN_SCALE && cut == 1)
                return listOf("$h:${m.toString().padStart(2, '0')}")
        }
        value(ws)?.let { return listOf(it.toString()) }
        return ws.map { w -> val v = value(listOf(w)); if (v != null && w != "and") v.toString() else w }
    }

    private const val PUNCT = ".,!?"

    fun spoken(q: String): String {
        var s = Agent.normDigits(q)
        s = Regex("""\b(?:per\s*cent|percent)\b|प्रतिशत|परसेंट""", RegexOption.IGNORE_CASE).replace(s, " %")
        s = Regex("""\bo\s*'?\s*clock\b""", RegexOption.IGNORE_CASE).replace(s, "o'clock")
        s = Regex("""\bto morrow\b""", RegexOption.IGNORE_CASE).replace(s, "tomorrow")
        s = Regex("""\b([ap])\s?\.?\s?m\b\.?""", RegexOption.IGNORE_CASE).replace(s) { it.groupValues[1].lowercase() + "m" }
        s = Regex("""पी\.?\s?एम\.?""").replace(s, "pm")
        s = Regex("""ए\.?\s?एम\.?""").replace(s, "am")
        s = Regex("""(?<=\w)-(?=\w)""").replace(s, " ")
        val hiClock = HI_NUM.filter { it.value in 1..12 }.keys.joinToString("|")
        for ((w, f) in HI_FRAC) {
            s = Regex(w + """\s+(\d{1,2}|$hiClock)(?!\d)""").replace(s) { m ->
                val g = m.groupValues[1]
                "${(if (isDigits(g)) g.toInt() else HI_NUM.getValue(g)) + f.first}:${f.second.toString().padStart(2, '0')}"
            }
        }
        s = Regex("डेढ़|डेढ").replace(s, "1:30")
        s = s.replace("ढाई", "2:30")
        // "दो बजे", "दो घंटे": two, not the verb "give" ("लगा दो").
        s = Regex("""(?<!\S)दो(?=\s+(?:बजे|मिनट|घंटे|घंटा|सेकंड|दिन|सौ|हजार|हज़ार|लाख|pm|am)(?![a-z]))""").replace(s, "2")
        s = Regex("""\bnoon\b|\bmid-?day\b""", RegexOption.IGNORE_CASE).replace(s, "12 pm")
        s = Regex("""\bmidnight\b""", RegexOption.IGNORE_CASE).replace(s, "12 am")
        val clock = "(\\d{1,2}|" + EN_UNITS.filter { it.value in 1..12 }.keys.joinToString("|") + ")"
        s = Regex("""\b(quarter|half)\s+(past|to)\s+$clock\b""", RegexOption.IGNORE_CASE).replace(s) { m ->
            pastTo(m.groupValues[1].lowercase(), m.groupValues[2].lowercase(), m.groupValues[3].lowercase())
        }
        s = Regex("""\b(saa?dh?e|sawa|paune)\s+(\d{1,2})(?!\d)""", RegexOption.IGNORE_CASE).replace(s) { m ->
            val w = m.groupValues[1].lowercase(); val h = m.groupValues[2].toInt()
            when (w) { "sawa" -> "$h:15"; "paune" -> "${if (h - 1 == 0) 12 else h - 1}:45"; else -> "$h:30" }
        }
        val toks = Regex("""\S+|\s+""").findAll(s).map { it.value }.toList()
        val out = StringBuilder()
        val pending = mutableListOf<String>()

        fun flush() {
            if (pending.isEmpty()) return
            val words = pending.filter { !it.isBlank() }.map { it.lowercase().trim { c -> c in PUNCT } }
            val nonAnd = words.filter { it != "and" }
            val rep = if (nonAnd.any { !isDigits(it) } || nonAnd.size >= 3) run(words) else null
            if (rep == null) pending.forEach { out.append(it) }
            else {
                val lastTok = pending.last()
                val trail = if (lastTok.isBlank()) "" else lastTok.substring(lastTok.trimEnd { it in PUNCT }.length)
                val spaces = mutableListOf<String>()
                while (pending.isNotEmpty() && pending.last().isBlank()) spaces.add(0, pending.removeAt(pending.size - 1))
                out.append(rep.joinToString(" ")).append(trail)
                spaces.forEach { out.append(it) }
            }
            pending.clear()
        }
        for (t in toks) {
            val w = t.lowercase().trim { it in PUNCT }
            if (t.isBlank()) {
                if (pending.isNotEmpty()) pending.add(t) else out.append(t)
            } else if (w.isNotEmpty() && isNumWord(w) && !(w == "and" && pending.isEmpty()) &&
                       !((w == "o" || w == "oh") && pending.isEmpty())) {
                pending.add(t)
                if (t != t.trimEnd { it in PUNCT } && w !in REPEAT) flush()
            } else {
                flush(); out.append(t)
            }
        }
        flush()
        // A clock read as hundreds: "eight hundred am" -> 8 am, "three hundred and thirty pm" -> 3:30 pm,
        // "दो सौ बजे" -> 2 बजे.
        var r = Regex("""\b([1-9]|1[0-2])00(\s*(?:am|pm|बजे))""").replace(out.toString()) { it.groupValues[1] + it.groupValues[2] }
        r = Regex("""\b([1-9]|1[0-2])([0-5]\d)(\s*(?:am|pm|बजे))""").replace(r) { "${it.groupValues[1]}:${it.groupValues[2]}${it.groupValues[3]}" }
        return r
    }

    private fun pastTo(kind: String, rel: String, hs: String): String {
        var h = if (isDigits(hs)) hs.toInt() else EN_UNITS.getValue(hs)
        var m = if (kind == "quarter") 15 else 30
        if (rel == "to") { h = if (h - 1 == 0) 12 else h - 1; m = 60 - m }
        return "$h:${m.toString().padStart(2, '0')}"
    }
}
