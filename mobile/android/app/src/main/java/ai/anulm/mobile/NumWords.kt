package ai.anulm.mobile

/**
 * Number words in a sum -> digits: "बारह आम थे, पाँच खा लिए, कितने बचे?" -> "12 आम थे, 5 खा लिए, कितने बचे?".
 * The model learnt word problems with digits only, and CalcSteps.isWordProblem counts digits. Twin of anulm/inference/num_words.py
 * (the rules are explained there); tests/num_words.jsonl checks both.
 */
object NumWords {
    private val HI = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस " +
        "पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास " +
        "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर " +
        "पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे").split(' ')
    private val EN = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(' ')
    private val TENS = mapOf("twenty" to 20, "thirty" to 30, "forty" to 40, "fifty" to 50, "sixty" to 60, "seventy" to 70, "eighty" to 80, "ninety" to 90)
    private val RO = mapOf("ek" to 1, "do" to 2, "teen" to 3, "char" to 4, "chaar" to 4, "panch" to 5, "paanch" to 5, "chhe" to 6, "chhah" to 6, "saat" to 7, "aath" to 8, 
        "nau" to 9, "das" to 10, "gyarah" to 11, "barah" to 12, "baarah" to 12, "terah" to 13, "chaudah" to 14, "pandrah" to 15, "solah" to 16, "satrah" to 17, 
        "atharah" to 18, "unnis" to 19, "bees" to 20, "pachees" to 25, "pachis" to 25, "tees" to 30, "chalis" to 40, "chaalis" to 40, "pachas" to 50, 
        "pachaas" to 50, "sattar" to 70, "assi" to 80, "nabbe" to 90)
    private val SCALE = mapOf("hundred" to 100, "thousand" to 1000, "सौ" to 100, "हज़ार" to 1000, "sau" to 100, "hazar" to 1000, "hazaar" to 1000)

    /** One spelling: no nukta, chandrabindu as anusvara, छः as छह. */
    private fun soft(x: String): String {
        val w = x.lowercase().replace('\u0958', 'क').replace('\u095b', 'ज').replace('\u095c', 'ड').replace('\u095d', 'ढ').replace("\u093c", "").replace('ँ', 'ं')
        return if (w == "छः" || w == "छे") "छह" else w
    }

    private val VAL = HI.withIndex().associate { soft(it.value) to it.index } + EN.withIndex().associate { it.value to it.index }
    private val SC = SCALE.mapKeys { soft(it.key) }
    private val ASK = Regex("""कितन|\bkitn|\bhow (?:many|much)\b""", RegexOption.IGNORE_CASE)
    private val ROMAN = Regex("""\bkitn""", RegexOption.IGNORE_CASE)
    private val TOK = Regex("""[A-Za-z]+|[\u0900-\u0963\u0970-\u097f]+|[0-9०-९]+""")
    private val NUM = Regex("""[0-9०-९]+""")
    private val GAP = Regex("""\s+|-""")
    private val NEXT_WORD = Regex("""^\s+[\w\u0900-\u0963]""")
    private val ONE = setOf("one", "एक", "ek")
    private val GIVE = setOf("कर", "बता", "दे", "लिख", "लगा", "करा", "kar", "bata", "de", "likh", "laga")

    /** "दो सौ पचास" -> 250, "twenty five" -> 25; null when the words are not one number. */
    private fun value(ws: List<String>, v: Map<String, Int>): Int? {
        var total = 0; var cur = 0; var last = ' '
        for (w in ws) {
            val k = SC[w]; val t = TENS[w]
            if (w == "and") { if (last != 's') return null }
            else if (k != null) {
                if ((last == 's' && k == 100) || (cur == 0 && last != ' ')) return null
                cur = (if (cur == 0) 1 else cur) * k
                if (k == 1000) { total += cur; cur = 0 }
                last = 's'
            } else if (t != null) {
                if (last == 'u' || last == 't') return null
                cur += t; last = 't'
            } else {
                val n = v.getValue(w)
                if (last == 'u' || (last == 't' && n !in 1..9)) return null
                cur += n; last = 'u'
            }
        }
        return if (ws.last() == "and") null else total + cur
    }

    /** q with its number words as digits, if it asks for a number and then holds at least two; else q unchanged. */
    fun toDigits(q: String): String {
        if (!ASK.containsMatchIn(q) || NUM.findAll(q).count() >= 2) return q
        val v = if (ROMAN.containsMatchIn(q)) VAL + RO else VAL
        val toks = TOK.findAll(q).toList()
        val out = StringBuilder(); var at = 0; var i = 0
        while (i < toks.size) {
            var j = i
            while (j < toks.size) {
                val w = soft(toks[j].value)
                if (!(w in v || w in SC || w in TENS || (w == "and" && j > i))) break
                if (j > i && !GAP.matches(q.substring(toks[j - 1].range.last + 1, toks[j].range.first))) break
                if (w in ONE && j > i && soft(toks[j - 1].value).let { it !in TENS && it !in SC && it != "and" }) break   // "पंद्रह एक जगह"
                j++
            }
            while (j > i && toks[j - 1].value.lowercase() == "and") j--
            if (j == i) { i++; continue }
            val ws = toks.subList(i, j).map { soft(it.value) }
            val a = toks[i].range.first; val b = toks[j - 1].range.last + 1
            val n = value(ws, v)
            val verb = ws[0] in setOf("दो", "do") && (!NEXT_WORD.containsMatchIn(q.substring(b)) || (i > 0 && soft(toks[i - 1].value) in GIVE))
            val keep = n == null || ('-' in q.substring(a, b) && ws.none { it in TENS }) || (ws.size == 1 && (ws[0] in ONE || verb))
            if (!keep) { out.append(q, at, a).append(n); at = b }
            i = j
        }
        val new = out.append(q.substring(at)).toString()
        return if (NUM.findAll(new).count() >= 2) new else q
    }
}
