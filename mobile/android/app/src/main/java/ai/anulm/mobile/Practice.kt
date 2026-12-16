package ai.anulm.mobile

/**
 * Practice mode: a set of about 8-10 questions from one chapter of a pack, or from a scanned page (its OCR lines),
 * answered in the app or on paper, marked here in code (a practice estimate, never by the model):
 *  - mcq: wrong options from other key words of the same subject (or near numbers for maths);
 *  - fill in the blank: a sentence of the chapter (or page) with one key word or the result after "=" left out;
 *  - short answer: the pack's own questions (key points, or a number with worked steps) and Learn's short steps.
 * [Paper] matches the lines of a photographed answer sheet to the question numbers and checks each answer.
 */
object Practice {
    class Q(val no: Int, val kind: String, val q: String, val options: List<String>, val answer: String,
            val accept: List<List<String>>, val marks: Int, val src: String,
            /** Maths: the right number(s) and the worked lines (the copy check marks working line by line). */
            val numbers: List<Double> = emptyList(), val steps: List<String> = emptyList(),
            /** Written answers: key points, one mark each (PointCheck). */
            val points: List<List<String>> = emptyList(), val topic: String = "") {
        fun renumber(n: Int) = Q(n, kind, q, options, answer, accept, marks, src, numbers, steps, points, topic)
    }

    /** One answer marked: [score] of the question's marks, [note] what went wrong (empty when right). */
    class Marked(val q: Q, val given: String, val score: Int, val note: String, val unclear: Boolean = false) {
        val ok: Boolean get() = score == q.marks
    }

    fun total(ms: List<Marked>): Pair<Int, Int> = ms.sumOf { it.score } to ms.sumOf { it.q.marks }

    // ------------------------------------------------------------------ making a set
    fun fromStep(s: Learn.Step, no: Int = 0) = Q(no, s.type, s.q, s.options, s.answer, s.accept, 1, s.id,
        numbers = s.accept.singleOrNull()?.mapNotNull { Answers.num(it) }.orEmpty(), topic = s.chapter)

    fun fromQuestion(q: StudyPack.Question, no: Int = 0): Q =
        if (q.answers.isNotEmpty()) Q(no, "short", q.question, emptyList(), q.answerText, listOf(q.answers.map { Learn.fmt(it) }), q.marks, q.id,
            numbers = q.answers, steps = q.steps)
        else Q(no, "short", q.question, emptyList(), q.answerText, emptyList(), maxOf(1, q.points.size.takeIf { q.points.isNotEmpty() } ?: q.marks), q.id,
            points = q.points)

    /** Blanks (and every other one an mcq) from [sentences], asking about [keys] or the result after "=", skipping
     *  answers already asked ([used]). Wrong options come from [others] (same language). */
    fun blanks(sentences: List<String>, keys: List<String>, own: StudyPack.Chunk?, others: List<StudyPack.Chunk>,
               used: MutableSet<String>, extraWrong: List<String> = emptyList(), mcqFirst: Boolean = true, topic: String = "",
               lang: String): List<Q> {
        val out = ArrayList<Q>()
        for (s in sentences) {
            if (s.length !in 20..240) continue
            val (q, ans) = Learn.blank(s, keys, used.map { it.lowercase() }.toSet()) ?: continue
            if (ans.lowercase() in used) continue
            used += ans.lowercase()
            val mcq = (out.size % 2 == 0) == mcqFirst
            val wrong = if (mcq) (Learn.distractors(ans, own, others, 3, out.size + s.length) + extraWrong.filter {
                    it.lowercase() != ans.lowercase() && it.any { c -> c in 'ऀ'..'ॿ' } == ans.any { c -> c in 'ऀ'..'ॿ' } && !s.contains(it, true) })
                .distinctBy { it.lowercase() }.take(3) else emptyList()
            out += if (mcq && wrong.size >= 2) Q(0, "mcq", q, (wrong.take(3) + ans).shuffled(java.util.Random(s.hashCode().toLong())), ans,
                    listOf(listOf(ans)), 1, own?.id ?: "page", numbers = listOfNotNull(Answers.num(ans)), topic = topic)
                else Q(0, "blank", q, emptyList(), ans, listOf(listOf(ans)), 1, own?.id ?: "page", numbers = listOfNotNull(Answers.num(ans)), topic = topic)
        }
        return out
    }

    /** About 8-10 questions on chapter [chapterNo] of [p] in [lang]: Learn's steps (its mcqs, blanks and short
     *  answers), the pack's own questions (short answers, with marks), then blanks and mcqs made from the chapter's
     *  sentences; mcqs first, then blanks, then short answers. */
    fun fromChapter(p: StudyPack, chapterNo: Int, lang: String, max: Int = 10): List<Q> {
        val steps = p.learn.filter { it.chapterNo == chapterNo && it.lang == lang }.sortedBy { it.step }.map { fromStep(it) }
        val qs = p.questions.filter { it.chapter.toIntOrNull() == chapterNo && it.lang == lang }.map { fromQuestion(it) }
        val chunks = p.chunks.filter { it.chapterNo == chapterNo && it.lang == lang }
        val same = p.chunks.filter { it.lang == lang }
        val used = (steps.map { it.answer.lowercase() }).toMutableSet()
        val made = chunks.flatMap { c -> blanks(Learn.sentences(c.text), Learn.keyWords(c) + Regex("""[\p{L}\p{M}]+""").findAll(c.topic).map { it.value },
            c, same, used, topic = c.topic, lang = lang) }
        val made2 = if (steps.isEmpty()) Learn.fromChunks(chunks, same).map { fromStep(it) }.filter { s -> made.none { it.q == s.q } } else emptyList()
        // the pack's own short answers (up to 3), the rest filled with steps and made questions; mcqs first
        val shorts = qs.take(3)
        val pool = (steps + made + made2 + qs.drop(3)).distinctBy { it.q }
        val chosen = (pool.take(maxOf(0, max - shorts.size)) + shorts).distinctBy { it.q }
        val order = listOf("mcq", "blank", "short")
        return chosen.sortedBy { order.indexOf(it.kind).let { i -> if (i < 0) 3 else i } }.mapIndexed { i, q -> q.renumber(i + 1) }
    }

    /** The questions named by [ids] (the pack's question ids or learn step ids), in that order: the demo answer sheet's set. */
    fun fromIds(p: StudyPack, ids: List<String>): List<Q> = ids.mapNotNull { id ->
        p.questions.firstOrNull { it.id == id }?.let { fromQuestion(it) } ?: p.learn.firstOrNull { it.id == id }?.let { fromStep(it) }
    }.mapIndexed { i, q -> q.renumber(i + 1) }

    private val HEADING = Regex("""^\s*(chapter|lesson|unit|अध्याय|पाठ|इकाई)\b""", RegexOption.IGNORE_CASE)

    /** A scanned page's lines as sentences: a heading line is left out, a line with "=" stands alone, other lines
     *  run on until a sentence ends (। . ? !). */
    fun pageSentences(lines: List<String>): List<String> {
        val out = ArrayList<String>()
        val cur = StringBuilder()
        fun flush() { if (cur.isNotBlank()) out += cur.toString().trim(); cur.clear() }
        for ((i, raw) in lines.withIndex()) {
            val l = PageText.fixDanda(raw.trim())
            if (l.isEmpty()) continue
            if (i == 0 && HEADING.containsMatchIn(l) || (HEADING.containsMatchIn(l) && !l.contains('='))) { flush(); continue }
            if (l.contains('=')) { flush(); out += l; continue }
            if (cur.isNotEmpty()) cur.append(' ')
            cur.append(l.removeSuffix("-"))
            if (Regex("""[।.!?]$""").containsMatchIn(l)) flush()
        }
        flush()
        return out.flatMap { s -> if (s.contains('=')) listOf(s) else Learn.sentences(s) }
    }

    private val STOP_PAGE = setOf("their", "there", "these", "those", "which", "while", "where", "about", "because", "always",
        "करते", "होता", "होती", "होते", "इसलिए", "जाता", "जाती", "लिए", "सकते", "उदाहरण", "example")

    /** Questions on a scanned page: blanks and mcqs on its sentences, asking about the pack's key words that are on the
     *  page (any of [p]'s chunks in [lang]), else about the page's own longer words; maths lines with "=" ask for the
     *  result. Wrong options from the pack's key words and the page's other answers. */
    fun fromPage(lines: List<String>, lang: String, p: StudyPack?, max: Int = 10): List<Q> {
        val ss = pageSentences(lines)
        if (ss.isEmpty()) return emptyList()
        val same = p?.chunks?.filter { it.lang == lang }.orEmpty()
        val packKeys = same.flatMap { Learn.keyWords(it) }.distinct()
        val pageWords = ss.flatMap { s -> Regex("""[\p{L}\p{M}]+""").findAll(s).map { it.value } }
        val freq = pageWords.groupingBy { it.lowercase() }.eachCount()
        val own = pageWords.filter { it.length >= 5 && it.lowercase() !in STOP_PAGE && (freq[it.lowercase()] ?: 0) <= 2 }.distinct()
        val keys = packKeys.filter { k -> pageWords.any { it.equals(k, true) } }.ifEmpty { own }
        val used = HashSet<String>()
        val firstPass = blanks(ss, keys, null, same, used, extraWrong = own.shuffled(java.util.Random(7)), lang = lang)
        val more = if (firstPass.size < 8) blanks(ss, own, null, same, used, extraWrong = keys + own, mcqFirst = false, lang = lang) else emptyList()
        val order = listOf("mcq", "blank", "short")
        return (firstPass + more).distinctBy { it.q }.take(max).sortedBy { order.indexOf(it.kind) }.mapIndexed { i, q -> q.renumber(i + 1) }
    }

    // ------------------------------------------------------------------ marking
    /** Marks one answer. mcq: by the option it names (a letter, the option's words, the same number); blank and
     *  short: `accept` (numbers by value, sign kept); key points: one mark each; maths with working (lines with "="):
     *  CopyCheck, step marks included. */
    fun mark(q: Q, given0: String, lang: String): Marked {
        val given = given0.trim()
        val hi = lang == "hi"
        if (given.isEmpty()) return Marked(q, given, 0, if (hi) "उत्तर नहीं लिखा" else "Not answered")
        val wrongNote = { (if (hi) "सही उत्तर: " else "Right answer: ") + q.answer }
        when {
            q.kind == "mcq" -> {
                val p = Learn.option(q.options, given)
                return when (p) {
                    is Learn.Pick.One -> if (q.options[p.i] == q.answer) Marked(q, given, q.marks, "")
                        else Marked(q, given, 0, (if (hi) "\"${q.options[p.i]}\" नहीं। " else "Not \"${q.options[p.i]}\". ") + wrongNote())
                    Learn.Pick.Several -> Marked(q, given, 0, (if (hi) "एक से ज़्यादा विकल्प लिखे। " else "More than one option written. ") + wrongNote(), unclear = true)
                    Learn.Pick.None -> if (q.accept.isNotEmpty() && Answers.ok(q.accept, given)) Marked(q, given, q.marks, "")
                        else Marked(q, given, 0, wrongNote())
                }
            }
            q.points.isNotEmpty() -> {
                val r = PointCheck.check(listOf(given), q.points)
                val miss = r.points.filter { !it.found }.map { it.label }
                return Marked(q, given, r.score.coerceAtMost(q.marks),
                    if (miss.isEmpty()) "" else (if (hi) "छूट गया: " else "Missing: ") + miss.joinToString(", ") + ". " + wrongNote())
            }
            q.steps.isNotEmpty() && q.numbers.isNotEmpty() && given.contains('=') -> {
                val lines = given.split('\n').map { it.trim() }.filter { it.isNotEmpty() }
                val r = CopyCheck.check(lines, q.numbers, q.marks, q.q)
                val note = when {
                    r.score == q.marks -> ""
                    r.firstWrong != null -> (if (hi) "गलती यहाँ: " else "Mistake here: ") + r.lines[r.firstWrong].text + ". " + wrongNote()
                    else -> wrongNote()
                }
                return Marked(q, given, r.score, note)
            }
            else -> {
                val ok = if (q.accept.isNotEmpty()) Answers.ok(q.accept, given)
                    else q.numbers.isNotEmpty() && Answers.answerNumbers(given).any { g -> q.numbers.any { Answers.same(g, it) } }
                return if (ok) Marked(q, given, q.marks, "") else Marked(q, given, 0, wrongNote())
            }
        }
    }

    /** Stars for a practice score: 3 at 90%, 2 at 60%, 1 at 30%. */
    fun stars(score: Int, of: Int): Int = if (of <= 0) 0 else (score * 100 / of).let { when { it >= 90 -> 3; it >= 60 -> 2; it >= 30 -> 1; else -> 0 } }
}

/**
 * A photographed answer sheet: numbered answers ("1.", "1)", "(1)", "Q1", "Q.1", "प्र.1", "१.") matched to the
 * practice set's questions; a line without a number goes on the answer above it (working over several lines).
 */
object Paper {
    private val PREFIXED = Regex("""^\s*(?:q|que|ques|qn|प्र|प्रश्न)\s*\.?\s*(?:no\.?\s*)?([0-9०-९]{1,2})\s*[.):\-।]?\s*(.*)$""", RegexOption.IGNORE_CASE)
    private val PLAIN = Regex("""^\s*[(\[]?\s*([0-9०-९]{1,2}|[lI|])\s*(?:[)\]:।]|\.(?!\d))\s*(.*)$""")

    private val STUCK = Regex("""^\s*([0-9०-९]{1,2})\.([0-9०-९].*)$""")

    /** The question number a line starts with, and the rest of the line; null for a line that carries on. */
    fun label(line: String): Pair<Int, String>? {
        val m = PREFIXED.find(line) ?: PLAIN.find(line) ?: return null
        val n = when (val d = m.groupValues[1]) { "l", "I", "|" -> 1; else -> Answers.ascii(d).toIntOrNull() } ?: return null
        return n to m.groupValues[2].trim()
    }

    /** Lines by question number (1..[n]); lines before the first number are left out (a name, a heading). */
    fun split(lines: List<String>, n: Int): Map<Int, List<String>> {
        val out = LinkedHashMap<Int, MutableList<String>>()
        var cur: Int? = null
        for (raw in lines) {
            val l = raw.trim()
            if (l.isEmpty()) continue
            // "4.9 x 9 = 81": a number written close after "4." reads as 4.9; taken as question 4 only when 4 comes next
            val lab = label(l) ?: STUCK.find(l)?.let { m -> Answers.ascii(m.groupValues[1]).toIntOrNull()
                ?.takeIf { it == (cur ?: 0) + 1 }?.let { it to m.groupValues[2].trim() } }
            if (lab != null && lab.first in 1..n && lab.first !in out) {
                cur = lab.first
                out[cur] = mutableListOf<String>().also { if (lab.second.isNotEmpty()) it += lab.second }
            } else if (cur != null) out.getValue(cur) += l
        }
        return out
    }

    /** Each question of [qs] with what the sheet says for it, marked ([Practice.mark]; maths working with CopyCheck). */
    fun check(qs: List<Practice.Q>, lines: List<String>, lang: String): List<Practice.Marked> {
        val by = split(lines, qs.size)
        return qs.map { q ->
            val ls = by[q.no].orEmpty()
            Practice.mark(q, if (q.steps.isNotEmpty() && ls.any { it.contains('=') }) ls.joinToString("\n") else ls.joinToString(" "), lang)
        }
    }

    fun report(ms: List<Practice.Marked>, hi: Boolean): String = buildString {
        for (m in ms) {
            append(if (m.ok) "✓ " else "✗ ").append(m.q.no).append(". ").append(m.q.q.take(80))
            append("  [").append(m.score).append('/').append(m.q.marks).append("]\n")
            if (m.given.isNotEmpty()) append(if (hi) "   लिखा: " else "   Wrote: ").append(m.given.replace("\n", " / ")).append('\n')
            if (!m.ok && m.note.isNotEmpty()) append("   ").append(m.note).append('\n')
        }
        val (s, of) = Practice.total(ms)
        append(if (hi) "\nकुल: $s / $of" else "\nTotal: $s / $of")
    }
}
