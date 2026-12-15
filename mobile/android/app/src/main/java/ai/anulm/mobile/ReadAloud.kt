package ai.anulm.mobile

/**
 * Read-aloud check: the student reads a short passage aloud; what the speech model heard is lined up with the
 * passage word by word (edit-distance alignment), so each passage word is read right, read differently, or
 * missed, plus words added, words per minute and long pauses. A word counts as right when it sounds close:
 * a small spelling difference (the speech model writes Hindi loosely) is not a mistake. The result is a
 * practice hint, not a mark: the speech model itself misses words (Hindi word error rate ~40% on the phone).
 */
object ReadAloud {
    enum class Mark { RIGHT, CHANGED, MISSED }
    class Word(val text: String, val mark: Mark, val heard: String = "")
    class Result(val words: List<Word>, val extra: List<String>, val wpm: Int, val pauses: Int) {
        val right: Int get() = words.count { it.mark == Mark.RIGHT }
        val percent: Int get() = if (words.isEmpty()) 0 else 100 * right / words.size
    }

    /** Words for matching: lower case, no punctuation, nukta and chandrabindu folded, Devanagari digits as 0-9. */
    fun words(t: String): List<String> = Regex("""[\p{L}\p{M}\p{N}']+""").findAll(t.lowercase()).map { m ->
        buildString { for (c in m.value) when (c) {
            '़' -> {}
            'ँ' -> append('ं')
            in '०'..'९' -> append('0' + (c - '०'))
            else -> append(c)
        } }
    }.toList()

    private fun dist(a: String, b: String): Int {
        val d = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            var prev = d[0]; d[0] = i
            for (j in 1..b.length) {
                val t = d[j]
                d[j] = minOf(d[j] + 1, d[j - 1] + 1, prev + if (a[i - 1] == b[j - 1]) 0 else 1)
                prev = t
            }
        }
        return d[b.length]
    }

    /** Close enough to count as read right: equal, or at most one change in 4 letters. */
    fun close(a: String, b: String) = a == b || dist(a, b) <= maxOf(1, minOf(a.length, b.length) / 4)

    /** [seconds]: reading time (speech only, from the first to the last sound); [pauses]: pauses over 1 s. */
    fun check(passage: String, heard: String, seconds: Double, pauses: Int = 0): Result {
        val p = words(passage); val h = words(heard)
        val n = p.size; val m = h.size
        // cost: match 0 (close words), change 1, miss 1, extra 1.
        val c = Array(n + 1) { IntArray(m + 1) }
        for (i in 0..n) c[i][0] = i
        for (j in 0..m) c[0][j] = j
        for (i in 1..n) for (j in 1..m)
            c[i][j] = minOf(c[i - 1][j - 1] + if (close(p[i - 1], h[j - 1])) 0 else 1, c[i - 1][j] + 1, c[i][j - 1] + 1)
        val out = ArrayList<Word>(); val extra = ArrayList<String>()
        var i = n; var j = m
        while (i > 0 || j > 0) {
            if (i > 0 && j > 0 && c[i][j] == c[i - 1][j - 1] + if (close(p[i - 1], h[j - 1])) 0 else 1) {
                out.add(Word(p[i - 1], if (close(p[i - 1], h[j - 1])) Mark.RIGHT else Mark.CHANGED, h[j - 1])); i--; j--
            } else if (i > 0 && c[i][j] == c[i - 1][j] + 1) { out.add(Word(p[i - 1], Mark.MISSED)); i-- }
            else { extra.add(h[j - 1]); j-- }
        }
        out.reverse(); extra.reverse()
        val wpm = if (seconds > 0.5) (60.0 * out.count { it.mark != Mark.MISSED } / seconds).toInt() else 0
        return Result(out, extra, wpm, pauses)
    }

    /** Pauses of a second or more inside the reading, from 20 ms loudness frames (SpeechGate.frameDb). */
    fun pauses(audio: FloatArray): Pair<Int, Double> {
        val db = SpeechGate.frameDb(audio)
        if (db.isEmpty()) return 0 to 0.0
        val sorted = db.sortedArray()
        val floor = sorted[sorted.size / 10]
        val loud = db.map { it > floor + 12 && it > -55 }
        val first = loud.indexOfFirst { it }; val last = loud.indexOfLast { it }
        if (first < 0) return 0 to 0.0
        var n = 0; var run = 0
        for (k in first..last) { if (loud[k]) { if (run >= 50) n++; run = 0 } else run++ }
        return n to (last - first + 1) * 0.02
    }

    fun report(r: Result, hi: Boolean): String = buildString {
        append(r.words.joinToString(" ") { w -> when (w.mark) { Mark.RIGHT -> w.text; Mark.CHANGED -> "[${w.text}→${w.heard}]"; Mark.MISSED -> "(${w.text})" } })
        append("\n\n")
        if (hi) {
            append("${r.words.size} में से ${r.right} शब्द ठीक सुने गए (${r.percent}%)। ")
            append("गति: ${r.wpm} शब्द प्रति मिनट। ")
            if (r.pauses > 0) append("लंबे ठहराव: ${r.pauses}। ")
            append("\n[ ] = अलग सुना गया, ( ) = छूट गया। यह अभ्यास का संकेत है, अंक नहीं: फ़ोन का speech model भी शब्द चूकता है।")
        } else {
            append("${r.right} of ${r.words.size} words heard right (${r.percent}%). ")
            append("Pace: ${r.wpm} words a minute. ")
            if (r.pauses > 0) append("Long pauses: ${r.pauses}. ")
            append("\n[ ] = heard differently, ( ) = missed. A practice hint, not a mark: the phone's speech model also misses words.")
        }
    }
}
