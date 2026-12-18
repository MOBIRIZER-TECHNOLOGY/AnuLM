package ai.anulm.mobile

import org.json.JSONObject

/**
 * "बोलकर English": spoken English practice for Hindi speakers. The app shows a Hindi sentence (and can say the
 * English aloud); the child says it in English; the English ear's transcript is lined up word by word with the
 * nearest accepted English form (ReadAloud's alignment: a word that sounds close counts), and the feedback is in
 * Hindi: which words were right, which were missed or said differently, and a short grammar tip when a small
 * word that Hindi speakers often drop (am / is / are, a / an / the, do / does) is missing.
 * Sentences: assets/speak_en_v1.json (our own, anulm_written).
 */
object SpeakEnglish {
    class Item(val id: String, val topic: String, val topicHi: String, val hi: String, val en: List<String>)

    class Result(val item: Item, val target: String, val read: ReadAloud.Result, val tips: List<String>) {
        val percent: Int get() = read.percent
        /** Stars only for a sentence mostly right: 1 at 80%, 2 at 90%, 3 when every word is right. */
        val stars: Int get() = when { percent >= 100 -> 3; percent >= 90 -> 2; percent >= 80 -> 1; else -> 0 }
    }

    fun parse(json: String): List<Item> {
        val a = JSONObject(json).getJSONArray("items")
        return (0 until a.length()).map { a.getJSONObject(it) }.map { o ->
            Item(o.getString("id"), o.getString("topic"), o.optString("topic_hi"), o.getString("hi"),
                o.getJSONArray("en").let { e -> (0 until e.length()).map { e.getString(it) } })
        }
    }

    private val BE = setOf("am", "is", "are", "was", "were")
    private val ARTICLE = setOf("a", "an", "the")
    private val DO = setOf("do", "does", "did")
    private val NOT = setOf("not", "don't", "didn't", "doesn't")

    /** The child's English checked against the accepted form it is closest to. */
    fun check(item: Item, heard: String): Result {
        val best = item.en.map { it to ReadAloud.check(it, heard, 0.0) }
            .maxWith(compareBy<Pair<String, ReadAloud.Result>> { it.second.percent }.thenBy { -it.second.extra.size })
        return Result(item, best.first, best.second, if (best.second.percent >= 40) tips(best.second) else emptyList())
    }

    /** True when what was heard is mostly Hindi script: the child (or someone near) spoke Hindi, not English. */
    fun notEnglish(heard: String): Boolean {
        val dev = heard.count { it in '\u0900'..'\u097F' }
        val lat = heard.count { it in 'a'..'z' || it in 'A'..'Z' }
        return dev > lat
    }

    /** Hindi tips for the small words a Hindi speaker tends to drop (each tip once). */
    fun tips(r: ReadAloud.Result): List<String> {
        val missed = r.words.filter { it.mark == ReadAloud.Mark.MISSED }.map { it.text }.toSet()
        return buildList {
            if (missed.any { it in BE }) add("English में 'am / is / are' ज़रूरी है: I am, he is, we are। हिंदी के 'है / हूँ' की जगह यही आता है।")
            if (missed.any { it in ARTICLE }) add("'a / an / the' छोटे शब्द हैं, पर बोलने चाहिए: a bag, the sky।")
            if (missed.any { it in DO }) add("सवाल और 'नहीं' वाले वाक्यों में 'do / does / did' लगता है: Do you have…? I did not…")
            if (missed.any { it in NOT }) add("'नहीं' के लिए 'not' बोलो: I do not know।")
        }
    }

    /** The feedback card, in Hindi (with the English sentence as it should be). */
    /** Words the text check took as right but AnuLM's ear (Pron) found weak: "say these more clearly".
     *  Only words marked RIGHT, matched by their place among the target's words. */
    fun unclear(r: Result, pron: Pron.Result?): List<String> {
        if (pron == null) return emptyList()
        val right = r.read.words.filter { it.mark == ReadAloud.Mark.RIGHT }.map { Pron.wordsOf(it.text).joinToString(" ") }.toMutableList()
        return pron.words.filter { w -> w.weak && right.remove(w.w) }.map { it.w }
    }

    fun report(r: Result, heard: String, unclear: List<String> = emptyList()): String = buildString {
        append("🗣️ तुमने कहा: ").append(heard.trim().ifEmpty { "…" }).append("\n")
        append("✅ सही वाक्य: ").append(r.target).append("\n\n")
        append(r.read.words.joinToString(" ") { w ->
            when (w.mark) { ReadAloud.Mark.RIGHT -> "✓${w.text}"; ReadAloud.Mark.CHANGED -> "✗${w.text}"; ReadAloud.Mark.MISSED -> "○${w.text}" }
        })
        append("\n\n")
        val wrong = r.read.words.filter { it.mark == ReadAloud.Mark.CHANGED }
        val missed = r.read.words.filter { it.mark == ReadAloud.Mark.MISSED }
        when {
            r.percent >= 100 -> append("शाबाश! पूरा वाक्य सही बोला। " + "⭐".repeat(r.stars))
            r.percent >= 80 -> append("बहुत अच्छे! ${r.read.words.size} में से ${r.read.right} शब्द सही। " + "⭐".repeat(r.stars))
            else -> append("अच्छी कोशिश! ${r.read.words.size} में से ${r.read.right} शब्द सही। एक बार फिर बोलकर देखो।")
        }
        if (missed.isNotEmpty()) append("\n○ छूट गया: " + missed.joinToString(", ") { it.text })
        if (wrong.isNotEmpty()) append("\n✗ अलग सुना: " + wrong.joinToString(", ") { "${it.text} (सुना: ${it.heard})" })
        if (unclear.isNotEmpty()) append("\n🔈 और साफ़ बोलो: " + unclear.joinToString(", "))
        for (t in r.tips) append("\n💡 ").append(t)
    }

    // ------------------------------------------------------------ conversation (बातचीत)
    /** One line of a role-play: what the app says, its Hindi meaning, the word groups an answer needs (one word
     *  of each; none means any answer of two words or more), an example answer and a Hindi hint. */
    class Turn(val say: String, val hi: String, val accept: List<List<String>>, val sample: String, val hint: String)
    class Scene(val id: String, val title: String, val titleHi: String, val emoji: String, val turns: List<Turn>)

    fun parseTalk(json: String): List<Scene> {
        val a = JSONObject(json).getJSONArray("scenes")
        return (0 until a.length()).map { a.getJSONObject(it) }.map { o ->
            val t = o.getJSONArray("turns")
            Scene(o.getString("id"), o.getString("title"), o.getString("title_hi"), o.optString("emoji"),
                (0 until t.length()).map { t.getJSONObject(it) }.map { x ->
                    val g = x.getJSONArray("accept")
                    Turn(x.getString("say"), x.getString("hi"),
                        (0 until g.length()).map { k -> g.getJSONArray(k).let { w -> (0 until w.length()).map { w.getString(it) } } },
                        x.getString("sample"), x.getString("hint"))
                })
        }
    }

    /** A word heard close enough to a wanted one: equal, or one letter off for words of five letters or more. */
    private fun close(a: String, b: String): Boolean {
        if (a == b) return true
        if (a.length < 5 || b.length < 5 || kotlin.math.abs(a.length - b.length) > 1) return false
        val d = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            var prev = d[0]; d[0] = i
            for (j in 1..b.length) { val t = d[j]; d[j] = minOf(d[j] + 1, d[j - 1] + 1, prev + if (a[i - 1] == b[j - 1]) 0 else 1); prev = t }
        }
        return d[b.length] <= 1
    }

    /** True when the answer has one word (or phrase) of every accept group of [turn]. */
    fun answers(turn: Turn, heard: String): Boolean {
        val h = ReadAloud.words(heard)
        if (turn.accept.isEmpty()) return h.size >= 2
        return turn.accept.all { group -> group.any { want ->
            val w = ReadAloud.words(want)
            if (w.size == 1) h.any { close(it, w[0]) }
            else h.windowed(w.size).any { win -> win.zip(w).all { (x, y) -> close(x, y) } }
        } }
    }
}
