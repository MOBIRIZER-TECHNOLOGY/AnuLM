package ai.anulm.mobile

/**
 * The model's own tool calls, kept honest by a grammar. A port of anulm/inference/toolcall_decode.py
 * (the grammar) and anulm/inference/tool_calls.py `from_spans` (spans -> typed arguments).
 *
 * A model trained on mobile/agent/toolcall/ writes `tool {"slot": "span"}`, `answer` or `unsupported`.
 * Decoding keeps it to: a known tool name, only that tool's slots, and values that are whole words
 * copied from the person's message. It can choose the wrong span; it cannot invent one.
 *
 * The rules still run first (Agent.planOne); this replaces the intent label only where no rule fires,
 * and the safety screen runs before either. Tools.kt still hands every action to Android's own screen.
 *
 * Multi-step traces (mobile/AGENT_DISTILL_PLAN.md, Phase 3b): after a tool has run, the prompt holds
 * its result ("नतीजा 1: calculator = 27000") and the next call may copy from it ("send the answer to
 * my wife" -> send_sms {"text": "27000"}). So [state] takes the result values too: a value is whole
 * words from the message or from a result, which the phone's own tools produced, never the model.
 * With results, `done` ends the task; without them it is refused. Tested in ToolCallTest, with the
 * same cases as tests/test_toolcall_decode.py.
 *
 * Complete by construction (logs/toolcall_format, 2026-12-17): [decode] returns only a call the grammar
 * accepts whole, else [FALLBACK] ("answer": not a call), never a cut-off one; [call] reads a model's text as
 * a call only when [complete] holds, whoever decoded it. A value holds no control character and no backslash
 * (JSON would read either differently). As toolcall_decode.py.
 */
object ToolCall {
    const val PROMPT_EN = "Question: फ़ोन टूल कॉल: {m}\nAnswer:"
    const val PROMPT_HI = "प्रश्न: फ़ोन टूल कॉल: {m}\nउत्तर:"

    val KEYS: Map<String, List<String>> = linkedMapOf(
        "set_alarm" to listOf("time", "date"), "set_reminder" to listOf("text", "time", "date"),
        "set_timer" to listOf("duration"), "call" to listOf("number", "contact"),
        "send_sms" to listOf("contact", "number", "text"), "send_email" to listOf("contact", "address", "subject", "text"),
        "add_note" to listOf("text", "list"), "show_notes" to listOf("list"), "flashlight" to listOf("state"),
        "volume" to listOf("direction"), "datetime" to emptyList(), "calculator" to emptyList(),
        "answer" to emptyList(), "unsupported" to emptyList())
    private val BARE_OK = setOf("add_note", "set_reminder", "show_notes")
    private val FREE = setOf("flashlight/state", "volume/direction")
    const val DONE = "done"                       // ends a multi-step trace; only once there are results
    const val FALLBACK = "answer"                 // what [decode] gives when no complete call came out
    private const val RESULT_SLOT = "text"        // the only slot a tool result may be copied into
    // A result line as compose_traces.py writes it (RESULT), at a line start only.
    private val RESULT_LINE = Regex("""^नतीजा \d+: \S+ = (.*)$""", RegexOption.MULTILINE)

    /** The tool results in a multi-step prompt, in order ("नतीजा 1: calculator = 27000" -> "27000"). */
    fun resultValues(prompt: String): List<String> = RESULT_LINE.findAll(prompt).map { it.groupValues[1].trim() }.toList()
    private val HINGLISH = Regex("""\b(kal|baje|karo|kar do|lagao|bhejo|mujhe|ka|ki|ke)\b""")

    fun prompt(q: String): String {
        val hi = Regex("[ऀ-ॿ]").containsMatchIn(q) || HINGLISH.containsMatchIn(q.lowercase())
        return (if (hi) PROMPT_HI else PROMPT_EN).replace("{m}", q.trim())
    }

    private class Partial : Exception()

    private fun ByteArray.startsWithAt(i: Int, t: ByteArray): Boolean {
        if (i + t.size > size) return false
        for (k in t.indices) if (this[i + k] != t[k]) return false
        return true
    }

    private fun indexOf(h: ByteArray, n: ByteArray, from: Int = 0): Int {
        // Past the end there is nothing, also for an empty needle (as Python's bytes.find): returning h.size
        // there kept copied() looping forever on an empty value ("subject": "") when no gap in the message
        // bounds it: the phone's agent suite hung on "How do I write a formal email?" (2026-12-15).
        if (n.isEmpty()) return if (from <= h.size) from else -1
        outer@ for (i in from..h.size - n.size) { for (k in n.indices) if (h[i + k] != n[k]) continue@outer; return i }
        return -1
    }

    private fun lit(g: ByteArray, i: Int, t: ByteArray): Int {
        val n = minOf(t.size, g.size - i)
        for (k in 0 until n) if (g[i + k] != t[k]) return -1
        if (n < t.size) throw Partial()
        return i + t.size
    }

    // What may bound a copied value. ":" ("text 7043201718: I am late"), the danda and quotes were
    // added with the multi-step data check, which found values the old set refused.
    private val QUOTES = listOf("'", "\"", "‘", "’", "“", "”").map { it.toByteArray() }
    private val ENDS = listOf(" ", ",", ".", "?", "!", ":", ";", "।").map { it.toByteArray() } + QUOTES
    private val STARTS = listOf(" ".toByteArray()) + QUOTES

    private fun copied(msg: ByteArray, v: ByteArray, closed: Boolean): Boolean {
        var i = indexOf(msg, v)
        while (i >= 0) {
            if (i == 0 || STARTS.any { t -> i >= t.size && msg.startsWithAt(i - t.size, t) }) {
                val e = i + v.size
                if (!closed || e == msg.size || ENDS.any { t -> msg.startsWithAt(e, t) }) return true
            }
            i = indexOf(msg, v, i + 1)
        }
        return false
    }

    /** "bad", "open" (valid so far) or "done" (a complete call: end of text allowed).
     *  [results]: the tool results so far in a multi-step trace; values may also be copied from them. */
    fun state(g: ByteArray, msg: ByteArray, results: List<ByteArray> = emptyList()): String =
        try { stateOf(g, msg, results) } catch (e: Partial) { "open" }

    private fun stateOf(g: ByteArray, msg: ByteArray, results: List<ByteArray>): String {
        if (g.isEmpty()) return "open"
        if (g[0] != ' '.code.toByte()) return "bad"
        var name: String? = null
        var i = 0
        val names = if (results.isEmpty()) KEYS.keys.toList() else KEYS.keys.toList() + DONE
        for (n in names) {
            val nb = n.toByteArray()
            val rest = g.size - 1
            if (rest == nb.size && g.startsWithAt(1, nb)) return if (KEYS[n].isNullOrEmpty() || n in BARE_OK) "done" else "open"
            if (rest < nb.size && nb.copyOfRange(0, rest).contentEquals(g.copyOfRange(1, g.size))) return "open"
            if (rest > nb.size && g.startsWithAt(1, nb) && g[1 + nb.size] == ' '.code.toByte()) { name = n; i = 1 + nb.size; break }
        }
        if (name == null || KEYS[name].isNullOrEmpty()) return "bad"
        val keys = KEYS.getValue(name)
        i = lit(g, i, " {".toByteArray()); if (i < 0) return "bad"
        val used = HashSet<String>()
        val quote = '"'.code.toByte()
        while (true) {
            i = lit(g, i, byteArrayOf(quote)); if (i < 0) return "bad"
            var j = indexOf(g, byteArrayOf(quote), i)
            if (j < 0) {
                val part = g.copyOfRange(i, g.size)
                return if (keys.any { it !in used && it.toByteArray().let { k -> k.size >= part.size && k.copyOfRange(0, part.size).contentEquals(part) } }) "open" else "bad"
            }
            val key = String(g.copyOfRange(i, j), Charsets.UTF_8)
            if (key !in keys || key in used) return "bad"
            used.add(key)
            i = lit(g, j + 1, ": \"".toByteArray()); if (i < 0) return "bad"
            j = indexOf(g, byteArrayOf(quote), i)
            val v = if (j < 0) g.copyOfRange(i, g.size) else g.copyOfRange(i, j)
            val closed = j >= 0
            if (!plain(v)) return "bad"
            // A tool result may be copied into a text slot only (a sum's answer sent or noted);
            // "alarm" copied from "alarm 20:00" as a contact was a probe-2 failure.
            val fromResult = key == RESULT_SLOT && results.any { copied(it, v, closed) }
            if ("$name/$key" !in FREE && !copied(msg, v, closed) && !fromResult) return "bad"
            if (j < 0) return "open"
            if (String(v, Charsets.UTF_8).isBlank()) return "bad"
            i = j + 1
            if (i >= g.size) return "open"
            if (g[i] == '}'.code.toByte()) return if (i + 1 == g.size) "done" else "bad"
            i = lit(g, i, ", ".toByteArray()); if (i < 0) return "bad"
        }
    }

    /** A value JSON reads as written: no control character, no backslash (toolcall_decode._plain). */
    private fun plain(v: ByteArray): Boolean = v.none { (it.toInt() and 0xFF) < 0x20 || it == '\\'.code.toByte() }

    /** [text] (a model's call, with or without its leading space) is a whole call the grammar accepts. */
    fun complete(text: String, msg: String, results: List<String> = emptyList()): Boolean =
        state((" " + text.trim()).toByteArray(), msg.trim().toByteArray(), results.map { it.toByteArray() }) == "done"

    /** [parse], for a text the grammar accepts whole ([complete]); null otherwise. */
    fun call(text: String, msg: String, results: List<String> = emptyList()): Pair<String, Map<String, String>>? =
        if (complete(text, msg, results)) parse(text) else null

    // ---------------------------------------------------------------- token-level grammar (SDK)

    /** Decode with the SDK's token grammar ([decode]); false: the byte check over the top 256 tokens only. */
    @Volatile var tokenGrammar = true

    /**
     * The model's tools as an SDK [ai.anulm.sdk.ToolRegistry], for [ai.anulm.sdk.decode.ToolCallGrammar]: the same
     * names and keys as [KEYS], values copied from the message (a "text" value also from a result), the
     * flashlight / volume slots free. [off]: tools the person turned off (AgentPrefs OFF) are NEVER, so the model
     * cannot name them. The handlers are never called (Tools.kt runs the steps).
     */
    fun registry(off: Set<String> = emptySet()): ai.anulm.sdk.ToolRegistry {
        val r = ai.anulm.sdk.ToolRegistry()
        for ((name, keys) in KEYS) {
            if (name == "answer" || name == "unsupported") continue
            val params = keys.map { k ->
                ai.anulm.sdk.Param(k, type = if ("$name/$k" in FREE) ai.anulm.sdk.ArgType.Text
                                             else ai.anulm.sdk.ArgType.Copied(fromResults = k == RESULT_SLOT)) }
            r.register(ai.anulm.sdk.Tool(name, name, params, ai.anulm.sdk.Policy.ALLOW)) { ai.anulm.sdk.ToolResult.error("decode only") }
            if (name in off) r.setPolicy(name, ai.anulm.sdk.Policy.NEVER)
        }
        return r
    }

    /** The grammar [state] describes, at token level; [multiStep]: `done` may end a trace (there are results). */
    fun grammar(multiStep: Boolean = false, off: Set<String> = emptySet()): ai.anulm.sdk.decode.ToolCallGrammar =
        ai.anulm.sdk.decode.ToolCallGrammar.from(registry(off),
            bare = listOf("answer", "unsupported") + (if (multiStep) listOf(DONE) else emptyList()),
            argsNeeded = KEYS.filter { (n, k) -> k.isNotEmpty() && n !in BARE_OK }.keys)

    /** How a call was decoded: [via] "token_grammar" or "byte_grammar" (the fallback, or [tokenGrammar] off). */
    data class Decoded(val text: String, val via: String, val ms: Double, val token: ai.anulm.sdk.decode.ConstrainedDecoding.Result? = null)

    /**
     * One tool call (or one multi-step answer) for [prompt] (already wrapped: [prompt] or the multi-step trace),
     * values copied from [msg] / [results]. With [tokenGrammar] the SDK's token grammar masks the whole
     * vocabulary; when that does not give a complete call (max tokens reached) the byte grammar over the top 256
     * tokens runs, as before. When that is not complete either, the text is [FALLBACK]: never a cut-off call.
     * Run it with the adapter on (engine.withAdapter(true) { ... }), as Assistant does.
     */
    fun decode(engine: ai.anulm.sdk.AnuLMEngine, prompt: String, msg: String, results: List<String> = emptyList(),
               off: Set<String> = emptySet(), maxNew: Int = 48): Decoded {
        val t0 = System.nanoTime()
        val ids = engine.tok.encode(prompt)
        if (tokenGrammar) {
            val ctx = ai.anulm.sdk.decode.ToolCallGrammar.Context(msg.trim(), results)
            val r = engine.generateConstrained(ids, maxNew, grammar(results.isNotEmpty(), off).constraint(engine.vocab, ctx))
            if (r.complete) return Decoded(r.text.trim(), "token_grammar", (System.nanoTime() - t0) / 1e6, r)
        }
        val m = msg.trim().toByteArray()
        val rs = results.map { it.toByteArray() }
        val text = engine.constrainedGreedy(ids, maxNew) { state(it, m, rs) }
        return Decoded(orFallback(text, msg, results), "byte_grammar", (System.nanoTime() - t0) / 1e6)
    }

    /** [text] when it is a complete call ([complete]), else [FALLBACK]: what [decode] returns. */
    fun orFallback(text: String, msg: String, results: List<String> = emptyList()): String =
        if (complete(text, msg, results)) text.trim() else FALLBACK

    /** The model's text -> (tool, spans), or null when it is not a call. */
    fun parse(text: String): Pair<String, Map<String, String>>? {
        val t = text.trim()
        val name = t.substringBefore(' ')
        if (t == DONE) return DONE to emptyMap()
        if (name !in KEYS) return null
        val rest = t.substringAfter(' ', "").trim()
        if (rest.isEmpty()) return name to emptyMap()
        return try {
            val o = org.json.JSONObject(rest)
            name to o.keys().asSequence().associateWith { o.getString(it) }
        } catch (e: Exception) { null }
    }

    /** A contact span that is only a phone number ("98004 91675"): dialled as the number, not looked
     *  up as a name. Multi-step probe 2 found the model doing this; as tool_calls.contact_is_number. */
    fun contactIsNumber(contact: String): Boolean {
        val sp = Spoken.spoken(contact).trim()
        return sp.isNotEmpty() && Regex("""[+\d\s-]+""").matches(sp) && Agent.findNumber(sp) != null
    }

    /** Copied spans -> the arguments Tools.kt takes, through the same parsers the rules use. */
    fun args(tool: String, s: Map<String, String>, q: String): Map<String, Any?> {
        fun g(k: String) = s[k]?.trim().orEmpty()
        return when (tool) {
            "set_alarm", "set_reminder" -> {
                val w = Spoken.spoken("${g("time")} ${g("date")}".trim())
                val t = (if (w.isNotEmpty()) Agent.findTime(w) else null)
                    ?: if (Regex("""\btomorrow\b|कल|\bkal\b""").containsMatchIn(Agent.fold(g("date")))) Agent.Time(null, 0, 1) else null
                if (tool == "set_alarm") mapOf("time" to t) else mapOf("text" to g("text").ifEmpty { "Reminder" }, "when" to t)
            }
            "set_timer" -> mapOf("seconds" to Agent.findSeconds(Spoken.spoken(g("duration"))))
            "call", "send_sms" -> {
                var num = if (g("number").isNotEmpty()) Agent.findNumber(Spoken.spoken(g("number"))) else null
                var contact = g("contact")
                if (num == null && contactIsNumber(contact)) { num = Agent.findNumber(Spoken.spoken(contact)); contact = "" }
                if (tool == "call") mapOf("number" to num, "contact" to contact)
                else mapOf("number" to num, "contact" to contact, "text" to g("text"))
            }
            "send_email" -> mapOf("to" to g("address"), "subject" to g("subject"), "text" to g("text"), "contact" to g("contact"))
            "add_note" -> mapOf("text" to g("text").ifEmpty { Agent.noteText(q) })
            else -> Agent.argsFor(tool, q)       // flashlight, volume, calculator: the rules read the message
        }
    }
}
