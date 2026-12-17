package ai.anulm.sdk.decode

import ai.anulm.sdk.ArgType
import ai.anulm.sdk.Call
import ai.anulm.sdk.Param
import ai.anulm.sdk.Policy
import ai.anulm.sdk.ToolRegistry

/**
 * The grammar of a tool call as AnuLM writes it (the app's ToolCall.kt, trained on mobile/agent/toolcall/):
 *
 *     " " name                                     a tool without arguments, or a bare word (answer, unsupported)
 *     " " name " {" "\"" key "\": \"" value "\"" (", " "\"" key "\": \"" value "\"")* "}"
 *
 * Only registered tools whose policy is ALLOW or ASK may be named (NEVER ones cannot be written at all), each key
 * once and only the tool's own, every required key before "}", and each value as its [ArgType] says: any text
 * without a quote (not blank), a number, one of an enum's values, or whole words copied from the message
 * ([Context.message]) or from earlier tools' results ([Context.results], for [ArgType.Copied] with fromResults).
 * A prefix is refused as soon as no valid call can continue it (", " when no key is left), so the decoder never
 * gets stuck. No value holds a control character or a backslash (JSON would read either differently), so a
 * complete call is always the JSON the decoder meant.
 *
 *     val grammar = ToolCallGrammar.from(registry, bare = listOf("answer", "unsupported"))
 *     val r = engine.generateConstrained(ids, 48, grammar.constraint(engine.vocab, ToolCallGrammar.Context(message)))
 *     val call: Call? = grammar.parse(r.text)          // null for a bare word
 *
 * Build it again after a policy change (it keeps the tools and policies it was made with).
 */
class ToolCallGrammar(val tools: List<Spec>, val bare: List<String> = emptyList()) {
    /** One callable tool: its arguments, and whether it may be written without any ([canEndBare]). */
    data class Spec(val name: String, val params: List<Param>, val canEndBare: Boolean) {
        val required: Set<String> = params.filter { it.required }.map { it.name }.toSet()
        fun param(key: String): Param? = params.firstOrNull { it.name == key }
    }

    /** What copied values may come from: the person's message and earlier tools' results. */
    class Context(val message: String = "", val results: List<String> = emptyList()) {
        internal val msg: ByteArray = message.toByteArray(Charsets.UTF_8)
        internal val res: List<ByteArray> = results.map { it.toByteArray(Charsets.UTF_8) }
    }

    private val byName = tools.associateBy { it.name }
    private val names: List<String> = tools.map { it.name } + bare

    init {
        require(names.toSet().size == names.size) { "a name is both a tool and a bare word" }
        require(names.all { NAME.matches(it) }) { "names must be lower_snake_case" }
    }

    /** The start state for one call. */
    fun start(ctx: Context = Context()): GrammarState = Start(Env(this, ctx))

    /** A constraint for one call ([vocab]: the model's tokens, e.g. AnuLMEngine.vocab). */
    fun constraint(vocab: TokenVocab, ctx: Context = Context()): GrammarConstraint = GrammarConstraint(vocab, start(ctx))

    /** "bad", "open" (valid so far) or "done" (a complete call), as the app's ToolCall.state says it. */
    fun state(prefix: ByteArray, ctx: Context = Context()): String {
        var s: GrammarState? = start(ctx)
        for (b in prefix) { s = s?.next(b.toInt() and 0xFF) ?: return "bad" }
        return if (s!!.done) "done" else "open"
    }

    /**
     * [call] as the model would write it (" name {\"key\": \"value\", ...}"), or null when no text of this
     * grammar can say it (a value with a quote).
     */
    fun render(call: Call): String? {
        if (call.args.values.any { '"' in it }) return null
        return if (call.args.isEmpty()) " ${call.tool}"
        else " ${call.tool} {" + call.args.entries.joinToString(", ") { (k, v) -> "\"$k\": \"$v\"" } + "}"
    }

    /**
     * Whether [call] is one this grammar lets the model write in [ctx]: a callable tool (or bare word), its own
     * keys once each, every required key, and each value of its [ArgType] (a copied value must be whole words of
     * the message or, where allowed, of a result). The check a call from any planner gets before it runs
     * ([ai.anulm.sdk.graph.AgentGraph]); a call decoded with [constraint] always passes.
     */
    fun accepts(call: Call, ctx: Context = Context()): Boolean =
        render(call)?.let { state(it.toByteArray(Charsets.UTF_8), ctx) == "done" } == true

    /** A complete call's text -> the [Call]; a bare word -> Call(word); null when it is not a complete call. */
    fun parse(text: String, ctx: Context = Context()): Call? {
        val g = (if (text.startsWith(" ")) text else " $text").trimEnd().toByteArray(Charsets.UTF_8)
        if (state(g, ctx) != "done") return null
        val t = String(g, Charsets.UTF_8).trim()
        val name = t.substringBefore(' ')
        val rest = t.substringAfter(' ', "")
        if (rest.isEmpty()) return Call(name)
        val args = LinkedHashMap<String, String>()
        for (m in PAIR.findAll(rest)) args[m.groupValues[1]] = m.groupValues[2]
        return Call(name, args)
    }

    // ---------------------------------------------------------------- the states

    /** Per-call constants; compared by identity (one per call), so states of one call compare by value. */
    private class Env(val g: ToolCallGrammar, val ctx: Context) {
        val starts: List<Pair<Int, IntArray>> by lazy {
            // where a copied value may start in each source: its start, or after a space or a quote
            (listOf(ctx.msg) + ctx.res).mapIndexed { si, src -> si to (0..src.size).filter { p -> boundaryBefore(src, p) }.toIntArray() }
        }
        fun source(i: Int): ByteArray = if (i == 0) ctx.msg else ctx.res[i - 1]
    }

    private data class Start(val env: Env) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? = if (b == ' '.code) Name(env, "") else null
    }

    private data class Name(val env: Env, val prefix: String) : GrammarState {
        private val tool get() = env.g.byName[prefix]
        override val done: Boolean get() = prefix in env.g.bare || tool?.let { it.canEndBare } == true
        override fun next(b: Int): GrammarState? {
            val t = tool
            if (b == ' '.code && t != null && t.params.isNotEmpty()) return Lit(env, "{\"", Key(env, t.name, emptySet(), ""))
            if (b >= 0x80) return null
            val p = prefix + b.toChar()
            return if (env.g.names.any { it.startsWith(p) }) Name(env, p) else null
        }
    }

    /** Must write [rest] next, then go on in [then]. */
    private data class Lit(val env: Env, val rest: String, val then: GrammarState) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? =
            if (b != rest[0].code) null else if (rest.length == 1) then else Lit(env, rest.substring(1), then)
    }

    private data class Key(val env: Env, val tool: String, val used: Set<String>, val prefix: String) : GrammarState {
        override val done get() = false
        private val open: List<Param> get() = env.g.byName.getValue(tool).params.filter { it.name !in used }
        override fun next(b: Int): GrammarState? {
            if (b == '"'.code) {
                val p = open.firstOrNull { it.name == prefix } ?: return null
                return Lit(env, ": \"", valueStart(env, tool, used + p.name, p))
            }
            if (b >= 0x80) return null
            val k = prefix + b.toChar()
            return if (open.any { it.name.startsWith(k) }) Key(env, tool, used, k) else null
        }
    }

    /** After a value's closing quote: "}" when every required key is there, or ", " and another key. */
    private data class After(val env: Env, val tool: String, val used: Set<String>) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? {
            val spec = env.g.byName.getValue(tool)
            return when {
                b == '}'.code && used.containsAll(spec.required) -> End
                b == ','.code && spec.params.any { it.name !in used } -> Lit(env, " \"", Key(env, tool, used, ""))
                else -> null
            }
        }
    }

    private object End : GrammarState {
        override val done get() = true
        override fun next(b: Int): GrammarState? = null
    }

    /** Any text without a quote; closes when not blank. */
    private data class TextValue(val env: Env, val tool: String, val used: Set<String>, val nonBlank: Boolean) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? = when {
            b == '"'.code -> if (nonBlank) After(env, tool, used) else null
            b < 0x20 || b == '\\'.code -> null
            else -> TextValue(env, tool, used, nonBlank || !(b == ' '.code))
        }
    }

    /** -?digits(.digits)? : [phase] 0 start, 1 after '-', 2 in digits, 3 after '.', 4 in decimals. */
    private data class NumberValue(val env: Env, val tool: String, val used: Set<String>, val phase: Int) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? {
            val digit = b in '0'.code..'9'.code
            return when {
                b == '"'.code -> if (phase == 2 || phase == 4) After(env, tool, used) else null
                b == '-'.code && phase == 0 -> copy(phase = 1)
                digit && phase <= 2 -> copy(phase = 2)
                digit && phase >= 3 -> copy(phase = 4)
                b == '.'.code && phase == 2 -> copy(phase = 3)
                else -> null
            }
        }
    }

    /** One of [values]; [len] bytes of it written so far, [alive] the values that still fit. */
    private data class EnumValue(val env: Env, val tool: String, val used: Set<String>, val alive: List<String>, val len: Int) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? {
            if (b == '"'.code) return if (alive.any { it.toByteArray(Charsets.UTF_8).size == len }) After(env, tool, used) else null
            val keep = alive.filter { v -> v.toByteArray(Charsets.UTF_8).let { it.size > len && (it[len].toInt() and 0xFF) == b } }
            return if (keep.isEmpty()) null else EnumValue(env, tool, used, keep, len + 1)
        }
    }

    /**
     * Whole words copied from a source. [ends] holds, per source, the end positions of the places the value so
     * far is found at (each starting at a word start); the value closes when one of them ends at a word end.
     */
    private data class CopiedValue(val env: Env, val tool: String, val used: Set<String>, val ends: List<Long>, val nonBlank: Boolean) : GrammarState {
        override val done get() = false
        override fun next(b: Int): GrammarState? {
            if (b == '"'.code) {
                if (!nonBlank) return null
                return if (ends.any { e -> boundaryAfter(env.source((e ushr 32).toInt()), (e and 0xFFFFFFFFL).toInt()) }) After(env, tool, used) else null
            }
            if (b < 0x20 || b == '\\'.code) return null            // as TextValue: JSON would read it differently
            val keep = ArrayList<Long>()
            for (e in ends) {
                val src = env.source((e ushr 32).toInt()); val p = (e and 0xFFFFFFFFL).toInt()
                if (p < src.size && (src[p].toInt() and 0xFF) == b) keep += e + 1
            }
            return if (keep.isEmpty()) null else CopiedValue(env, tool, used, keep, nonBlank || !isSpace(b))
        }
    }

    companion object {
        private val NAME = Regex("[a-z][a-z0-9_]{0,63}")
        private val PAIR = Regex("\"([a-z][a-z0-9_]*)\": \"([^\"]*)\"")

        /**
         * The grammar of [registry]'s callable tools: ALLOW and ASK ones (NEVER ones are left out, so the model
         * cannot name them). [bare]: words that end a call alone (e.g. "answer", "unsupported", "done").
         * [argsNeeded]: tools that must have at least one argument although none is required (the app's set_alarm:
         * a time or a date). A tool may otherwise be written bare when it has no required argument.
         * [callableOnly] false keeps NEVER tools too (to check a call's form while the gate refuses it by policy).
         */
        fun from(registry: ToolRegistry, bare: List<String> = emptyList(), argsNeeded: Set<String> = emptySet(),
                 callableOnly: Boolean = true): ToolCallGrammar =
            ToolCallGrammar(registry.tools().filter { !callableOnly || registry.policy(it.name) != Policy.NEVER }.map { t ->
                Spec(t.name, t.params, t.params.isEmpty() || (t.params.none { it.required } && t.name !in argsNeeded))
            }, bare)

        private fun valueStart(env: Env, tool: String, used: Set<String>, p: Param): GrammarState = when (val t = p.type) {
            ArgType.Text -> TextValue(env, tool, used, false)
            ArgType.Number -> NumberValue(env, tool, used, 0)
            is ArgType.OneOf -> EnumValue(env, tool, used, t.values, 0)
            is ArgType.Copied -> CopiedValue(env, tool, used, env.starts.filter { (si, _) -> si == 0 || t.fromResults }
                .flatMap { (si, ps) -> ps.map { (si.toLong() shl 32) or it.toLong() } }, false)
        }

        // What may bound a copied value (the app's ToolCall.STARTS / ENDS).
        private val QUOTES = listOf("'", "\"", "‘", "’", "“", "”").map { it.toByteArray(Charsets.UTF_8) }
        private val ENDS = listOf(" ", ",", ".", "?", "!", ":", ";", "।").map { it.toByteArray(Charsets.UTF_8) } + QUOTES
        private val STARTS = listOf(" ".toByteArray()) + QUOTES

        private fun isSpace(b: Int) = b == ' '.code || b == '\t'.code || b == '\n'.code || b == '\r'.code

        private fun at(src: ByteArray, i: Int, t: ByteArray): Boolean {
            if (i < 0 || i + t.size > src.size) return false
            for (k in t.indices) if (src[i + k] != t[k]) return false
            return true
        }

        internal fun boundaryBefore(src: ByteArray, p: Int): Boolean = p == 0 || STARTS.any { at(src, p - it.size, it) }
        internal fun boundaryAfter(src: ByteArray, e: Int): Boolean = e == src.size || ENDS.any { at(src, e, it) }
    }
}
