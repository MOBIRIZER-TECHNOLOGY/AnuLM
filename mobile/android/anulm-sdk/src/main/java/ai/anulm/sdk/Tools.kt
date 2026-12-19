package ai.anulm.sdk

/**
 * Tools the model may call, each behind a gate the app sets and the model cannot change:
 *
 *  - [Policy.ALLOW]: runs when called.
 *  - [Policy.ASK]: runs only after the person says yes ([ToolRegistry.invoke]'s `confirm`); no answer is no.
 *  - [Policy.NEVER]: never runs; the handler is not called.
 *
 * The gate is enforced here, in code, on every call: the model only produces a [Call] (a name and
 * arguments), and the handler is reachable only through [ToolRegistry.invoke]. Unknown tools, missing
 * required arguments and arguments the tool did not declare are refused before any gate is asked.
 *
 *     val tools = ToolRegistry()
 *     tools.register(Tool("set_alarm", "Set an alarm", listOf(Param("time", required = true)), Policy.ASK)) { args ->
 *         ToolResult.ok("Alarm set for ${args["time"]}")
 *     }
 *     val out = tools.invoke(Call("set_alarm", mapOf("time" to "6:00")), confirm = { call -> askPerson(call) })
 */
enum class Policy { ALLOW, ASK, NEVER }

/**
 * What an argument's value may be. The registry checks names only ([ToolRegistry.check]); the types are for the
 * model's side: [ai.anulm.sdk.decode.ToolCallGrammar] lets the model write only values of the declared type.
 */
sealed class ArgType {
    /** Any text without a double quote (not blank). */
    object Text : ArgType()
    /** A number: -?digits(.digits)? */
    object Number : ArgType()
    /** One of [values], exactly. */
    data class OneOf(val values: List<String>) : ArgType()
    /**
     * Whole words copied from the person's message (or, with [fromResults], from an earlier tool's result):
     * the model can choose the wrong span but cannot invent one. The app's tool calls use this (ToolCall.kt).
     */
    data class Copied(val fromResults: Boolean = false) : ArgType()
}

data class Param(val name: String, val description: String = "", val required: Boolean = false,
                 val type: ArgType = ArgType.Text)

data class Tool(val name: String, val description: String, val params: List<Param> = emptyList(),
                val defaultPolicy: Policy = Policy.ASK) {
    init { require(NAME.matches(name)) { "tool name must be lower_snake_case: $name" } }
    private companion object { val NAME = Regex("[a-z][a-z0-9_]{0,63}") }
}

data class Call(val tool: String, val args: Map<String, String> = emptyMap())

data class ToolResult(val ok: Boolean, val text: String) {
    companion object {
        fun ok(text: String) = ToolResult(true, text)
        fun error(text: String) = ToolResult(false, text)
    }
}

/** What happened to one call. Only [Ran] means the handler was called. */
sealed class Outcome {
    data class Ran(val result: ToolResult) : Outcome()
    /** The person said no to an Ask tool (or did not answer). */
    data class Declined(val call: Call) : Outcome()
    /** Never run: the tool is NEVER, unknown, the arguments are wrong, or (in an agent graph) the call is not one the
     *  tool grammar lets the model write (NOT_IN_GRAMMAR: e.g. a copied value that is not in the message). */
    data class Refused(val call: Call, val reason: Reason, val detail: String = "") : Outcome()
    enum class Reason { POLICY_NEVER, UNKNOWN_TOOL, BAD_ARGUMENTS, HANDLER_FAILED, NOT_IN_GRAMMAR }
}

/** Where the person's choices live. The app keeps them (e.g. SharedPreferences); the default is memory. */
interface PolicyStore {
    fun get(tool: String): Policy?
    fun set(tool: String, policy: Policy)
}

class MemoryPolicyStore : PolicyStore {
    private val m = java.util.concurrent.ConcurrentHashMap<String, Policy>()
    override fun get(tool: String) = m[tool]
    override fun set(tool: String, policy: Policy) { m[tool] = policy }
}

class ToolRegistry(private val store: PolicyStore = MemoryPolicyStore()) {
    private val tools = java.util.concurrent.ConcurrentHashMap<String, Pair<Tool, suspend (Map<String, String>) -> ToolResult>>()

    fun register(tool: Tool, handler: suspend (Map<String, String>) -> ToolResult) {
        require(tools.putIfAbsent(tool.name, tool to handler) == null) { "tool already registered: ${tool.name}" }
    }

    fun tools(): List<Tool> = tools.values.map { it.first }.sortedBy { it.name }

    /** The policy in force: the person's choice, else the tool's default. Unknown tools are NEVER. */
    fun policy(name: String): Policy = tools[name]?.let { store.get(name) ?: it.first.defaultPolicy } ?: Policy.NEVER

    fun setPolicy(name: String, policy: Policy) {
        require(tools.containsKey(name)) { "unknown tool: $name" }
        store.set(name, policy)
    }

    /**
     * Why [call] would be refused before any gate is asked (unknown tool, undeclared or missing arguments), or
     * null when it is well formed. The policy is not looked at here (see [policy]); the graph engine uses this to
     * avoid asking the person about a call that cannot run.
     */
    fun check(call: Call): Outcome.Refused? {
        val (tool, _) = tools[call.tool] ?: return Outcome.Refused(call, Outcome.Reason.UNKNOWN_TOOL)
        val declared = tool.params.map { it.name }.toSet()
        val extra = call.args.keys - declared
        val missing = tool.params.filter { it.required && call.args[it.name].isNullOrBlank() }.map { it.name }
        if (extra.isNotEmpty() || missing.isNotEmpty())
            return Outcome.Refused(call, Outcome.Reason.BAD_ARGUMENTS,
                listOfNotNull(extra.takeIf { it.isNotEmpty() }?.let { "not declared: ${it.sorted()}" },
                              missing.takeIf { it.isNotEmpty() }?.let { "missing: $it" }).joinToString("; "))
        return null
    }

    /**
     * Runs [call] if its gate lets it. [confirm] is asked only for an ASK tool, with the checked call;
     * it returns true only when the person said yes. A handler that throws gives HANDLER_FAILED.
     */
    suspend fun invoke(call: Call, confirm: suspend (Call) -> Boolean): Outcome =
        run(call, confirm).also { o ->
            // The tool name and how it ended; never the arguments (they can hold what the child said).
            val how = when (o) {
                is Outcome.Ran -> if (o.result.ok) "ran" else "ran, tool said no"
                is Outcome.Declined -> "declined by the person"
                is Outcome.Refused -> "refused: ${o.reason}"
            }
            val lvl = if (o is Outcome.Refused && o.reason == Outcome.Reason.HANDLER_FAILED) AnuLog.Level.WARN else AnuLog.Level.INFO
            AnuLog.log(lvl, AnuLog.TOOLS, "${call.tool} (${policy(call.tool)}): $how", null)
        }

    private suspend fun run(call: Call, confirm: suspend (Call) -> Boolean): Outcome {
        check(call)?.let { return it }
        val handler = tools.getValue(call.tool).second
        when (policy(call.tool)) {
            Policy.NEVER -> return Outcome.Refused(call, Outcome.Reason.POLICY_NEVER)
            Policy.ASK -> {
                val yes = try { confirm(call) } catch (e: kotlinx.coroutines.CancellationException) { throw e }
                          catch (e: Exception) { false }
                if (!yes) return Outcome.Declined(call)
            }
            Policy.ALLOW -> {}
        }
        return try {
            Outcome.Ran(handler(call.args))
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: Exception) {
            Outcome.Refused(call, Outcome.Reason.HANDLER_FAILED, e.message ?: e.javaClass.simpleName)
        }
    }
}
