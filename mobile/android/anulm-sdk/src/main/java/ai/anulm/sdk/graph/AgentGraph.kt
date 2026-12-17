package ai.anulm.sdk.graph

import ai.anulm.sdk.Call
import ai.anulm.sdk.Outcome
import ai.anulm.sdk.ToolRegistry
import ai.anulm.sdk.decode.ToolCallGrammar

/** The agent graph's state: the request, what each tool call did, and the planner's next move. */
data class AgentState(
    val request: String,
    val done: List<Pair<Call, Outcome>> = emptyList(),
    /** The call the planner wants run next; null once it answers. */
    val pending: Call? = null,
    val answer: String? = null,
)

/** The planner's move: run a tool, or answer. */
sealed class PlanStep {
    data class Use(val call: Call) : PlanStep()
    data class Answer(val text: String) : PlanStep()
}

/** The planner node: AnuLM (the model) in the app, through its own prompt and parser (Agent.kt). */
fun interface Planner { suspend fun plan(state: AgentState): PlanStep }

/**
 * The standard agent graph: plan -> (tool -> plan)* -> END. The planner (AnuLM) picks a tool call or answers;
 * every call goes through the [ToolRegistry] gate (ALLOW runs, ASK interrupts the run "waiting for approval",
 * NEVER is refused and the planner sees the refusal). [maxSteps] stops a planner that never answers.
 *
 * Whatever the planner is (decoded with [ToolCallGrammar.constraint] or not), a call runs only when the tool
 * grammar of [tools] could have written it ([ToolCallGrammar.accepts]): its own keys, values of the declared
 * [ai.anulm.sdk.ArgType] (a copied value must be whole words of the request or, where allowed, of an earlier
 * tool's result). Otherwise it is refused (NOT_IN_GRAMMAR) before any gate is asked, and the planner sees that.
 * [checkGrammar] false: the registry's own checks only.
 */
object AgentGraph {
    /** The results a copied value may come from: the text of every tool that ran so far, in order. */
    fun results(s: AgentState): List<String> = s.done.mapNotNull { (it.second as? Outcome.Ran)?.result?.text }

    /** Why [call] may not run in [s] by the tool grammar of [tools], or null when it may. */
    fun grammarCheck(tools: ToolRegistry, s: AgentState, call: Call): Outcome.Refused? {
        val g = ToolCallGrammar.from(tools, callableOnly = false)
        return if (g.accepts(call, ToolCallGrammar.Context(s.request, results(s)))) null
        else Outcome.Refused(call, Outcome.Reason.NOT_IN_GRAMMAR, "not a call the tool grammar allows: ${g.render(call) ?: call}")
    }

    fun build(planner: Planner, tools: ToolRegistry, maxSteps: Int = 12, checkGrammar: Boolean = true): Graph<AgentState> =
        StateGraph<AgentState>()
            .addNode("plan") { s ->
                when (val p = planner.plan(s)) {
                    is PlanStep.Use -> s.copy(pending = p.call, answer = null)
                    is PlanStep.Answer -> s.copy(pending = null, answer = p.text)
                }
            }
            .addToolNode("tool", tools, call = { it.pending },
                         apply = { s, out -> s.copy(done = s.done + (s.pending!! to out), pending = null) },
                         check = if (checkGrammar) { s, c -> grammarCheck(tools, s, c) } else null)
            .addEdge(START, "plan")
            .addConditionalEdges("plan", setOf("tool", END)) { s -> if (s.pending != null) "tool" else END }
            .addEdge("tool", "plan")
            .compile(maxSteps)
}
