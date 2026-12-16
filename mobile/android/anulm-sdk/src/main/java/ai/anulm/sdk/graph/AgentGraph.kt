package ai.anulm.sdk.graph

import ai.anulm.sdk.Call
import ai.anulm.sdk.Outcome
import ai.anulm.sdk.ToolRegistry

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
 */
object AgentGraph {
    fun build(planner: Planner, tools: ToolRegistry, maxSteps: Int = 12): Graph<AgentState> =
        StateGraph<AgentState>()
            .addNode("plan") { s ->
                when (val p = planner.plan(s)) {
                    is PlanStep.Use -> s.copy(pending = p.call, answer = null)
                    is PlanStep.Answer -> s.copy(pending = null, answer = p.text)
                }
            }
            .addToolNode("tool", tools, call = { it.pending }) { s, out -> s.copy(done = s.done + (s.pending!! to out), pending = null) }
            .addEdge(START, "plan")
            .addConditionalEdges("plan", setOf("tool", END)) { s -> if (s.pending != null) "tool" else END }
            .addEdge("tool", "plan")
            .compile(maxSteps)
}
