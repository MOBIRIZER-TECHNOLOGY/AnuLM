package ai.anulm.sdk.graph

import ai.anulm.sdk.AnuLog
import ai.anulm.sdk.Call
import ai.anulm.sdk.Outcome
import ai.anulm.sdk.Policy
import ai.anulm.sdk.ToolRegistry
import kotlinx.coroutines.CancellationException

/** The entry and exit of every graph. */
const val START = "__start__"
const val END = "__end__"

/**
 * A small LangGraph-style workflow: a typed state [S] (best an immutable data class), nodes that take the state
 * and return the next one (suspend functions), plain and conditional edges, START and END.
 *
 *     val g = StateGraph<MyState>()
 *         .addNode("plan") { s -> planner(s) }
 *         .addToolNode("act", tools, call = { it.pending }, apply = { s, out -> s.withResult(out) })
 *         .addEdge(START, "plan")
 *         .addConditionalEdges("plan", setOf("act", END)) { s -> if (s.pending != null) "act" else END }
 *         .addEdge("act", "plan")
 *         .compile(maxSteps = 12)
 *     when (val r = g.run(MyState(question))) {
 *         is RunResult.Done -> r.state
 *         is RunResult.Interrupted -> { /* show r.call, ask the person */ g.resume(r, approved = yes) }
 *         is RunResult.StepLimit, is RunResult.Failed -> ...
 *     }
 *
 * A tool node is gated by the SDK's [ToolRegistry]: ALLOW runs, NEVER is refused (the handler is never
 * called), ASK stops the run with [RunResult.Interrupted] ("waiting for approval") until [Graph.resume] gives the
 * person's answer. Bad calls (unknown tool, wrong arguments) are refused without asking.
 */
class StateGraph<S> {
    internal sealed class Node<S> {
        class Plain<S>(val fn: suspend (S) -> S) : Node<S>()
        class ToolStep<S>(val tools: ToolRegistry, val call: (S) -> Call?, val apply: (S, Outcome) -> S,
                          val check: ((S, Call) -> Outcome.Refused?)? = null) : Node<S>()
    }
    internal sealed class Edge<S> {
        class To<S>(val to: String) : Edge<S>()
        class Route<S>(val targets: Set<String>, val route: (S) -> String) : Edge<S>()
    }

    private val nodes = LinkedHashMap<String, Node<S>>()
    private val edges = LinkedHashMap<String, Edge<S>>()

    fun addNode(name: String, fn: suspend (S) -> S): StateGraph<S> = apply { put(name, Node.Plain(fn)) }

    /**
     * A node that runs the tool call [call] picks from the state (null: nothing to run, the state passes on) behind
     * the tool's gate, and folds the [Outcome] into the state with [apply]. [apply] is called for every outcome:
     * Ran, Declined, Refused. [check], after the registry's own check: a reason to refuse the call before any gate
     * is asked (AgentGraph: the call must be one the tool grammar allows), or null to go on.
     */
    fun addToolNode(name: String, tools: ToolRegistry, call: (S) -> Call?, apply: (S, Outcome) -> S,
                    check: ((S, Call) -> Outcome.Refused?)? = null): StateGraph<S> =
        apply { put(name, Node.ToolStep(tools, call, apply, check)) }

    fun addEdge(from: String, to: String): StateGraph<S> = apply { setEdge(from, Edge.To(to)) }

    /** After [from], [route] picks the next node; it must be one of [targets] (END allowed). */
    fun addConditionalEdges(from: String, targets: Set<String>, route: (S) -> String): StateGraph<S> =
        apply { setEdge(from, Edge.Route(targets, route)) }

    /** Checks the graph (every target exists, every node has a way on) and freezes it. */
    fun compile(maxSteps: Int = 25): Graph<S> {
        require(maxSteps > 0) { "maxSteps must be positive" }
        require(START in edges) { "no edge from START" }
        for ((from, e) in edges) {
            val targets = when (e) { is Edge.To -> setOf(e.to); is Edge.Route -> e.targets }
            require(targets.isNotEmpty()) { "no targets after $from" }
            for (t in targets) require(t == END || t in nodes) { "edge $from -> $t: no node $t" }
        }
        for (n in nodes.keys) require(n in edges) { "node $n has no edge out (add one to END)" }
        return Graph(LinkedHashMap(nodes), LinkedHashMap(edges), maxSteps)
    }

    private fun put(name: String, node: Node<S>) {
        require(name.isNotBlank() && name != START && name != END) { "bad node name: $name" }
        require(nodes.putIfAbsent(name, node) == null) { "node already added: $name" }
    }

    private fun setEdge(from: String, e: Edge<S>) {
        require(from != END) { "no edges out of END" }
        require(edges.putIfAbsent(from, e) == null) { "$from already has an edge out" }
    }
}

/** One node run: its name, how long it took and, for a tool node, what happened to the call. */
data class Step(val node: String, val ms: Double, val outcome: Outcome? = null)

sealed class RunResult<S> {
    abstract val state: S
    abstract val trace: List<Step>

    /** Reached END. */
    data class Done<S>(override val state: S, override val trace: List<Step>) : RunResult<S>()

    /** Stopped before an ASK tool ran: "waiting for approval". Pass this to [Graph.resume] with the answer. */
    data class Interrupted<S>(override val state: S, override val trace: List<Step>, val node: String, val call: Call,
                              internal val steps: Int) : RunResult<S>() {
        val reason: String get() = "waiting for approval"
    }

    /** More than maxSteps nodes ran (a loop that did not end). */
    data class StepLimit<S>(override val state: S, override val trace: List<Step>, val maxSteps: Int) : RunResult<S>()

    /** A node or a route threw; [state] is the state before it. */
    data class Failed<S>(override val state: S, override val trace: List<Step>, val node: String, val error: Throwable) : RunResult<S>()
}

class Graph<S> internal constructor(
    private val nodes: Map<String, StateGraph.Node<S>>,
    private val edges: Map<String, StateGraph.Edge<S>>,
    val maxSteps: Int,
) {
    val nodeNames: Set<String> get() = nodes.keys

    suspend fun run(initial: S): RunResult<S> {
        val next = try { next(START, initial) } catch (e: CancellationException) { throw e } catch (e: Exception) {
            return RunResult.Failed(initial, emptyList(), START, e).also(::logEnd)
        }
        return loop(next, initial, 0, emptyList()).also(::logEnd)
    }

    /** One line per run: how it ended, the node path and the time. No state (it can hold the child's words). */
    private fun logEnd(r: RunResult<S>) {
        val path = r.trace.joinToString(">") { it.node }
        val ms = r.trace.sumOf { it.ms }.toLong()
        when (r) {
            is RunResult.Done -> AnuLog.d(AnuLog.GRAPH, "done in $ms ms: $path")
            is RunResult.Interrupted -> AnuLog.d(AnuLog.GRAPH, "waiting at ${r.node} to ask about ${r.call.tool}: $path")
            is RunResult.StepLimit -> AnuLog.w(AnuLog.GRAPH, "stopped at the ${r.maxSteps}-step limit: $path")
            is RunResult.Failed -> AnuLog.w(AnuLog.GRAPH, "failed at ${r.node}: $path", r.error)
        }
    }

    /**
     * Continues an interrupted run with the person's answer to the call: [approved] true runs the tool (if its
     * policy still allows; a tool switched to NEVER meanwhile is refused), false declines it. The tool node's
     * apply gets the outcome and the run goes on from there.
     */
    suspend fun resume(at: RunResult.Interrupted<S>, approved: Boolean): RunResult<S> {
        val node = nodes[at.node] as? StateGraph.Node.ToolStep<S> ?: error("${at.node} is not a tool node of this graph")
        val t0 = System.nanoTime()
        val state: S
        val outcome: Outcome
        try {
            outcome = node.tools.invoke(at.call) { approved }
            state = node.apply(at.state, outcome)
        } catch (e: CancellationException) { throw e } catch (e: Exception) {
            return RunResult.Failed(at.state, at.trace, at.node, e)
        }
        val trace = at.trace + Step(at.node, (System.nanoTime() - t0) / 1e6, outcome)
        val next = try { next(at.node, state) } catch (e: CancellationException) { throw e } catch (e: Exception) {
            return RunResult.Failed(state, trace, at.node, e)
        }
        return loop(next, state, at.steps, trace).also(::logEnd)
    }

    private suspend fun loop(first: String, initial: S, stepsSoFar: Int, traceSoFar: List<Step>): RunResult<S> {
        var cur = first
        var state = initial
        var steps = stepsSoFar
        val trace = ArrayList(traceSoFar)
        while (cur != END) {
            if (steps >= maxSteps) return RunResult.StepLimit(state, trace, maxSteps)
            steps++
            val t0 = System.nanoTime()
            var outcome: Outcome? = null
            try {
                when (val n = nodes.getValue(cur)) {
                    is StateGraph.Node.Plain -> state = n.fn(state)
                    is StateGraph.Node.ToolStep -> {
                        val call = n.call(state)
                        if (call != null) {
                            val bad = n.tools.check(call) ?: n.check?.invoke(state, call)
                            outcome = when {
                                bad != null -> bad
                                n.tools.policy(call.tool) == Policy.ASK ->
                                    return RunResult.Interrupted(state, trace.toList(), cur, call, steps)
                                else -> n.tools.invoke(call) { false }      // ALLOW runs, NEVER is refused
                            }
                            state = n.apply(state, outcome)
                        }
                    }
                }
            } catch (e: CancellationException) { throw e } catch (e: Exception) {
                return RunResult.Failed(state, trace, cur, e)
            }
            trace += Step(cur, (System.nanoTime() - t0) / 1e6, outcome)
            cur = try { next(cur, state) } catch (e: CancellationException) { throw e } catch (e: Exception) {
                return RunResult.Failed(state, trace, cur, e)
            }
        }
        return RunResult.Done(state, trace)
    }

    private fun next(from: String, state: S): String = when (val e = edges.getValue(from)) {
        is StateGraph.Edge.To -> e.to
        is StateGraph.Edge.Route -> e.route(state).also { require(it in e.targets) { "route from $from gave $it, not one of ${e.targets}" } }
    }
}
