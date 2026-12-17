package ai.anulm.sdk.graph

import ai.anulm.sdk.Call
import ai.anulm.sdk.Outcome
import ai.anulm.sdk.Param
import ai.anulm.sdk.Policy
import ai.anulm.sdk.Tool
import ai.anulm.sdk.ToolRegistry
import ai.anulm.sdk.ToolResult
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class GraphTest {
    data class S(val n: Int = 0, val path: List<String> = emptyList()) {
        fun visit(name: String, add: Int = 0) = copy(n = n + add, path = path + name)
    }

    @Test fun linearRunVisitsNodesInOrder() = runBlocking {
        val g = StateGraph<S>()
            .addNode("a") { it.visit("a", 1) }
            .addNode("b") { it.visit("b", 10) }
            .addEdge(START, "a").addEdge("a", "b").addEdge("b", END)
            .compile()
        val r = g.run(S())
        assertTrue(r is RunResult.Done)
        assertEquals(listOf("a", "b"), r.state.path)
        assertEquals(11, r.state.n)
        assertEquals(listOf("a", "b"), r.trace.map { it.node })
    }

    @Test fun conditionalEdgeRoutesByState() = runBlocking {
        fun graph() = StateGraph<S>()
            .addNode("start") { it.visit("start") }
            .addNode("small") { it.visit("small") }
            .addNode("big") { it.visit("big") }
            .addEdge(START, "start")
            .addConditionalEdges("start", setOf("small", "big")) { if (it.n >= 5) "big" else "small" }
            .addEdge("small", END).addEdge("big", END)
            .compile()
        assertEquals(listOf("start", "small"), graph().run(S(n = 1)).state.path)
        assertEquals(listOf("start", "big"), graph().run(S(n = 7)).state.path)
    }

    @Test fun loopEndsByConditionAndStepLimitStopsEndlessLoop() = runBlocking {
        val counting = StateGraph<S>()
            .addNode("inc") { it.visit("inc", 1) }
            .addEdge(START, "inc")
            .addConditionalEdges("inc", setOf("inc", END)) { if (it.n < 3) "inc" else END }
            .compile(maxSteps = 10)
        val done = counting.run(S())
        assertTrue(done is RunResult.Done)
        assertEquals(3, done.state.n)

        val endless = StateGraph<S>()
            .addNode("inc") { it.visit("inc", 1) }
            .addEdge(START, "inc").addEdge("inc", "inc")
            .compile(maxSteps = 5)
        val r = endless.run(S())
        assertTrue(r is RunResult.StepLimit)
        assertEquals(5, r.state.n)
        assertEquals(5, (r as RunResult.StepLimit).maxSteps)
    }

    @Test fun routeOutsideTargetsAndThrowingNodeFail() = runBlocking {
        val badRoute = StateGraph<S>()
            .addNode("a") { it.visit("a") }
            .addEdge(START, "a")
            .addConditionalEdges("a", setOf(END)) { "nowhere" }
            .compile()
        assertTrue(badRoute.run(S()) is RunResult.Failed)

        val throwing = StateGraph<S>()
            .addNode("a") { it.visit("a", 1) }
            .addNode("boom") { error("model crashed") }
            .addEdge(START, "a").addEdge("a", "boom").addEdge("boom", END)
            .compile()
        val r = throwing.run(S())
        assertTrue(r is RunResult.Failed)
        r as RunResult.Failed
        assertEquals("boom", r.node)
        assertEquals(1, r.state.n)          // the state before the failing node
        assertEquals("model crashed", r.error.message)
    }

    @Test fun compileRejectsBrokenGraphs() {
        fun bad(block: () -> Unit) = try { block(); fail("expected an error") } catch (e: IllegalArgumentException) {}
        bad { StateGraph<S>().addNode("a") { it }.addEdge("a", END).compile() }                         // no START edge
        bad { StateGraph<S>().addNode("a") { it }.addEdge(START, "a").compile() }                       // a has no way out
        bad { StateGraph<S>().addNode("a") { it }.addEdge(START, "a").addEdge("a", "zz").compile() }   // unknown target
        bad { StateGraph<S>().addNode("a") { it }.addNode("a") { it } }                                 // duplicate
        bad { StateGraph<S>().addNode(END) { it } }                                                     // reserved
        bad { StateGraph<S>().addNode("a") { it }.addEdge("a", END).addEdge("a", END) }                // two edges out
    }

    // ---- tools behind the gate ----

    private class Calls { var ran = 0 }

    private fun tools(policy: Policy, calls: Calls): ToolRegistry = ToolRegistry().apply {
        register(Tool("set_alarm", "Set an alarm", listOf(Param("time", required = true)), policy)) { args ->
            calls.ran++; ToolResult.ok("alarm ${args["time"]}")
        }
    }

    private fun agent(tools: ToolRegistry, call: Call = Call("set_alarm", mapOf("time" to "6:00"))): Graph<AgentState> =
        AgentGraph.build(planner = { s ->
            if (s.done.isEmpty()) PlanStep.Use(call)
            else PlanStep.Answer(when (val o = s.done.last().second) {
                is Outcome.Ran -> "done: ${o.result.text}"
                is Outcome.Declined -> "you said no"
                is Outcome.Refused -> "not allowed: ${o.reason}"
            })
        }, tools = tools)

    @Test fun allowToolRunsWithoutAsking() = runBlocking {
        val c = Calls()
        val r = agent(tools(Policy.ALLOW, c)).run(AgentState("wake me at 6"))
        assertTrue(r is RunResult.Done)
        assertEquals("done: alarm 6:00", r.state.answer)
        assertEquals(1, c.ran)
        assertEquals(listOf("plan", "tool", "plan"), r.trace.map { it.node })
        assertTrue(r.trace[1].outcome is Outcome.Ran)
    }

    @Test fun neverToolIsBlockedAndHandlerNeverRuns() = runBlocking {
        val c = Calls()
        val r = agent(tools(Policy.NEVER, c)).run(AgentState("wake me at 6"))
        assertTrue(r is RunResult.Done)
        assertEquals(0, c.ran)
        assertEquals("not allowed: POLICY_NEVER", r.state.answer)
    }

    @Test fun askToolInterruptsAndResumesWhenApproved() = runBlocking {
        val c = Calls()
        val g = agent(tools(Policy.ASK, c))
        val r = g.run(AgentState("wake me at 6"))
        assertTrue(r is RunResult.Interrupted)
        r as RunResult.Interrupted
        assertEquals("waiting for approval", r.reason)
        assertEquals("tool", r.node)
        assertEquals("set_alarm", r.call.tool)
        assertEquals(0, c.ran)                         // nothing ran before the answer
        assertNull(r.state.answer)

        val done = g.resume(r, approved = true)
        assertTrue(done is RunResult.Done)
        assertEquals(1, c.ran)
        assertEquals("done: alarm 6:00", done.state.answer)
        assertEquals(listOf("plan", "tool", "plan"), done.trace.map { it.node })
    }

    @Test fun askToolDeclinedOnResumeDoesNotRun() = runBlocking {
        val c = Calls()
        val g = agent(tools(Policy.ASK, c))
        val r = g.run(AgentState("wake me at 6")) as RunResult.Interrupted
        val done = g.resume(r, approved = false)
        assertEquals(0, c.ran)
        assertEquals("you said no", done.state.answer)
    }

    @Test fun toolSwitchedToNeverWhileWaitingIsRefusedEvenIfApproved() = runBlocking {
        val c = Calls()
        val reg = tools(Policy.ASK, c)
        val g = agent(reg)
        val r = g.run(AgentState("wake me at 6")) as RunResult.Interrupted
        reg.setPolicy("set_alarm", Policy.NEVER)
        val done = g.resume(r, approved = true)
        assertEquals(0, c.ran)
        assertEquals("not allowed: POLICY_NEVER", done.state.answer)
    }

    @Test fun badCallIsRefusedWithoutAsking() = runBlocking {
        val c = Calls()
        val r = agent(tools(Policy.ASK, c), Call("set_alarm", emptyMap())).run(AgentState("alarm"))
        assertTrue(r is RunResult.Done)                // no interrupt: the call cannot run anyway
        assertEquals("not allowed: BAD_ARGUMENTS", r.state.answer)
        val u = agent(tools(Policy.ALLOW, c), Call("send_money", emptyMap())).run(AgentState("pay"))
        assertEquals("not allowed: UNKNOWN_TOOL", u.state.answer)
        assertEquals(0, c.ran)
    }

    private fun copiedTools(calls: Calls): ToolRegistry = ToolRegistry().apply {
        register(Tool("send_sms", "Draft an SMS", listOf(Param("contact", required = true, type = ai.anulm.sdk.ArgType.Copied()),
            Param("text", type = ai.anulm.sdk.ArgType.Copied(fromResults = true))), Policy.ALLOW)) { args ->
            calls.ran++; ToolResult.ok("sms to ${args["contact"]}")
        }
        register(Tool("calculator", "Sum", listOf(Param("expr", required = true, type = ai.anulm.sdk.ArgType.Copied())), Policy.ALLOW)) {
            calls.ran++; ToolResult.ok("27000")
        }
    }

    @Test fun aCallTheToolGrammarRefusesNeverRuns() = runBlocking {
        // A planner decoded without the grammar (or a buggy one) invents a contact: refused before any gate.
        val c = Calls()
        val r = agent(copiedTools(c), Call("send_sms", mapOf("contact" to "boss"))).run(AgentState("text mummy I am late"))
        assertEquals("not allowed: NOT_IN_GRAMMAR", r.state.answer)
        assertEquals(0, c.ran)
        val ok = agent(copiedTools(c), Call("send_sms", mapOf("contact" to "mummy", "text" to "I am late"))).run(AgentState("text mummy I am late"))
        assertEquals("done: sms to mummy", ok.state.answer)
        assertEquals(1, c.ran)
        // NEVER keeps its own reason: the grammar checks the form, the gate the policy
        val reg = copiedTools(c).apply { setPolicy("send_sms", Policy.NEVER) }
        assertEquals("not allowed: POLICY_NEVER",
            agent(reg, Call("send_sms", mapOf("contact" to "mummy"))).run(AgentState("text mummy")).state.answer)
    }

    @Test fun aValueMayComeFromAnEarlierToolsResult() = runBlocking {
        val c = Calls()
        val msg = "18 x 1500 and send the answer to mummy"
        val plan = listOf(Call("calculator", mapOf("expr" to "18 x 1500")), Call("send_sms", mapOf("contact" to "mummy", "text" to "27000")))
        val g = AgentGraph.build(planner = { s -> if (s.done.size < plan.size) PlanStep.Use(plan[s.done.size]) else PlanStep.Answer("ok") },
            tools = copiedTools(c))
        val r = g.run(AgentState(msg))
        assertEquals(listOf(true, true), r.state.done.map { it.second is Outcome.Ran })
        // the same number before the sum ran is invented
        val early = AgentGraph.build(planner = { s -> if (s.done.isEmpty()) PlanStep.Use(plan[1]) else PlanStep.Answer("x") },
            tools = copiedTools(c)).run(AgentState(msg))
        assertEquals(Outcome.Reason.NOT_IN_GRAMMAR, (early.state.done.single().second as Outcome.Refused).reason)
        // checkGrammar = false: the registry's own checks only
        val off = AgentGraph.build(planner = { s -> if (s.done.isEmpty()) PlanStep.Use(plan[1]) else PlanStep.Answer("x") },
            tools = copiedTools(c), checkGrammar = false).run(AgentState(msg))
        assertTrue(off.state.done.single().second is Outcome.Ran)
    }

    @Test fun plannerThatNeverAnswersHitsStepLimit() = runBlocking {
        val c = Calls()
        val g = AgentGraph.build(planner = { PlanStep.Use(Call("set_alarm", mapOf("time" to "6:00"))) },
            tools = tools(Policy.ALLOW, c), maxSteps = 6)
        val r = g.run(AgentState("loop"))
        assertTrue(r is RunResult.StepLimit)
        assertEquals(3, c.ran)                         // plan, tool, plan, tool, plan, tool
        assertFalse(r.state.answer != null)
    }

    @Test fun stepLimitCountsAcrossInterruptAndResume() = runBlocking {
        val c = Calls()
        val g = AgentGraph.build(planner = { PlanStep.Use(Call("set_alarm", mapOf("time" to "6:00"))) },
            tools = tools(Policy.ASK, c), maxSteps = 4)
        var r: RunResult<AgentState> = g.run(AgentState("loop"))
        var approvals = 0
        while (r is RunResult.Interrupted) { approvals++; r = g.resume(r, approved = true) }
        assertTrue(r is RunResult.StepLimit)
        assertEquals(2, approvals)                     // plan, tool(ask), plan, tool(ask) = 4 steps
        assertEquals(2, c.ran)
    }
}
