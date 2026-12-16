package ai.anulm.sdk

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The gates hold in code: a NEVER tool's handler never runs, an ASK tool's only after a yes. */
class ToolRegistryTest {
    private var ran = 0
    private fun registry() = ToolRegistry().apply {
        register(Tool("set_alarm", "Set an alarm", listOf(Param("time", required = true)), Policy.ASK)) { ran++; ToolResult.ok("set ${it["time"]}") }
        register(Tool("flashlight", "Torch on or off", listOf(Param("on")), Policy.ALLOW)) { ran++; ToolResult.ok("ok") }
        register(Tool("send_sms", "Send a message", listOf(Param("to", required = true), Param("text")), Policy.NEVER)) { ran++; ToolResult.ok("sent") }
        register(Tool("crash", "Throws", defaultPolicy = Policy.ALLOW)) { ran++; error("boom") }
    }

    @Test fun allowRuns() = runBlocking {
        val o = registry().invoke(Call("flashlight", mapOf("on" to "1"))) { error("must not ask") }
        assertTrue(o is Outcome.Ran); assertEquals(1, ran)
    }

    @Test fun askRunsOnlyAfterYes() = runBlocking {
        val r = registry()
        val call = Call("set_alarm", mapOf("time" to "6:00"))
        assertTrue(r.invoke(call) { false } is Outcome.Declined)
        assertTrue(r.invoke(call) { throw IllegalStateException("dialog gone") } is Outcome.Declined)
        assertEquals(0, ran)
        var asked: Call? = null
        val o = r.invoke(call) { asked = it; true }
        assertEquals(call, asked); assertEquals(ToolResult.ok("set 6:00"), (o as Outcome.Ran).result); assertEquals(1, ran)
    }

    @Test fun neverNeverRuns() = runBlocking {
        val r = registry()
        val o = r.invoke(Call("send_sms", mapOf("to" to "Ravi"))) { true }
        assertEquals(Outcome.Reason.POLICY_NEVER, (o as Outcome.Refused).reason); assertEquals(0, ran)
    }

    @Test fun thePersonsChoiceWins() = runBlocking {
        val r = registry()
        r.setPolicy("flashlight", Policy.NEVER)
        assertTrue(r.invoke(Call("flashlight")) { true } is Outcome.Refused)
        r.setPolicy("send_sms", Policy.ALLOW)
        assertTrue(r.invoke(Call("send_sms", mapOf("to" to "Ravi"))) { false } is Outcome.Ran)
        assertEquals(Policy.NEVER, r.policy("no_such_tool"))
    }

    @Test fun unknownToolsAndBadArgumentsAreRefusedFirst() = runBlocking {
        val r = registry()
        assertEquals(Outcome.Reason.UNKNOWN_TOOL, (r.invoke(Call("format_phone")) { true } as Outcome.Refused).reason)
        assertEquals(Outcome.Reason.BAD_ARGUMENTS, (r.invoke(Call("set_alarm")) { true } as Outcome.Refused).reason)
        assertEquals(Outcome.Reason.BAD_ARGUMENTS, (r.invoke(Call("flashlight", mapOf("on" to "1", "pin" to "1234"))) { true } as Outcome.Refused).reason)
        assertEquals(0, ran)
    }

    @Test fun aFailingHandlerIsReported() = runBlocking {
        val o = registry().invoke(Call("crash")) { true }
        assertEquals(Outcome.Reason.HANDLER_FAILED, (o as Outcome.Refused).reason); assertEquals("boom", o.detail)
    }

    @Test fun namesAreChecked() {
        assertTrue(runCatching { Tool("Set Alarm", "x") }.isFailure)
        assertTrue(runCatching { registry().register(Tool("flashlight", "again")) { ToolResult.ok("") } }.isFailure)
    }
}
