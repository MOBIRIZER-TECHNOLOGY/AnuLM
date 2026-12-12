package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The multi-step loop (MultiStep.kt), the same cases as tests/test_multistep_loop.py, plus every gold
 * call of the PC's test traces with the result the reference gives it (multistep.py --golden), so
 * the phone builds the same prompts the model was trained and scored on.
 */
class MultiStepTest {
    private val sum = "18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो"
    private val two = "Please turn on the flashlight and set a reminder for 9:15 pm to take my medicine."

    /** A stand-in model: the answers in order; records the prompts it was given. */
    private class Scripted(val answers: List<String>) {
        val seen = mutableListOf<Pair<String, List<String>>>()
        fun decode(question: String, msg: String, results: List<String>): String {
            seen += question to results
            return answers[seen.size - 1]
        }
    }

    // ---- results: the same strings the training traces were built with

    @Test fun resultsAreTheTrainingStrings() {
        assertEquals("torch on", MultiStep.stepResult("flashlight", mapOf("state" to "on"), two))
        assertEquals("alarm 20:00", MultiStep.stepResult("set_alarm", mapOf("time" to "8 pm"), "alarm at 8 pm"))
        assertEquals("timer 600 s", MultiStep.stepResult("set_timer", mapOf("duration" to "10 minutes"), "timer"))
        assertEquals("27000", MultiStep.stepResult("calculator", emptyMap(), sum))
        assertNull(MultiStep.stepResult("set_alarm", emptyMap(), "x"))
        assertEquals("105", MultiStep.stepResult("calculator", emptyMap(), "7 percent of 1500"))
    }

    @Test fun resultsMatchThePcOnEveryTestTraceCall() {
        val bad = mutableListOf<String>()
        var n = 0
        File("src/test/resources/multistep_results.jsonl").forEachLine { line ->
            val o = JSONObject(line)
            val sp = o.getJSONObject("spans")
            val spans = sp.keys().asSequence().associateWith { sp.getString(it) }
            val want = if (o.isNull("result")) null else o.getString("result")
            val got = MultiStep.stepResult(o.getString("tool"), spans, o.getString("msg"))
            n++
            if (got != want && bad.size < 10) bad += "${o.getString("tool")} $spans | ${o.getString("msg")}: PC $want, phone $got"
        }
        assertTrue("no golden rows", n > 500)
        assertTrue("phone and PC results differ:\n" + bad.joinToString("\n"), bad.isEmpty())
    }

    // ---- the loop

    @Test fun theLoopFeedsEachResultBackAndStopsAtDone() {
        val m = Scripted(listOf("calculator", "send_sms {\"contact\": \"पत्नी\", \"text\": \"27000\"}", "done"))
        val out = MultiStep.runLoop(sum, m::decode)
        assertTrue(out.ok)
        assertEquals(listOf("calculator", "send_sms"), out.steps.map { it.tool })
        assertEquals("फ़ोन टूल कॉल: $sum", m.seen[0].first)
        assertTrue(m.seen[1].first.endsWith("\nनतीजा 1: calculator = 27000"))
        assertEquals(listOf("27000"), m.seen[1].second)
        assertTrue(m.seen[2].first.endsWith("\nनतीजा 2: send_sms = sms draft opened"))
    }

    @Test fun aValueCopiedFromAResultUsesThatStep() {
        val m = Scripted(listOf("calculator", "send_sms {\"contact\": \"पत्नी\", \"text\": \"27000\"}", "done"))
        val steps = MultiStep.runLoop(sum, m::decode).steps
        assertNull(steps[0].uses)
        assertEquals(0, steps[1].uses)
    }

    @Test fun theLoopStopsAfterThreeSteps() {
        val m = Scripted(List(5) { "volume {\"direction\": \"down\"}" })
        val out = MultiStep.runLoop("lower the volume", m::decode)
        assertFalse(out.ok)
        assertEquals(3, out.steps.size)
        assertEquals(4, m.seen.size)                     // the 4th call may only say done
        assertEquals("no done after 3 steps", out.why)
    }

    @Test fun aStepThatCannotRunEndsTheLoop() {
        val out = MultiStep.runLoop("wake me tomorrow", Scripted(listOf("set_alarm {\"date\": \"tomorrow\"}", "done"))::decode)
        assertFalse(out.ok)
        assertTrue(out.why.startsWith("step 1"))
    }

    @Test fun answerNonsenseOrDoneFirstIsNotAPlan() {
        for (first in listOf("answer", "unsupported", "not a call", "done"))
            assertFalse(first, MultiStep.runLoop(two, Scripted(listOf(first))::decode).ok)
    }

    // ---- the mixed planner

    private fun tool(t: String, uses: Int? = null) = Agent.Step("tool", "q", "rule", t, uses = uses)

    @Test fun mixedRoute() {
        assertEquals("phone", MultiStep.mixedRoute(listOf(tool("volume"), tool("set_alarm"))))
        assertEquals("model", MultiStep.mixedRoute(listOf(tool("calculator"), tool("add_note", uses = 0))))
        assertEquals("model", MultiStep.mixedRoute(listOf(tool("volume"))))
        assertEquals("model", MultiStep.mixedRoute(listOf(Agent.Step("answer", "q", "model"))))
        assertEquals("model", MultiStep.mixedRoute(listOf(tool("flashlight"), Agent.Step("answer", "q", "model"))))
        assertEquals("model", MultiStep.mixedRoute(listOf(tool("calculator"), tool("add_note"))))
    }

    @Test fun chooseKeepsThePhonePlanForPlainTwoActionCommandsWithoutAskingTheModel() {
        val phone = listOf(tool("volume"), tool("set_alarm"))
        var asked = false
        val got = MultiStep.choose("q", phone) { asked = true; MultiStep.Loop(true, emptyList(), "") }
        assertEquals("phone" to phone, got)
        assertFalse(asked)
    }

    @Test fun chooseTakesALoopPlanOfTwoStepsWithArgumentsAndLinks() {
        val loop = MultiStep.runLoop(sum, Scripted(listOf("calculator", "send_sms {\"contact\": \"पत्नी\", \"text\": \"27000\"}", "done"))::decode)
        val (which, steps) = MultiStep.choose(sum, listOf(tool("set_alarm")), { loop })
        assertEquals("loop", which)
        assertEquals(listOf("calculator", "send_sms"), steps.map { it.tool })
        assertEquals("27000", steps[1].args["text"])
        assertEquals("पत्नी", steps[1].args["contact"])
        assertEquals(0, steps[1].uses)
    }

    @Test fun chooseKeepsThePhonePlanWhenTheLoopHasOneStepOrFails() {
        val phone = listOf(tool("set_alarm"))
        val one = MultiStep.Loop(true, listOf(MultiStep.LoopStep("set_alarm", mapOf("time" to "7 am"), "alarm 07:00")), "")
        val failed = MultiStep.Loop(false, emptyList(), "step 1 is not a tool call: answer")
        assertEquals("phone" to phone, MultiStep.choose("q", phone) { one })
        assertEquals("phone" to phone, MultiStep.choose("q", phone) { failed })
    }

    @Test fun chooseRefusesALoopPlanThatRepeatsATool() {
        val phone = listOf(tool("call"))
        for (tools in listOf(listOf("call", "call"), listOf("set_timer", "volume", "set_timer"))) {
            val loop = MultiStep.Loop(true, tools.map { MultiStep.LoopStep(it, emptyMap(), "r") }, "")
            assertEquals("phone" to phone, MultiStep.choose("q", phone) { loop })
        }
    }

    @Test fun anAgentWithoutAMultiStepModelPlansAsBefore() {
        val a = Agent({ "general_quirky" }, null, { Calc.solve(it) })
        assertEquals(a.phonePlan(two), a.plan(two))
    }
}
