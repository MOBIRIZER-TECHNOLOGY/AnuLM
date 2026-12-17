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

    @Test fun aStepOutsideTheGrammarIsNotACall() {       // as test_multistep_loop.py (logs/toolcall_format)
        for (bad in listOf("send_sms {\"contact\": \"माँ\", \"text\": \"27000\"}", "send_sms {\"contact\": \"27000\"}",
                           "send_sms {\"contact\": \"पत्नी\", \"text\": \"270")) {
            val out = MultiStep.runLoop(sum, Scripted(listOf("calculator", bad, "done"))::decode)
            assertFalse(bad, out.ok)
            assertTrue(out.why, out.why.contains("not a tool call"))
            assertEquals(listOf("calculator"), out.steps.map { it.tool })
        }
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

    @Test fun chooseKeepsThePhonePlanForPlainTwoActionCommandsWhenTheLoopDiffers() {
        val phone = listOf(tool("volume"), tool("set_alarm"))
        var asked = false
        val got = MultiStep.choose("q", phone) {
            asked = true
            MultiStep.Loop(true, listOf(ls("volume", mapOf("direction" to "down")), ls("set_timer", mapOf("duration" to "5 minutes"))), "")
        }
        assertEquals("phone" to phone, got)
        assertTrue(asked)
    }

    // ---- the phone route: the loop's plan when its tools are exactly the phone's (v6_miss_analysis.md)

    private fun ls(t: String, spans: Map<String, String>, uses: Int? = null) =
        MultiStep.LoopStep(t, spans, MultiStep.stepResult(t, spans, "x") ?: "r", uses)
    private val phoneCallRemind = listOf(tool("call"), tool("set_reminder"))
    private val loopCallRemind = listOf(ls("call", mapOf("contact" to "the landlord")),
                                        ls("set_reminder", mapOf("text" to "pay the bill", "time" to "5:30")))
    private fun ok(steps: List<MultiStep.LoopStep>) = MultiStep.Loop(true, steps, "")

    @Test fun chooseTakesTheLoopPlanOnThePhoneRouteWhenTheToolsAreTheSame() {
        assertEquals("phone", MultiStep.mixedRoute(phoneCallRemind))
        val (which, steps) = MultiStep.choose("q", phoneCallRemind) { ok(loopCallRemind) }
        assertEquals("loop", which)
        assertEquals(listOf("call", "set_reminder"), steps.map { it.tool })
        assertEquals("the landlord", steps[0].args["contact"])
        assertEquals("pay the bill", steps[1].args["text"])
    }

    @Test fun chooseKeepsThePhonePlanWhenTheLoopToolsDifferInAnyWay() {
        for (steps in listOf(loopCallRemind.reversed(),
                             listOf(loopCallRemind[0], ls("add_note", mapOf("text" to "pay the bill"))),
                             loopCallRemind + ls("volume", mapOf("direction" to "up")),
                             loopCallRemind.take(1)))
            assertEquals("phone" to phoneCallRemind, MultiStep.choose("q", phoneCallRemind) { ok(steps) })
    }

    @Test fun chooseKeepsThePhonePlanWhenTheSameToolsLoopDidNotFinish() {
        for (loop in listOf(MultiStep.Loop(false, loopCallRemind.take(1), "step 2 cannot run: set_reminder"),
                            MultiStep.Loop(false, loopCallRemind, "no done after 3 steps")))
            assertEquals("phone" to phoneCallRemind, MultiStep.choose("q", phoneCallRemind) { loop })
    }

    @Test fun chooseKeepsThePhonePlanWhenASameToolsLoopStepIsEmpty() {
        for (bad in listOf(listOf(ls("call", emptyMap()), loopCallRemind[1]),
                           listOf(ls("call", mapOf("contact" to " ")), loopCallRemind[1]),
                           listOf(loopCallRemind[0], ls("set_reminder", mapOf("time" to "5:30")))))
            assertEquals("phone" to phoneCallRemind, MultiStep.choose("q", phoneCallRemind) { ok(bad) })
        val note = listOf(tool("flashlight"), tool("add_note"))
        for ((text, which) in listOf("" to "phone", "buy milk" to "loop"))
            assertEquals(which, MultiStep.choose("q", note) {
                ok(listOf(ls("flashlight", mapOf("state" to "on")), ls("add_note", mapOf("text" to text))))
            }.first)
        val sms = listOf(tool("send_sms"), tool("volume"))
        for ((spans, which) in listOf(mapOf("text" to "on my way") to "phone",
                                      mapOf("contact" to "Sunita", "text" to "on my way") to "loop",
                                      mapOf("number" to "98765 43210") to "loop"))
            assertEquals(which, MultiStep.choose("q", sms) {
                ok(listOf(ls("send_sms", spans), ls("volume", mapOf("direction" to "down"))))
            }.first)
    }

    @Test fun chooseKeepsThePhonePlanWhenASameToolsLoopStepUsesAResult() {
        val steps = listOf(loopCallRemind[0], ls("set_reminder", mapOf("text" to "dialler opened", "time" to "5:30"), uses = 0))
        assertEquals("phone" to phoneCallRemind, MultiStep.choose("q", phoneCallRemind) { ok(steps) })
    }

    @Test fun chooseTakesTheLoopPlanOnThePhoneRouteWhenOneToolHasTwoObjects() {
        // "call Papa and call Mummy" (P1): the same tool twice with different arguments is a real plan
        val phone = listOf(tool("call"), tool("call"))
        assertEquals("phone", MultiStep.mixedRoute(phone))
        val loop = ok(listOf(ls("call", mapOf("contact" to "Papa")), ls("call", mapOf("contact" to "Mummy"))))
        val (which, steps) = MultiStep.choose("q", phone) { loop }
        assertEquals("loop", which)
        assertEquals(listOf("Papa", "Mummy"), steps.map { it.args["contact"] })
    }

    @Test fun chooseKeepsThePhonePlanWhenTheLoopRepeatsAStepExactly() {
        val phone = listOf(tool("call"), tool("call"))
        val loop = ok(listOf(ls("call", mapOf("contact" to "Papa")), ls("call", mapOf("contact" to "papa "))))
        assertEquals("phone" to phone, MultiStep.choose("q", phone) { loop })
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
        // the same tool with the same arguments, in any case or spacing, is a repeat too
        val same = ok(listOf(ls("call", mapOf("contact" to "Papa")), ls("call", mapOf("contact" to " papa"))))
        assertEquals("phone" to phone, MultiStep.choose("q", phone) { same })
    }

    @Test fun chooseTakesALoopPlanThatRepeatsAToolWithOtherArguments() {
        val phone = listOf(tool("call"))
        for (steps in listOf(
                listOf(ls("set_alarm", mapOf("time" to "6 am")), ls("set_alarm", mapOf("time" to "7 am"))),
                listOf(ls("call", mapOf("contact" to "mummy")), ls("call", mapOf("contact" to "papa"))),
                listOf(ls("set_timer", mapOf("duration" to "10 minutes")), ls("volume", mapOf("direction" to "up")),
                       ls("set_timer", mapOf("duration" to "25 minutes"))))) {
            val (which, got) = MultiStep.choose("q", phone) { ok(steps) }
            assertEquals("loop", which)
            assertEquals(steps.map { it.tool }, got.map { it.tool })
        }
    }

    // ---- conditionals (P5): nothing runs, and the loop is not asked

    @Test fun chooseNeverAsksTheLoopAboutAConditional() {
        var asked = 0
        val loop = { asked++; ok(listOf(ls("set_reminder", mapOf("text" to "take an umbrella")), ls("flashlight", mapOf("state" to "on")))) }
        val q = "if it rains, remind me to take an umbrella"
        val cond = listOf(Agent.Step("unsupported", q, "conditional"))
        assertEquals("phone" to cond, MultiStep.choose(q, cond, loop))
        val q2 = "agar Ravi ka call aaye to bolna main busy hoon"
        val ans = listOf(Agent.Step("answer", q2, "model"))
        assertEquals("phone" to ans, MultiStep.choose(q2, ans, loop))
        assertEquals(0, asked)
    }

    // ---- the calculator's value from its own part of the message (P7)

    @Test fun theSumIsComputedFromTheCalculatorStepsOwnPart() {
        val msg = "what is 12 times 8 and text it to Ravi, then what is 20% of 500"
        assertEquals("96", MultiStep.stepResult("calculator", emptyMap(), msg))
        assertEquals("100", MultiStep.stepResult("calculator", emptyMap(), msg, k = 1))
        val out = MultiStep.runLoop(msg, Scripted(listOf("calculator", "send_sms {\"contact\": \"Ravi\", \"text\": \"96\"}", "calculator", "done"))::decode)
        assertEquals(listOf("96", "sms draft opened", "100"), out.steps.map { it.result })
        assertEquals(0, out.steps[1].uses)
        assertEquals("12", MultiStep.stepResult("calculator", emptyMap(), "what is the sum of 5 and 7"))
    }

    @Test fun anAgentWithoutAMultiStepModelPlansAsBefore() {
        val a = Agent({ "general_quirky" }, null, { Calc.solve(it) })
        assertEquals(a.phonePlan(two), a.plan(two))
    }

    @Test fun chooseKeepsOneNoteWhenTheLoopSplitsAList() {   // phone model_tools m10
        val phone = listOf(tool("add_note"))
        val (which, _) = MultiStep.choose("q", phone) { ok(listOf(ls("add_note", mapOf("text" to "names with A")), ls("add_note", mapOf("text" to "a list")))) }
        assertEquals("phone", which)
    }
}
