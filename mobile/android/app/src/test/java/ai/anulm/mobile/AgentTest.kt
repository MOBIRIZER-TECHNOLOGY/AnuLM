package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The Kotlin planner against agent.py's golden plans, with the model labels the PC recorded. */
class AgentTest {
    private val assets = File("src/main/assets")
    private val kb = Knowledge(File(assets, "knowledge.json").readText())

    @Test fun goldenPlans() {
        val r = AgentCheck.run(File(assets, "agent_golden.jsonl").readText(), { kb.plan(it).mode }, { Calc.solve(it) })
        assertTrue("${r.total - r.ok} of ${r.total} plans differ from agent.py:\n" + r.misses.joinToString("\n"), r.ok == r.total)
    }

    @Test fun neverActsOnASafetyQuestion() {
        // A question the pack answers with a checked card must not become a call or a message,
        // whatever label the model would give it.
        val a = Agent({ "email_sendemail" }, { kb.plan(it).mode }, { Calc.solve(it) })
        for (q in listOf("Someone is asking for my OTP on a call, what should I do?",
                         "Should I call the number in an SMS that says my account is blocked?"))
            assertEquals(q, "answer", a.plan(q).single().kind)
    }

    @Test fun spokenNumbersBecomeDigits() {
        val cases = mapOf(
            "Set an alarm for six thirty tomorrow morning" to "Set an alarm for 6:30 tomorrow morning",
            "Remind me at eight p m to lock the shop" to "Remind me at 8 pm to lock the shop",
            "call nine eight seven six five four three two one zero" to "call 9876543210",
            "call double nine eight seven six five four three two one" to "call 9987654321",
            "What is fifteen percent of two thousand four hundred" to "What is 15  % of 2400",
            "wake me at seven forty five" to "wake me at 7:45",
            "मुझे साढ़े छह बजे उठा दो" to "मुझे 6:30 बजे उठा दो",
            "नौ आठ सात छह पांच चार तीन दो एक शून्य पर कॉल करो" to "9876543210 पर कॉल करो",
            "Which one is safer?" to "Which 1 is safer?",
            "call 9876543210" to "call 9876543210")
        for ((q, want) in cases) assertEquals(q, want, Spoken.spoken(q))
    }

    @Test fun neverDialsOrDraftsAboutSecrets() {
        // Whatever label the model gives, talk of a call or message about an OTP/PIN is not a command.
        val a = Agent({ "email_sendemail" }, { kb.plan(it).mode }, { Calc.solve(it) })
        for (q in listOf("Someone on a call is asking for my OTP", "Text 9876543210 my OTP is 4567", "Email the bank my OTP",
                         "I got a message from 9876543210 asking for my PIN", "कोई कॉल पर मेरा ओटीपी माँग रहा है",
                         "9876543210 से कॉल आया था"))
            assertTrue(q, a.plan(q).none { it.tool == "call" || it.tool == "send_sms" || it.tool == "send_email" })
    }

    @Test fun handOffIntentsNeverPlaceACall() {
        val s = Agent.Step("tool", "call 9876543210", "rule", "call", mapOf("number" to "9876543210"))
        assertTrue(Tools.HANDOFF.contains("call") && Tools.HANDOFF.contains("send_sms"))
        assertEquals("9876543210", Agent.findNumber("Call +91 98765 43210"))
    }

    @Test fun reminderTimes() {
        val now = java.util.Calendar.getInstance().apply { set(2026, 11, 10, 14, 0, 0); set(java.util.Calendar.MILLISECOND, 0) }
        fun at(t: Agent.Time) = java.util.Calendar.getInstance().apply { timeInMillis = Tools.reminderMillis(t, now) }
            .let { "%d %02d:%02d".format(it.get(java.util.Calendar.DAY_OF_MONTH), it.get(java.util.Calendar.HOUR_OF_DAY), it.get(java.util.Calendar.MINUTE)) }
        assertEquals("10 17:00", at(Agent.Time(17, 0, 0)))      // later today
        assertEquals("11 09:30", at(Agent.Time(9, 30, 0)))      // already past: tomorrow
        assertEquals("11 16:00", at(Agent.Time(16, 0, 1)))      // "tomorrow at 4 pm"
        assertEquals("11 09:00", at(Agent.Time(null, 0, 1)))    // "tomorrow", no time
    }

    @Test fun times() {
        assertEquals(Agent.Time(18, 30, 0), Agent.findTime("remind me at 6:30 pm"))
        assertEquals(Agent.Time(21, 0, 0), Agent.findTime("रात ९ बजे"))
        assertEquals(Agent.Time(7, 0, 1), Agent.findTime("कल सुबह 7 बजे"))
        assertEquals(null, Agent.findTime("set a timer for 10 minutes"))
        assertEquals(600, Agent.findSeconds("set a timer for 10 minutes"))
    }
}
