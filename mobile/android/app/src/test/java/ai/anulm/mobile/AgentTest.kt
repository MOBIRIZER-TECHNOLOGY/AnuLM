package ai.anulm.mobile

import ai.anulm.sdk.Vision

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
            "call 9876543210" to "call 9876543210",
            "दोपहर दो बजे का अलार्म लगा दो" to "दोपहर 2 बजे का अलार्म लगा दो",
            "wake me at quarter to nine" to "wake me at 8:45",
            "alarm at noon" to "alarm at 12 pm",
            "three hundred and thirty p. m." to "3:30 pm",
            "दो पी.एम. का अलार्म" to "2 pm का अलार्म",
            "saade 6 baje" to "6:30 baje")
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
        // A length of time alone is read as "from now" (alarms and reminders); timers use findSeconds.
        assertEquals(Agent.Time(null, 0, 0, 600), Agent.findTime("set a timer for 10 minutes"))
        assertEquals(600, Agent.findSeconds("set a timer for 10 minutes"))
    }

    @Test fun durationsWithHalf() {
        // agent.py find_seconds (tests/test_agent_durations.py): "one and a half hours" was read as 1800 s
        val cases = mapOf("one and a half hours" to 5400, "one and a half hour" to 5400, "two and a half hours" to 9000,
            "1 and a half hours" to 5400, "an hour and a half" to 5400, "one and a half minutes" to 90,
            "1.5 hours" to 5400, "1 hour 30 minutes" to 5400, "half an hour" to 1800, "an hour" to 3600,
            "10 minutes" to 600, "डेढ़ घंटे" to 5400, "ढाई घंटे" to 9000, "dedh ghante" to 5400, "aadhe ghante" to 1800,
            "set a timer for one and a half hours" to 5400)
        for ((text, sec) in cases) assertEquals(text, sec, Agent.findSeconds(Spoken.spoken(text)))
    }

    @Test fun timesFromSpeech() {
        val cases = mapOf(
            "kal subah 6 baje" to Agent.Time(6, 0, 1),
            "shaam 7 baje" to Agent.Time(19, 0, 0),
            "रात 12 बजे" to Agent.Time(0, 0, 0),
            "रात 2 बजे" to Agent.Time(2, 0, 0),
            "in two hours" to Agent.Time(null, 0, 0, 7200),
            "अभी से दो घंटे" to Agent.Time(null, 0, 0, 7200),
            "डेढ़ घंटे बाद" to Agent.Time(null, 0, 0, 5400),
            "पांच मिनट पहले" to null)
        for ((q, want) in cases) assertEquals(q, want, Agent.findTime(Spoken.spoken(q)))
    }

    @Test fun speechGate() {
        val r = java.util.Random(1)
        val silence = FloatArray(48000)
        val hiss = FloatArray(48000) { (r.nextGaussian() * 0.05).toFloat() }
        // "Speech": 200 ms bursts of a 200 Hz tone with 100 ms gaps, over a faint hiss.
        fun talk(seconds: Int, pauseEvery: Int = 0) = FloatArray(16000 * seconds) { i ->
            val t = i / 16000.0
            val inPause = pauseEvery > 0 && (t % pauseEvery) > pauseEvery - 0.6
            val on = !inPause && (i / 1600) % 3 != 2
            ((if (on) 0.3 * kotlin.math.sin(2 * Math.PI * 200 * t) else 0.0) + r.nextGaussian() * 0.001).toFloat()
        }
        assertEquals(false, SpeechGate.hasSpeech(silence))
        assertEquals(false, SpeechGate.hasSpeech(hiss))
        assertEquals(true, SpeechGate.hasSpeech(talk(3)))
        assertEquals(1, SpeechGate.split(talk(12)).size)
        val long = talk(40, pauseEvery = 11)            // pauses end at 11 s, 22 s, 33 s
        val pieces = SpeechGate.split(long)
        assertEquals(long.size, pieces.sumOf { it.last - it.first + 1 })
        for (p in pieces) assert(p.last - p.first + 1 <= 15 * 16000) { "piece too long: $p" }
        for (p in pieces.dropLast(1)) {                 // each cut falls in a pause
            val t = (p.last + 1) / 16000.0
            assert(t % 11 > 10.3 || t % 11 < 0.1) { "cut at $t s is not in a pause" }
        }
    }

    @Test fun photoSampleSize() {
        assertEquals(1, Vision.sampleSize(640, 480))        // demo-sized photos are decoded whole
        assertEquals(1, Vision.sampleSize(1200, 800))
        assertEquals(4, Vision.sampleSize(4000, 3000))      // 12 MP -> 1000 x 750
        assertEquals(8, Vision.sampleSize(8160, 6120))      // 50 MP -> 1020 x 765
        assertEquals(1, Vision.sampleSize(300, 200))
    }

    @Test fun toolCallGrammar() {
        val m = "aadhe ghante ka timer laga do".toByteArray()
        fun st(g: String) = ToolCall.state(g.toByteArray(), m)
        assertEquals("open", st(" set_ti"))
        assertEquals("open", st(" set_timer {\"duration\": \"aadhe gh"))
        assertEquals("bad", st(" set_timer {\"duration\": \"one hour"))       // not in the message
        assertEquals("done", st(" set_timer {\"duration\": \"aadhe ghante\"}"))
        assertEquals("bad", st(" delete_files"))
        assertEquals("done", st(" answer"))
        val h = "सुनीता को फोन लगाओ".toByteArray()
        assertEquals("bad", ToolCall.state(" call {\"contact\": \"ुनीता\"}".toByteArray(), h))   // not a whole word
        val (tool, spans) = ToolCall.parse("set_timer {\"duration\": \"aadhe ghante\"}")!!
        assertEquals(1800, ToolCall.args(tool, spans, "aadhe ghante ka timer laga do")["seconds"])
    }
}
