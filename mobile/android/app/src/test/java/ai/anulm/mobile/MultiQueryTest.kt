package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The rules planner on multi-query messages (docs/MULTI_QUERY.md, P3 P4 P5 P8 P10): the same cases as
 *  tests/test_multiquery.py, with no model (every part the rules do not read is an answer). */
class MultiQueryTest {
    private val kb = Knowledge(File("src/main/assets/knowledge.json").readText())
    private val a = Agent({ "general_quirky" }, { kb.plan(it).mode }, { Calc.solve(it) })
    private fun tools(q: String) = a.phonePlan(q).map { it.tool ?: it.kind }

    @Test fun thatAndThisAreNotAReferenceToAResult() {
        val s = a.phonePlan("turn on the torch and save a note that I will come tomorrow")
        assertEquals(listOf("flashlight", "add_note"), s.map { it.tool })
        assertNull(s[1].uses)
        assertTrue((s[1].args["text"] as String).contains("come tomorrow"))
        val t = a.phonePlan("set an alarm for 6 am and take a note this is important")
        assertEquals(listOf("set_alarm", "add_note"), t.map { it.tool })
        assertNull(t[1].uses)
        val r = a.phonePlan("Calculate 25 percent of 1500, then text that to 9876543210")
        assertEquals(listOf("calculator", "send_sms"), r.map { it.tool })
        assertEquals(0, r[1].uses)
    }

    @Test fun hinglishAnswerAndResultReferToTheSum() {
        for (q in listOf("12 times 8 kitna hai aur answer Ravi ko message kar do",
                         "12 times 8 kitna hai, phir result Ravi ko message kar do")) {
            val s = a.phonePlan(q)
            assertEquals(q, listOf("calculator", "send_sms"), s.map { it.tool })
            assertEquals(q, 0, s[1].uses)
        }
        val h = a.phonePlan("15 गुणा 64 कितना होता है और जवाब नोट कर लो")
        assertEquals(listOf("calculator", "add_note"), h.map { it.tool })
        assertEquals(0, h[1].uses)
    }

    @Test fun hinglishGunaIsTimes() {
        assertTrue(Agent.wordsToOps("12 guna 8 kitna hai").contains("12 * 8"))
        assertEquals(listOf("calculator"), tools("12 guna 8 kitna hai"))
    }

    @Test fun conditionalsRunNothing() {
        for (q in listOf("if it rains tomorrow, remind me to take an umbrella",
                         "if my battery goes below 20, turn off the torch",
                         "set an alarm for 6 am if I have a meeting tomorrow",
                         "call dad if he doesn't reply by 8 pm",
                         "अगर 8 बजे तक खाना न आए तो दुकान पर कॉल करो",
                         "अगर कल बारिश हो तो मुझे छाता लेने की याद दिलाना",
                         "agar 7 baje tak na uthun to papa ko call karna",
                         "agar train late ho to mummy ko message kar dena ki main late aaunga")) {
            val s = a.plan(q)
            assertTrue("$q -> $s", s.none { it.kind == "tool" })
            assertEquals(q, 1, s.size)
        }
        val q = "if it rains tomorrow, remind me to take an umbrella"
        assertEquals(listOf(Agent.Step("unsupported", q, "conditional")), a.plan(q))
    }

    @Test fun ifThatIsNotAConditionStillActsOrAnswers() {
        assertEquals(listOf("set_reminder"), tools("remind me at 6 pm to check if the door is locked"))
        assertEquals(listOf("answer"), tools("What should I do if someone faints?"))
        assertTrue(tools("If 1 kg of rice costs 60 rupees, how much do 3 kg cost?") != listOf("unsupported"))
    }

    @Test fun moreJoiningWordsSplitTwoCommands() {
        for (q in listOf("turn on the torch also call mom", "turn on the torch, after that call mom",
                         "turn on the torch and after that call mom", "टॉर्च जलाओ उसके बाद मम्मी को कॉल करो",
                         "torch on karo uske baad mummy ko call karo", "torch on karo aur uske baad mummy ko call karo"))
            assertEquals(q, listOf("flashlight", "call"), tools(q))
    }

    @Test fun aKnowledgeQuestionNextToAnActionIsKept() {
        assertEquals(listOf("answer", "call"), tools("what is UPI and call dad"))
        assertEquals(listOf("answer", "set_timer"), tools("what is the capital of Japan and then set a timer for 10 minutes"))
        assertEquals(listOf("answer", "call"), tools("UPI kya hota hai aur papa ko call karo"))
        assertEquals(listOf("answer", "set_alarm"), tools("यूपीआई क्या है और शाम 7 बजे का अलार्म लगा दो"))
        assertEquals(listOf("call"), tools("papa ko phone lagao aur unse poocho kab aayenge"))
        assertEquals(listOf("answer", "answer"), tools("what is the capital of France and who wrote the national anthem"))   // an answer each (2026-12-15)
        assertEquals(listOf("answer"), tools("How does dengue spread and how can I prevent it?"))
    }

    @Test fun aQuestionForTheMessageIsItsText() {   // phone model_tools m19
        val w = Agent({ "weather_query" }, { kb.plan(it).mode }, { Calc.solve(it) })
        assertEquals(listOf("send_email"), w.phonePlan("माँ को ईमेल करें और पूछें कि मौसम कैसा है").map { it.tool ?: it.kind })
        assertEquals(listOf("send_sms"), w.phonePlan("Ravi ko message karo aur pucho ki kab aayega").map { it.tool ?: it.kind })
        assertEquals(listOf("set_alarm", "flashlight"), w.phonePlan("set an alarm for 6 am and turn on the torch").map { it.tool ?: it.kind })
    }

    @Test fun multiQueryRules20261215() {   // agent.py test_multi_query_rules_2026_12_15
        val w = Agent({ "general_quirky" }, { kb.plan(it).mode }, { Calc.solve(it) })
        fun p(q: String) = w.phonePlan(q).map { it.tool ?: it.kind }
        assertEquals(listOf("datetime", "unsupported"), p("time kya hua hai aur kal mausam kaisa rahega"))
        assertEquals(listOf("set_timer"), p("15 मिनट का काउंटडाउन लगा दो"))
        assertEquals(listOf("set_timer", "set_timer"), p("2 minute aur 7 minute ke timer laga do"))
        assertEquals(listOf("answer", "answer"), p("what is GST and who is the finance minister"))
        assertEquals(listOf("answer"), p("how does malaria spread and how do I stop it"))
        assertEquals(listOf("call"), p("call Sunil and tell him the meeting moved"))
        assertEquals("buy milk", Agent.reminderText("remind me to buy milk next Monday at seven o'clock"))
    }

    @Test fun aLoopWithAContactThatIsNoPersonIsNotTaken() {
        assertTrue(MultiStep.oddContact(listOf(MultiStep.LoopStep("send_sms", mapOf("contact" to "आज की"), "r"))))
        assertTrue(MultiStep.oddContact(listOf(MultiStep.LoopStep("send_sms", mapOf("contact" to "9 times 1500"), "r"))))
        assertFalse(MultiStep.oddContact(listOf(MultiStep.LoopStep("send_sms", mapOf("contact" to "Neha"), "r"))))
    }

    @Test fun multiQueryRulesFreshMisses20261215() {   // agent.py test_multi_query_rules_fresh_misses_2026_12_15
        val w = Agent({ "general_quirky" }, { kb.plan(it).mode }, { Calc.solve(it) })
        fun p(q: String) = w.phonePlan(q).map { it.tool ?: it.kind }
        assertEquals(listOf("flashlight", "set_timer", "volume"), p("torch on karo, 3 minute ka timer lagao aur volume badhao"))
        assertEquals(listOf("send_sms"), p("send a text to 9876543210 saying hi, I am late"))
        assertEquals(listOf("call"), p("Sunil ko call karo aur bolo gaadi tayyar hai"))
        assertEquals(listOf("set_timer", "set_timer"), p("set timers for 2 minutes and 6 minutes"))
        assertEquals(listOf("set_timer"), p("set a timer for one hour and thirty minutes"))
        assertEquals(listOf("add_note"), p("मेरी लिस्ट में नमक और चीनी जोड़ो"))
        assertEquals(listOf("calculator", "add_note"), p("Calculate 18% of 3200 and save it as a note"))
        assertTrue(Agent.conditional("when I get home, call mom") && Agent.conditional("ghar pahunchun to mummy ko call karna"))
        assertFalse(Agent.conditional("when is my alarm"))
    }

    @Test fun reminderNoteAndContactSpans20261217() {   // agent.py: tests/test_multiquery.py test_reminder_note_and_contact_spans_2026_12_17
        fun args(q: String) = a.phonePlan(q).last().args
        assertEquals("submit the form", args("Volume down a bit and set a reminder tonight to submit the form")["text"])
        assertEquals("pay the bill", args("could you set a reminder on Monday to pay the bill")["text"])
        assertEquals("पौधों को पानी देने", args("कृपया शुक्रवार को 4 बजे पौधों को पानी देने की याद दिलाना")["text"])
        assertEquals("किराया देने", args("आज रात दोपहर 4:45 बजे किराया देने की याद दिलाना")["text"])
        assertEquals("दवा लेना", args("कृपया मुझे रात 2 बजे दवा लेना याद दिला देना")["text"])
        assertEquals("दवा लेनी है", args("मुझे याद दिलाना कि दवा लेनी है")["text"])
        assertEquals("दूध लाना है", args("याद दिला देना कि दूध लाना है")["text"])
        assertEquals("I will come tomorrow", args("can you turn the volume up, then save a note that I will come tomorrow")["text"])
        assertEquals("aata", args("anulm aata likh lo")["text"])
        assertEquals("recharge karne", args("anulm mujhe recharge karne ka reminder do subah 4 baje")["text"])
        assertEquals("Joseph", args("send a message to Joseph saying the meeting is at 5")["contact"])
        assertEquals("the landlord", args("send a message to the landlord saying I will be late")["contact"])
        assertEquals("डॉक्टर साहब", args("डॉक्टर साहब को कॉल करो")["contact"])
    }
}
