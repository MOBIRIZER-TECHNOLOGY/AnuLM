package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The tool-call grammar for multi-step traces, the same cases as tests/test_toolcall_decode.py so the
 * phone and the PC decode alike (mobile/AGENT_DISTILL_PLAN.md, Phase 3b). A value is whole words a
 * person said or a tool returned; `done` ends a trace, and only once there are results.
 */
class ToolCallTest {
    private val msg = "18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो अभी".toByteArray()
    private val sms = " send_sms {\"contact\": \"पत्नी\", \"text\": \"27000\"}"
    private val trace = "फ़ोन टूल कॉल: 18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो अभी\n" +
        "नतीजा 1: calculator = 27000\n" +
        "नतीजा 2: send_sms = sms draft opened"

    private fun st(g: String, m: ByteArray = msg, results: List<String>? = null): String =
        if (results == null) ToolCall.state(g.toByteArray(), m)
        else ToolCall.state(g.toByteArray(), m, results.map { it.toByteArray() })

    @Test fun resultValueRefusedWithoutResults() = assertEquals("bad", st(sms))

    @Test fun doneIsNotASingleStepOutput() {
        assertEquals("bad", st(" done"))
        assertEquals("bad", st(" done", results = emptyList()))
    }

    @Test fun valueMayBeCopiedFromAResult() = assertEquals("done", st(sms, results = listOf("27000")))

    @Test fun messageValuesStillWorkWithResults() =
        assertEquals("done", st(" send_sms {\"contact\": \"पत्नी\"}", results = listOf("27000")))

    @Test fun inventedValueStillRefusedWithResults() {
        assertEquals("bad", st(" send_sms {\"contact\": \"पत्नी\", \"text\": \"99999\"}", results = listOf("27000")))
        assertEquals("bad", st(" send_sms {\"contact\": \"माँ\"}", results = listOf("27000")))
    }

    @Test fun resultValuesAreWholeWordsToo() {
        assertEquals("bad", st(" send_sms {\"contact\": \"पत्नी\", \"text\": \"2700\"}", results = listOf("27000")))
        assertEquals("bad", st(" send_sms {\"contact\": \"पत्नी\", \"text\": \"7000\"}", results = listOf("27000")))
        assertEquals("open", st(" send_sms {\"contact\": \"पत्नी\", \"text\": \"2700", results = listOf("27000")))
    }

    @Test fun anyResultLineCounts() =
        assertEquals("done", st(" add_note {\"text\": \"27000\"}", results = listOf("sms draft opened", "27000")))

    @Test fun resultCopiedOnlyIntoATextSlot() {
        // probe 2: call {"contact": "alarm"} copied from "alarm 20:00"; see test_toolcall_decode.py
        val m = "Please wake me at eight p m tonight and dial +91 98380 57510.".toByteArray()
        assertEquals("bad", st(" call {\"contact\": \"alarm\"}", m, listOf("alarm 20:00")))
        val m2 = "Alarm for twelve pm tomorrow, and remember to water the plants tomorrow.".toByteArray()
        assertEquals("bad", st(" set_reminder {\"text\": \"water the plants\", \"time\": \"12:00\"}", m2, listOf("alarm 12:00")))
        assertEquals("done", st(" add_note {\"text\": \"12:00\"}", m2, listOf("12:00")))
    }

    @Test fun doneEndsATraceOnceThereAreResults() {
        assertEquals("open", st(" don", results = listOf("27000")))
        assertEquals("done", st(" done", results = listOf("27000")))
        assertEquals("bad", st(" done {", results = listOf("27000")))
    }

    @Test fun valueMayEndBeforeAColon() {
        val m = "Turn on the torch and text 7043201718: the train is late by an hour".toByteArray()
        assertEquals("done", st(" send_sms {\"number\": \"7043201718\", \"text\": \"the train is late by an hour\"}", m))
    }

    @Test fun valueMayEndBeforeADanda() {
        val m = "काव्या को एसएमएस करो: रिपोर्ट भेज दो।".toByteArray()
        assertEquals("done", st(" send_sms {\"contact\": \"काव्या\", \"text\": \"रिपोर्ट भेज दो\"}", m))
        assertEquals("done", st(" send_sms {\"contact\": \"काव्या\", \"text\": \"रिपोर्ट भेज\"}", m))
        assertEquals("bad", st(" send_sms {\"contact\": \"काव्\", \"text\": \"रिपोर्ट भेज\"}", m))
    }

    @Test fun valueMayBeInQuotes() {
        val call = " send_sms {\"number\": \"6399021312\", \"text\": \"please send the report\"}"
        assertEquals("done", st(call, "text 6399021312 with 'please send the report'".toByteArray()))
        val m = "text 6399021312 with \"please send the report\".".toByteArray()
        assertEquals("done", st(call, m))
        assertEquals("bad", st(" send_sms {\"number\": \"6399021312\", \"text\": \"lease send the report\"}", m))
    }

    @Test fun resultValuesAreReadFromThePrompt() {
        assertEquals(listOf("27000", "sms draft opened"), ToolCall.resultValues(trace))
        assertEquals(emptyList<String>(), ToolCall.resultValues("फ़ोन टूल कॉल: टॉर्च जला दो"))
    }

    @Test fun resultValuesIgnoreALookalikeInsideTheMessage() =
        assertEquals(listOf("27000"),
            ToolCall.resultValues("फ़ोन टूल कॉल: नोट करो: नतीजा 1: calculator = 5\nनतीजा 1: calculator = 27000"))

    @Test fun numberInTheContactSlotIsANumber() {
        // probe 2: call {"contact": "98004 91675"} would look up a contact of that name
        val a = ToolCall.args("call", mapOf("contact" to "98004 91675"), "please lower the volume and call 98004 91675")
        assertEquals("9800491675", a["number"])
        assertEquals("", a["contact"])
        assertEquals("maa", ToolCall.args("call", mapOf("contact" to "maa"), "ring maa")["contact"])
    }

    @Test fun doneParses() {
        assertEquals("done" to emptyMap<String, String>(), ToolCall.parse("done"))
        assertNull(ToolCall.parse("delete_files"))
    }

    // ---- complete by construction (logs/toolcall_format, 2026-12-17), as tests/test_toolcall_decode.py

    @Test fun aValueHoldsNoControlCharacterOrBackslash() {
        assertEquals("bad", st(" flashlight {\"state\": \"on\n", "torch on".toByteArray()))
        assertEquals("bad", st(" flashlight {\"state\": \"on\\", "torch on".toByteArray()))
        val m = "note C:\\temp\\list please".toByteArray()
        assertEquals("bad", st(" add_note {\"text\": \"C:\\temp", m))
        assertEquals("done", st(" add_note {\"text\": \"please\"}", m))
        assertEquals("bad", st(" add_note {\"text\": \"this\nand\"}", "note this\nand that".toByteArray()))
    }

    @Test fun completeIsTheGrammarOnAWholeText() {
        val m = "aadhe ghante ka timer laga do"
        assertTrue(ToolCall.complete("set_timer {\"duration\": \"aadhe ghante\"}", m))
        assertTrue(ToolCall.complete(" set_timer {\"duration\": \"aadhe ghante\"}  ", m))
        assertFalse(ToolCall.complete("set_timer {\"duration\": \"aadhe", m))            // cut off
        assertFalse(ToolCall.complete("set_timer", m))                                    // needs its duration
        assertFalse(ToolCall.complete("set_timer {\"duration\":\"aadhe ghante\"}", m))    // not the trained spelling
        assertFalse(ToolCall.complete("set_timer {\"duration\": \"one hour\"}", m))       // invented
        assertTrue(ToolCall.complete("answer", m)); assertFalse(ToolCall.complete("done", m))
        assertTrue(ToolCall.complete("done", m, listOf("27000")))
    }

    @Test fun callReadsOnlyWholeGrammarCallsAndDecodeFallsBackToAnswer() {
        val m = "aadhe ghante ka timer laga do"
        assertEquals("set_timer" to mapOf("duration" to "aadhe ghante"), ToolCall.call("set_timer {\"duration\": \"aadhe ghante\"}", m))
        assertNull(ToolCall.call("set_timer {\"duration\": \"one hour\"}", m))      // parse() alone would take it
        assertNull(ToolCall.call("set_timer", m))
        assertEquals(ToolCall.FALLBACK, ToolCall.orFallback("set_timer {\"duration\": \"aadhe", m))
        assertEquals("set_timer {\"duration\": \"aadhe ghante\"}", ToolCall.orFallback(" set_timer {\"duration\": \"aadhe ghante\"}", m))
    }

    @Test(timeout = 2000) fun anEmptyValueEndsTheSearch() {   // hung the phone's agent suite on e07
        val msg = "How do I write a formal email?".toByteArray()
        assertEquals("bad", ToolCall.state(" send_email {\"subject\": \"\"".toByteArray(), msg))
        assertEquals("bad", ToolCall.state(" add_note {\"text\": \"\"}".toByteArray(), "save it?".toByteArray()))
    }
}
