package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The SDK's token grammar built from the app's tools (ToolCall.grammar) says the same as the app's byte grammar
 * (ToolCall.state) on every prefix of many calls, good and bad, with and without tool results. The one intended
 * difference: the SDK refuses ", " when the tool has no key left (no call can continue it; the byte grammar
 * found out one byte later). Tools the person turned off cannot be named.
 */
class ToolCallGrammarTest {
    private val cases: List<Triple<String, String, List<String>>> = listOf(
        Triple("18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो अभी",
            " send_sms {\"contact\": \"पत्नी\", \"text\": \"27000\"}", listOf("27000")),
        Triple("18 गुणा 1500 कितना होता है, और फिर इसका जवाब पत्नी को मैसेज कर दो अभी", " done", listOf("27000")),
        Triple("text 7043201718: the train is late by an hour", " send_sms {\"number\": \"7043201718\", \"text\": \"the train is late by an hour\"}", emptyList()),
        Triple("kal subah 6 baje ka alarm lagao", " set_alarm {\"time\": \"6 baje\", \"date\": \"kal\"}", emptyList()),
        Triple("kal subah 6 baje ka alarm lagao", " set_alarm {\"time\": \"7 baje\"}", emptyList()),
        Triple("kal subah 6 baje ka alarm lagao", " set_alarm {\"time\": \"6 baj\"}", emptyList()),
        Triple("torch on karo", " flashlight {\"state\": \"chalu\"}", emptyList()),
        Triple("आवाज़ थोड़ी कम करो", " volume {\"direction\": \"कम\"}", emptyList()),
        Triple("what is the time", " datetime", emptyList()),
        Triple("what is the time", " datetime {", emptyList()),
        Triple("save it?", " add_note", emptyList()),
        Triple("save it?", " add_note {\"text\": \"\"}", emptyList()),
        Triple("remind me to water the plants at 12:00", " set_reminder {\"text\": \"water the plants\", \"time\": \"12:00\"}", emptyList()),
        Triple("remind me to water the plants at 12:00", " set_reminder {\"text\": \"water the plants\", \"text\": \"x\"}", emptyList()),
        Triple("email ravi@example.com about the 'school trip' tomorrow", " send_email {\"address\": \"ravi@example.com\", \"subject\": \"school trip\"}", emptyList()),
        Triple("call mummy", " call {\"contact\": \"mummy\"}", emptyList()),
        Triple("call mummy", " call {\"name\": \"mummy\"}", emptyList()),
        Triple("call mummy", "call {\"contact\": \"mummy\"}", emptyList()),
        Triple("who is the prime minister", " answer", emptyList()),
        Triple("book a cab to the airport", " unsupported", emptyList()),
        Triple("book a cab to the airport", " set_timer {\"duration\": \"cab\"}", emptyList()),
        // no control character or backslash in a value, copied or free (logs/toolcall_format, 2026-12-17)
        Triple("note C:\\temp\\list please", " add_note {\"text\": \"C:\\temp\"}", emptyList()),
        Triple("note C:\\temp\\list please", " add_note {\"text\": \"please\"}", emptyList()),
        Triple("note this\nand that", " add_note {\"text\": \"this\nand\"}", emptyList()),
        Triple("torch on karo", " flashlight {\"state\": \"on\\n\"}", emptyList()),
        Triple("torch on karo", " flashlight {\"state\": \"on\nkaro\"}", emptyList()),
    )

    @Test fun sdkGrammarAgreesWithTheAppsOnEveryPrefix() {
        var compared = 0
        for ((msg, call, results) in cases) {
            for (rs in listOf(emptyList(), results).distinct()) {
                val g = ToolCall.grammar(rs.isNotEmpty())
                val ctx = ai.anulm.sdk.decode.ToolCallGrammar.Context(msg, rs)
                val b = call.toByteArray()
                for (n in 0..b.size) {
                    val p = b.copyOfRange(0, n)
                    val app = ToolCall.state(p, msg.toByteArray(), rs.map { it.toByteArray() })
                    val sdk = g.state(p, ctx)
                    val s = String(p, Charsets.UTF_8)
                    // a cut inside a multi-byte letter: the byte grammar compares bytes, so does the SDK's
                    if (app == "open" && sdk == "bad" && (s.endsWith(",") || s.endsWith(", "))) continue
                    assertEquals("'$s' ($msg, results $rs)", app, sdk)
                    compared++
                }
            }
        }
        assertTrue("compared $compared", compared > 600)
    }

    @Test fun parseGivesTheSameSpansAsTheApp() {
        val (msg, call, rs) = cases[0]
        val c = ToolCall.grammar(true).parse(call, ai.anulm.sdk.decode.ToolCallGrammar.Context(msg, rs))!!
        assertEquals(ToolCall.parse(call)!!.first, c.tool)
        assertEquals(ToolCall.parse(call)!!.second, c.args)
    }

    @Test fun toolsTurnedOffCannotBeNamed() {
        val g = ToolCall.grammar(false, off = setOf("call", "send_sms"))
        val ctx = ai.anulm.sdk.decode.ToolCallGrammar.Context("call mummy")
        assertEquals("bad", g.state(" call".toByteArray(), ctx))
        assertEquals("bad", g.state(" send_sms".toByteArray(), ctx))
        assertEquals("done", g.state(" calculator".toByteArray(), ctx))     // "cal..." still open for the calculator
        assertEquals("open", g.state(" cal".toByteArray(), ctx))
        assertFalse(ToolCall.registry(setOf("call")).policy("call") != ai.anulm.sdk.Policy.NEVER)
    }
}
