package ai.anulm.sdk.decode

import ai.anulm.sdk.ArgType
import ai.anulm.sdk.BpeTokenizer
import ai.anulm.sdk.Call
import ai.anulm.sdk.Param
import ai.anulm.sdk.Policy
import ai.anulm.sdk.Tool
import ai.anulm.sdk.ToolRegistry
import ai.anulm.sdk.ToolResult
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.random.Random

/**
 * Constrained decoding for tool calls with a fake vocabulary and a fake model: only registered, callable tools
 * and arguments of the declared type can come out; NEVER tools cannot be written; names split over several
 * tokens work; decoding stops as soon as only the end is allowed.
 */
class ToolCallGrammarTest {
    // ---- a small vocabulary: every single byte, plus multi-byte tokens that cross grammar parts
    private val multi = listOf(" set", "_al", "arm", " set_alarm", " send", "_sms", " call", " calc", "ulator", " flash", "light",
        " {\"", "\": \"", "\"}", "\", \"", "time", "text", "date", "contact", "state", " baje", "6", " on", "on", "off",
        " answer", " done", "ans", "wer", "level", " volume", "direction", "up", "down", "12")
    private val tokens: List<ByteArray> = (0 until 256).map { byteArrayOf(it.toByte()) } + multi.map { it.toByteArray() } + listOf(ByteArray(0))
    private val eos = tokens.size - 1
    private val vocab = TokenVocab(tokens.toTypedArray(), eos)

    private fun registry(sms: Policy = Policy.NEVER) = ToolRegistry().apply {
        register(Tool("set_alarm", "alarm", listOf(Param("time", type = ArgType.Copied()), Param("date", type = ArgType.Copied())))) { ToolResult.ok("") }
        register(Tool("send_sms", "sms", listOf(Param("contact", required = true, type = ArgType.Copied()), Param("text", type = ArgType.Copied(true))), sms)) { ToolResult.ok("") }
        register(Tool("call", "call", listOf(Param("contact", required = true)), Policy.ASK)) { ToolResult.ok("") }
        register(Tool("calculator", "calc", defaultPolicy = Policy.ALLOW)) { ToolResult.ok("") }
        register(Tool("flashlight", "torch", listOf(Param("state", required = true, type = ArgType.OneOf(listOf("on", "off")))), Policy.ALLOW)) { ToolResult.ok("") }
        register(Tool("volume", "vol", listOf(Param("direction", type = ArgType.OneOf(listOf("up", "down"))), Param("level", type = ArgType.Number)), Policy.ALLOW)) { ToolResult.ok("") }
    }
    private fun grammar(reg: ToolRegistry = registry()) = ToolCallGrammar.from(reg, bare = listOf("answer"), argsNeeded = setOf("set_alarm"))
    private val msg = "kal 6 baje alarm lagao aur mummy ko bolo main late hoon"
    private val ctx = ToolCallGrammar.Context(msg)

    /** A model that wants to write [want]: the token that continues it furthest scores highest, others get noise. */
    private inner class Wants(val want: String, val rnd: Random? = null) : ConstrainedDecoding.Model {
        var g = ByteArray(0); var fed = 0; var prefills = 0
        private fun logits(): FloatArray {
            val w = want.toByteArray()
            return FloatArray(tokens.size) { t ->
                val b = tokens[t]
                when {
                    t == eos -> if (g.contentEquals(w)) 50f else -5f
                    b.isNotEmpty() && g.size + b.size <= w.size && (b.indices).all { w[g.size + it] == b[it] } &&
                        (g.indices).all { w[it] == g[it] } -> 10f + b.size
                    else -> rnd?.nextFloat() ?: 0f
                }
            }
        }
        override fun prefill(ids: IntArray): FloatArray { prefills++; return logits() }
        override fun feed(ids: IntArray): FloatArray { fed++; for (i in ids) g += tokens[i]; return logits() }
    }

    private fun decode(want: String, gram: ToolCallGrammar = grammar(), c: ToolCallGrammar.Context = ctx, rnd: Random? = null) =
        ConstrainedDecoding.greedy(Wants(want, rnd), vocab, gram.constraint(vocab, c), intArrayOf(1, 2, 3), 64)

    @Test fun aValidCallComesOutAsTheModelWantsIt() {
        val r = decode(" set_alarm {\"time\": \"6 baje\", \"date\": \"kal\"}")
        assertTrue(r.complete)
        assertEquals(" set_alarm {\"time\": \"6 baje\", \"date\": \"kal\"}", r.text)
        assertEquals(Call("set_alarm", mapOf("time" to "6 baje", "date" to "kal")), grammar().parse(r.text, ctx))
        assertEquals("done", r.stoppedBy)                       // after "}" only the end is allowed: no extra model step
        assertTrue(r.modelSteps < r.ids.size)                    // forced tokens are fed with the next one
    }

    @Test fun acceptsChecksACallFromAnyPlanner() {
        val g = grammar(registry(sms = Policy.ALLOW))
        assertEquals(" set_alarm {\"time\": \"6 baje\"}", g.render(Call("set_alarm", mapOf("time" to "6 baje"))))
        assertTrue(g.accepts(Call("set_alarm", mapOf("time" to "6 baje", "date" to "kal")), ctx))
        assertFalse(g.accepts(Call("set_alarm", mapOf("time" to "7 baje")), ctx))               // not in the message
        assertFalse(g.accepts(Call("set_alarm", mapOf("hour" to "6")), ctx))                    // not its key
        assertFalse(g.accepts(Call("set_alarm"), ctx))                                          // needs an argument
        assertFalse(g.accepts(Call("flashlight", mapOf("state" to "chalu")), ctx))              // not one of on/off
        assertFalse(g.accepts(Call("volume", mapOf("level" to "loud")), ctx))                   // not a number
        assertTrue(g.accepts(Call("volume", mapOf("level" to "12")), ctx))
        assertFalse(g.accepts(Call("call", mapOf("contact" to "say \"hi\"")), ctx))             // a quote: no text says it
        assertNull(g.render(Call("call", mapOf("contact" to "say \"hi\""))))
        assertFalse(g.accepts(Call("format_phone"), ctx))
        assertTrue(g.accepts(Call("send_sms", mapOf("contact" to "mummy", "text" to "27000")), ToolCallGrammar.Context(msg, listOf("27000"))))
        assertFalse(g.accepts(Call("send_sms", mapOf("contact" to "27000")), ToolCallGrammar.Context(msg, listOf("27000"))))
    }

    @Test fun noValueHoldsAControlCharacterOrABackslash() {
        val g = grammar(registry(sms = Policy.ALLOW))
        val c = ToolCallGrammar.Context("note C:\\temp please\nnow")
        assertEquals("bad", g.state(" set_alarm {\"time\": \"C:\\".toByteArray(), c))           // copied
        assertEquals("bad", g.state(" set_alarm {\"time\": \"please\n".toByteArray(), c))
        assertEquals("open", g.state(" set_alarm {\"time\": \"please".toByteArray(), c))
        assertEquals("bad", g.state(" call {\"contact\": \"a\\".toByteArray(), c))               // free text
        assertEquals("bad", g.state(" call {\"contact\": \"a\n".toByteArray(), c))
    }

    @Test fun neverToolsCannotBeWritten() {
        val g = grammar()
        assertEquals("bad", g.state(" send_sms".toByteArray(), ctx))
        assertEquals("bad", g.state(" send".toByteArray(), ctx))
        val r = decode(" send_sms {\"contact\": \"mummy\", \"text\": \"main late hoon\"}", rnd = Random(3))
        assertFalse(r.text, r.text.contains("send_sms"))
        assertFalse(r.text.startsWith(" send"))
        // the same call once the tool is allowed
        val ok = decode(" send_sms {\"contact\": \"mummy\", \"text\": \"main late hoon\"}", grammar(registry(Policy.ASK)))
        assertTrue(ok.complete); assertEquals("send_sms", grammar(registry(Policy.ASK)).parse(ok.text, ctx)!!.tool)
    }

    @Test fun onlyRegisteredNamesAndDeclaredKeys() {
        val g = grammar()
        assertEquals("bad", g.state(" set_timer".toByteArray(), ctx))                       // not registered
        assertEquals("open", g.state(" set_al".toByteArray(), ctx))
        assertEquals("open", g.state(" set_alarm".toByteArray(), ctx))                       // needs an argument
        assertEquals("bad", g.state(" set_alarm {\"contact\"".toByteArray(), ctx))           // another tool's key
        assertEquals("bad", g.state(" set_alarm {\"time\": \"6 baje\", \"time\"".toByteArray(), ctx))   // twice
        assertEquals("done", g.state(" calculator".toByteArray(), ctx))                     // no arguments
        assertEquals("bad", g.state(" calculator {".toByteArray(), ctx))
        assertEquals("done", g.state(" answer".toByteArray(), ctx))
        assertEquals("bad", g.state("set_alarm".toByteArray(), ctx))                         // the leading space
        assertEquals("bad", g.state(" call {\"contact\": \"x\"} ".toByteArray(), ctx))       // nothing after "}"
        // ", " only when a key is left
        assertEquals("bad", g.state(" set_alarm {\"time\": \"6 baje\", \"date\": \"kal\",".toByteArray(), ctx))
    }

    @Test fun valuesFollowTheirType() {
        val g = grammar()
        // copied: whole words of the message only
        assertEquals("done", g.state(" set_alarm {\"time\": \"6 baje\"}".toByteArray(), ctx))
        assertEquals("bad", g.state(" set_alarm {\"time\": \"7".toByteArray(), ctx))           // not in the message
        assertEquals("bad", g.state(" set_alarm {\"time\": \"6 baj\"}".toByteArray(), ctx))    // half a word
        assertEquals("bad", g.state(" set_alarm {\"time\": \"aje\"".toByteArray(), ctx))       // starts inside a word
        // enum
        assertEquals("done", g.state(" flashlight {\"state\": \"off\"}".toByteArray(), ctx))
        assertEquals("bad", g.state(" flashlight {\"state\": \"of\"}".toByteArray(), ctx))
        assertEquals("bad", g.state(" flashlight {\"state\": \"dim".toByteArray(), ctx))
        // number
        assertEquals("done", g.state(" volume {\"level\": \"-12.5\"}".toByteArray(), ctx))
        assertEquals("bad", g.state(" volume {\"level\": \"12.\"}".toByteArray(), ctx))
        assertEquals("bad", g.state(" volume {\"level\": \"x".toByteArray(), ctx))
        // free text: anything but a quote, not blank
        assertEquals("done", g.state(" call {\"contact\": \"Dr. Rao (clinic)\"}".toByteArray(), ctx))
        assertEquals("bad", g.state(" call {\"contact\": \" \"}".toByteArray(), ctx))
        // required keys before "}"
        assertEquals("done", g.state(" volume {\"level\": \"3\"}".toByteArray(), ctx))       // no key is required
        assertEquals("open", g.state(" flashlight {\"state\": \"on\"".toByteArray(), ctx))
    }

    @Test fun requiredKeyMustBeThereBeforeTheBrace() {
        val reg = ToolRegistry().apply {
            register(Tool("send_sms", "sms", listOf(Param("contact", required = true, type = ArgType.Text), Param("text")), Policy.ASK)) { ToolResult.ok("") }
        }
        val g = ToolCallGrammar.from(reg)
        assertEquals("bad", g.state(" send_sms {\"text\": \"hi\"}".toByteArray()))
        assertEquals("done", g.state(" send_sms {\"text\": \"hi\", \"contact\": \"Ravi\"}".toByteArray()))
        assertEquals("open", g.state(" send_sms".toByteArray()))                              // a required key: not bare
    }

    @Test fun copiedValuesMayComeFromResultsOnlyWhereAllowed() {
        val reg = registry(Policy.ASK)
        val g = ToolCallGrammar.from(reg, bare = listOf("done"))
        val c = ToolCallGrammar.Context("send the answer to mummy", results = listOf("27000"))
        assertEquals("done", g.state(" send_sms {\"contact\": \"mummy\", \"text\": \"27000\"}".toByteArray(), c))
        assertEquals("bad", g.state(" send_sms {\"contact\": \"27000\"".toByteArray(), c))   // contact: message only
    }

    @Test fun randomModelsOnlyEverWriteValidCalls() {
        val g = grammar()
        val reg = registry()
        repeat(300) { seed ->
            val rnd = Random(seed)
            val model = object : ConstrainedDecoding.Model {
                override fun prefill(ids: IntArray) = FloatArray(tokens.size) { rnd.nextFloat() * 10 }
                override fun feed(ids: IntArray) = FloatArray(tokens.size) { rnd.nextFloat() * 10 }
            }
            val r = ConstrainedDecoding.greedy(model, vocab, g.constraint(vocab, ctx), intArrayOf(0), 40)
            assertNotEquals("dead_end", r.stoppedBy)
            if (r.complete) {
                val call = g.parse(r.text, ctx)
                assertNotNull(r.text, call)
                if (call!!.tool != "answer") {
                    assertNull(r.text, reg.check(call))                                   // a registered tool, its own keys
                    assertTrue(reg.policy(call.tool) != Policy.NEVER)
                }
            } else assertEquals("max_new", r.stoppedBy)
            assertFalse(r.text.contains("send_sms"))
        }
    }

    private fun assertNotEquals(a: Any, b: Any) = assertFalse("$a == $b", a == b)

    @Test fun namesSplitOverSeveralTokens() {
        // the model prefers " set" + "_al" + "arm" over the one-token " set_alarm": both are allowed, the path is the model's
        val v = vocab
        val c = grammar().constraint(v, ctx)
        val first = c.allowed(ByteArray(0)).map { String(tokens[it]) }.toSet()
        assertTrue(first.containsAll(listOf(" ", " set", " set_alarm", " call", " calc", " flash", " answer", " volume")))
        assertFalse(first.contains(" send"))                                                 // only the NEVER tool starts so
        assertFalse(first.contains(" done"))                                                 // not a bare word here
        val afterSet = c.allowed(" set".toByteArray()).map { String(tokens[it]) }.toSet()
        assertTrue(afterSet.contains("_al") && afterSet.contains("_"))
        assertFalse(afterSet.contains("_sms"))
        val r = decode(" calculator")
        assertTrue(r.complete); assertEquals(" calculator", r.text); assertEquals("done", r.stoppedBy)
    }

    @Test fun allowedSetEqualsBruteForce() {
        val g = grammar(registry(Policy.ALLOW))
        val prefixes = listOf("", " ", " s", " set_alarm", " set_alarm {\"", " set_alarm {\"time\": \"", " set_alarm {\"time\": \"6",
            " set_alarm {\"time\": \"6 baje\"", " flashlight {\"state\": \"o", " volume {\"level\": \"1", " call {\"contact\": \"Dr")
        for (p in prefixes) {
            val c = g.constraint(vocab, ctx)
            val s = c.stateOf(p.toByteArray())!!
            val brute = tokens.indices.filter { t ->
                t != eos && tokens[t].isNotEmpty() && run { var x: GrammarState? = s; for (b in tokens[t]) x = x?.next(b.toInt() and 0xFF); x != null }
            } + (if (s.done) listOf(eos) else emptyList())
            assertArrayEquals(p, brute.sorted().toIntArray(), c.allowed(p.toByteArray()))
        }
    }

    @Test fun earlyStopAndForcedTokensSaveModelSteps() {
        val m = Wants(" flashlight {\"state\": \"on\"}")
        val r = ConstrainedDecoding.greedy(m, vocab, grammar().constraint(vocab, ctx), intArrayOf(5), 64)
        assertTrue(r.complete); assertEquals("done", r.stoppedBy)
        assertEquals(1, m.prefills)
        assertEquals(r.modelSteps, m.fed)
        // with one byte per token most of the call is forced (" {\"state\": \"" and the closing "}"): fed in one step
        val bytesOnly = TokenVocab((tokens.take(256) + listOf(ByteArray(0))).toTypedArray(), 256)
        val m2 = object : ConstrainedDecoding.Model {
            var fed = 0
            val want = " flashlight {\"state\": \"on\"}".toByteArray(); var g = ByteArray(0)
            fun l() = FloatArray(257) { t -> if (t < 256 && g.size < want.size && want[g.size].toInt() and 0xFF == t) 10f else if (t == 256 && g.contentEquals(want)) 20f else 0f }
            override fun prefill(ids: IntArray) = l()
            override fun feed(ids: IntArray): FloatArray { fed++; for (i in ids) g += byteArrayOf(i.toByte()); return l() }
        }
        val r2 = ConstrainedDecoding.greedy(m2, bytesOnly, grammar().constraint(bytesOnly, ctx), intArrayOf(5), 64)
        assertEquals(" flashlight {\"state\": \"on\"}", r2.text); assertTrue(r2.complete); assertEquals("done", r2.stoppedBy)
        assertTrue("forced ${r2.forced} of ${r2.ids.size}", r2.forced >= 15)
        assertEquals(r2.modelSteps, m2.fed)
        assertTrue(r2.modelSteps <= r2.ids.size - r2.forced)
        // the "max new" stop: not complete
        val short = ConstrainedDecoding.greedy(Wants(" set_alarm {\"time\": \"6 baje\"}"), vocab, grammar().constraint(vocab, ctx), intArrayOf(5), 3)
        assertFalse(short.complete); assertEquals("max_new", short.stoppedBy)
    }

    @Test fun realVocabularyAllowedSetsAreExactAndFast() {
        val f = File("src/main/assets/tokenizer.json")
        val tok = BpeTokenizer(f.readText())
        val v = TokenVocab.of(tok)
        val g = grammar(registry(Policy.ASK))
        val c = ToolCallGrammar.Context("kal subah 6 baje ka alarm lagao")
        val prefixes = listOf("", " set", " set_alarm {\"", " set_alarm {\"time\": \"", " set_alarm {\"time\": \"6 baje\"", " call {\"contact\": \"")
        var ms = 0.0
        for (p in prefixes) {
            val gc = g.constraint(v, c)
            val s = gc.stateOf(p.toByteArray())!!
            val t0 = System.nanoTime()
            val got = gc.allowed(p.toByteArray())
            ms += (System.nanoTime() - t0) / 1e6
            val brute = (0 until tok.size).filter { t ->
                t !in tok.specialIds && tok.tokenBytes(t).isNotEmpty() &&
                    run { var x: GrammarState? = s; for (b in tok.tokenBytes(t)) x = x?.next(b.toInt() and 0xFF); x != null }
            } + (if (s.done) listOf(tok.eosId) else emptyList())
            assertArrayEquals(p, brute.sorted().toIntArray(), got)
            assertFalse(got.isEmpty())
        }
        // the free-text state allows most of the 32k tokens, the copied state very few
        val free = g.constraint(v, c).allowed(" call {\"contact\": \"".toByteArray()).size
        val copied = g.constraint(v, c).allowed(" set_alarm {\"time\": \"".toByteArray()).size
        assertTrue("free $free", free > 20000); assertTrue("copied $copied", copied in 1..200)
        println("real vocab: ${tok.size} tokens, ${prefixes.size} allowed sets in %.1f ms (free text %d, copied %d)".format(ms, free, copied))
    }
}
