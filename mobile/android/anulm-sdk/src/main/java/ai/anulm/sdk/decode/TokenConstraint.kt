package ai.anulm.sdk.decode

import ai.anulm.sdk.BpeTokenizer

/**
 * Limits what a model may write next, token by token (logit masking). The decoder asks [allowed] before every
 * token and takes the best-scoring id among them, so the output can only be what the constraint accepts.
 *
 *     val c = ToolCallGrammar.from(registry).constraint(engine.vocab, ToolCallGrammar.Context(message))
 *     val r = engine.generateConstrained(engine.tok.encode(prompt), maxNew = 48, constraint = c)
 *     if (r.complete) registry.invoke(grammar.parse(r.text)!!, confirm)
 */
interface TokenConstraint {
    /** Token ids that may follow [prefix] (the output's bytes so far), sorted; EOS is among them when [done]. */
    fun allowed(prefix: ByteArray): IntArray

    /** [prefix] is a complete output: it may end here. */
    fun done(prefix: ByteArray): Boolean
}

/**
 * A byte-level grammar state, immutable. [next] is the state after one more byte (null: that byte is not
 * allowed). States must have value equality (data classes): the allowed-token sets are cached per state.
 */
interface GrammarState {
    fun next(b: Int): GrammarState?
    /** The output may end in this state. */
    val done: Boolean
}

/**
 * The model's tokens as bytes, sorted, so the tokens allowed in a grammar state are found in one walk that
 * shares work between tokens with a common start (a token trie walked as a sorted list): a byte prefix that the
 * grammar refuses rules out every token that starts with it. Special tokens (and EOS) are never plain text;
 * EOS is added by the constraint when the grammar is [GrammarState.done].
 */
class TokenVocab(private val bytes: Array<ByteArray>, val eosId: Int, special: Set<Int> = emptySet()) {
    val size: Int get() = bytes.size
    fun bytesOf(id: Int): ByteArray = bytes[id]

    private val order: IntArray
    private val lcp: IntArray
    private val maxLen: Int

    init {
        val ids = bytes.indices.filter { it != eosId && it !in special && bytes[it].isNotEmpty() }
        order = ids.sortedWith { a, b -> compareBytes(bytes[a], bytes[b]) }.toIntArray()
        lcp = IntArray(order.size) { i -> if (i == 0) 0 else common(bytes[order[i - 1]], bytes[order[i]]) }
        maxLen = order.maxOfOrNull { bytes[it].size } ?: 0
    }

    /** Ids of the tokens whose bytes the grammar accepts from [start] (sorted by id). */
    fun allowedFrom(start: GrammarState): IntArray {
        val stack = arrayOfNulls<GrammarState>(maxLen + 1)
        stack[0] = start
        var valid = 0          // stack[0..valid] hold the states after the previous token's first bytes
        var dead = -1          // the previous token's bytes [0, dead) are refused (-1: none)
        val out = ArrayList<Int>()
        for (i in order.indices) {
            val t = order[i]
            val b = bytes[t]
            val l = lcp[i]
            if (dead in 1..l) continue                 // starts with a refused prefix
            dead = -1
            var d = minOf(l, valid)
            while (d < b.size) {
                val s = stack[d]!!.next(b[d].toInt() and 0xFF)
                if (s == null) { dead = d + 1; break }
                stack[d + 1] = s
                d++
            }
            valid = d
            if (dead < 0) out += t
        }
        out.sort()
        return out.toIntArray()
    }

    companion object {
        fun of(tok: BpeTokenizer): TokenVocab =
            TokenVocab(Array(tok.size) { tok.tokenBytes(it) }, tok.eosId, tok.specialIds)

        private fun compareBytes(a: ByteArray, b: ByteArray): Int {
            val n = minOf(a.size, b.size)
            for (i in 0 until n) {
                val c = (a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF)
                if (c != 0) return c
            }
            return a.size - b.size
        }

        private fun common(a: ByteArray, b: ByteArray): Int {
            val n = minOf(a.size, b.size)
            var i = 0
            while (i < n && a[i] == b[i]) i++
            return i
        }
    }
}

/**
 * A [TokenConstraint] from a byte grammar: the state after the prefix (followed byte by byte, continuing from the
 * last prefix when it grows), and the allowed tokens of that state (cached per state).
 */
class GrammarConstraint(private val vocab: TokenVocab, private val start: GrammarState) : TokenConstraint {
    private val cache = HashMap<GrammarState, IntArray>()
    private var lastPrefix = ByteArray(0)
    private var lastState: GrammarState? = start

    /** The grammar state after [prefix]; null when the grammar refuses it. */
    fun stateOf(prefix: ByteArray): GrammarState? {
        var s: GrammarState?
        var from: Int
        if (prefix.size >= lastPrefix.size && (lastPrefix.indices).all { prefix[it] == lastPrefix[it] }) {
            s = lastState; from = lastPrefix.size
        } else { s = start; from = 0 }
        var i = from
        while (s != null && i < prefix.size) { s = s.next(prefix[i].toInt() and 0xFF); i++ }
        lastPrefix = prefix.copyOf(); lastState = s
        return s
    }

    override fun allowed(prefix: ByteArray): IntArray {
        val s = stateOf(prefix) ?: return IntArray(0)
        val base = cache[s] ?: vocab.allowedFrom(s).also { if (cache.size > 512) cache.clear(); cache[s] = it }
        if (!s.done) return base
        val withEos = IntArray(base.size + 1)
        var j = 0; var put = false
        for (t in base) { if (!put && vocab.eosId < t) { withEos[j++] = vocab.eosId; put = true }; withEos[j++] = t }
        if (!put) withEos[j] = vocab.eosId
        return withEos
    }

    override fun done(prefix: ByteArray): Boolean = stateOf(prefix)?.done == true
}

/** Greedy decoding under a [TokenConstraint], model-independent (the engine and JVM tests plug in [Model]). */
object ConstrainedDecoding {
    /** The model: logits for the next token. [feed] continues after everything given so far. */
    interface Model {
        fun prefill(ids: IntArray): FloatArray
        fun feed(ids: IntArray): FloatArray
    }

    /**
     * [complete]: the constraint accepted the output ([text] is whole and valid). [stoppedBy]: "eos" (the model
     * chose to end), "done" (only the end was allowed, so it ended without another model step), "dead_end"
     * (nothing allowed), "max_new". [modelSteps]: forward calls after the prompt; [forced]: tokens that were the
     * only choice, fed to the model together with the next one (no logits needed for them).
     */
    data class Result(val ids: List<Int>, val text: String, val complete: Boolean, val stoppedBy: String,
                      val modelSteps: Int, val forced: Int, val maskMs: Double, val prefillMs: Double, val decodeMs: Double)

    fun greedy(model: Model, vocab: TokenVocab, constraint: TokenConstraint, prompt: IntArray, maxNew: Int): Result {
        val t0 = System.nanoTime()
        var logits = model.prefill(prompt)
        val t1 = System.nanoTime()
        val out = ArrayList<Int>()
        val pending = ArrayList<Int>()          // chosen but not yet fed to the model
        var g = ByteArray(0)
        var steps = 0; var forced = 0; var maskNs = 0L
        var stopped = "max_new"
        while (out.size < maxNew) {
            val tm = System.nanoTime()
            val ok = constraint.allowed(g)
            maskNs += System.nanoTime() - tm
            if (ok.isEmpty()) { stopped = "dead_end"; break }
            if (ok.size == 1 && ok[0] == vocab.eosId) { stopped = "done"; break }
            val pick = if (ok.size == 1) { forced++; ok[0] } else {
                if (pending.isNotEmpty()) { logits = model.feed(pending.toIntArray()); pending.clear(); steps++ }
                var best = ok[0]
                for (t in ok) if (logits[t] > logits[best]) best = t     // ties: the lowest id, as torch.argmax
                best
            }
            if (pick == vocab.eosId) { stopped = "eos"; break }
            out += pick; pending += pick
            g += vocab.bytesOf(pick)
        }
        val complete = constraint.done(g)
        val t2 = System.nanoTime()
        return Result(out, String(g, Charsets.UTF_8), complete, stopped, steps, forced, maskNs / 1e6, (t1 - t0) / 1e6, (t2 - t1) / 1e6)
    }
}
