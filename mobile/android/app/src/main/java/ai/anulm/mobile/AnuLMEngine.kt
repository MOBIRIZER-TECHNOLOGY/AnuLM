package ai.anulm.mobile

import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import kotlin.math.exp
import kotlin.random.Random

/**
 * Runs the exported .pte: forward(tokens (1,S) int64, input_pos (1,) int64) -> logits (1, 32768)
 * for the last of the S tokens. The model keeps its own KV cache inside the program; a new
 * answer simply starts again at position 0 and overwrites it.
 *
 * Sampling matches the desktop app's chat (app_omni.chat_text): temperature 0.3, top-k 40,
 * repetition penalty 1.15 over every token already in the sequence (CTRL rule).
 */
class AnuLMEngine(ptePath: String, val tok: BpeTokenizer,
                  private val maxLen: Int = 1024, private val maxChunk: Int = 128) {
    private val module: Module = Module.load(ptePath, Module.LOAD_MODE_MMAP)

    init { module.loadMethod("forward") }

    private fun step(ids: IntArray, from: Int, to: Int, pos: Int): FloatArray {
        val n = to - from
        val t = LongArray(n) { ids[from + it].toLong() }
        val out = module.forward(
            EValue.from(Tensor.fromBlob(t, longArrayOf(1, n.toLong()))),
            EValue.from(Tensor.fromBlob(longArrayOf(pos.toLong()), longArrayOf(1))))
        return out[0].toTensor().dataAsFloatArray
    }

    data class Stats(val promptTokens: Int, val prefillMs: Long, val genTokens: Int, val decodeMs: Long) {
        val tokPerSec get() = if (decodeMs > 0) genTokens * 1000.0 / decodeMs else 0.0
    }

    /**
     * Generate after [promptIds]. temperature <= 0 is exact greedy (the self-test uses it).
     * [onToken] gets the token list so far; return true to stop.
     */
    fun generate(promptIds: IntArray, maxNew: Int, temperature: Float = 0.3f, topK: Int = 40,
                 repPenalty: Float = 1.15f, seed: Long = System.nanoTime(),
                 onToken: (List<Int>) -> Boolean = { false }): Pair<List<Int>, Stats> {
        val rnd = Random(seed)
        val budget = maxLen - maxNew
        val prompt = if (promptIds.size > budget) promptIds.copyOfRange(promptIds.size - budget, promptIds.size) else promptIds
        val t0 = System.nanoTime()
        var logits = FloatArray(0)
        var p = 0
        while (p < prompt.size) {
            val e = minOf(p + maxChunk, prompt.size)
            logits = step(prompt, p, e, p)
            p = e
        }
        val prefillMs = (System.nanoTime() - t0) / 1_000_000
        val seen = HashSet<Int>(); prompt.forEach { seen.add(it) }
        val gen = ArrayList<Int>()
        val t1 = System.nanoTime()
        var pos = prompt.size
        while (gen.size < maxNew && pos < maxLen) {
            val next = pick(logits, seen, temperature, topK, repPenalty, rnd)
            if (next == tok.eosId) break
            gen.add(next); seen.add(next)
            if (onToken(gen)) break
            logits = step(intArrayOf(next), 0, 1, pos)
            pos++
        }
        return gen to Stats(prompt.size, prefillMs, gen.size, (System.nanoTime() - t1) / 1_000_000)
    }

    private fun pick(raw: FloatArray, seen: Set<Int>, temp: Float, topK: Int, rep: Float, rnd: Random): Int {
        val l = raw.copyOf()
        if (rep != 1f) for (i in seen) if (i < l.size) l[i] = if (l[i] > 0) l[i] / rep else l[i] * rep
        if (temp <= 0f) {                       // greedy: first index on a tie, like torch.argmax
            var b = 0
            for (i in 1 until l.size) if (l[i] > l[b]) b = i
            return b
        }
        // Top-k in one pass (sorting all 32k scores per token cost more than the model step).
        val k = minOf(topK, l.size)
        val topIdx = IntArray(k) { -1 }
        val topVal = FloatArray(k) { Float.NEGATIVE_INFINITY }
        for (i in l.indices) {
            val v = l[i]
            if (v <= topVal[k - 1]) continue
            var j = k - 1
            while (j > 0 && topVal[j - 1] < v) { topVal[j] = topVal[j - 1]; topIdx[j] = topIdx[j - 1]; j-- }
            topVal[j] = v; topIdx[j] = i
        }
        val idx = topIdx.toList()
        val mx = l[idx[0]]
        val w = DoubleArray(k) { exp(((l[idx[it]] - mx) / temp).toDouble()) }
        var r = rnd.nextDouble() * w.sum()
        for (j in 0 until k) { r -= w[j]; if (r <= 0) return idx[j] }
        return idx[k - 1]
    }

    /** Feed [gold] after [prompt] one token at a time (teacher forcing) and return the
     *  model's own top choice before each gold token, plus decode tokens/second. */
    fun argmaxUnderTeacher(prompt: IntArray, gold: List<Int>): Pair<List<Int>, Double> {
        var logits = FloatArray(0)
        var p = 0
        while (p < prompt.size) { val e = minOf(p + maxChunk, prompt.size); logits = step(prompt, p, e, p); p = e }
        val picks = ArrayList<Int>()
        val t0 = System.nanoTime()
        for ((i, g) in gold.withIndex()) {
            var b = 0
            for (j in 1 until logits.size) if (logits[j] > logits[b]) b = j
            picks.add(b)
            logits = step(intArrayOf(g), 0, 1, prompt.size + i)
        }
        val s = (System.nanoTime() - t0) / 1e9
        return picks to (if (s > 0) gold.size / s else 0.0)
    }

    fun close() = module.destroy()
}
