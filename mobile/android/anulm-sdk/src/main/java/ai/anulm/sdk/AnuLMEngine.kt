package ai.anulm.sdk

import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import ai.anulm.sdk.decode.ConstrainedDecoding
import ai.anulm.sdk.decode.TokenConstraint
import ai.anulm.sdk.decode.TokenVocab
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
                  private val maxLen: Int = 1024, private val maxChunk: Int = 128,
                  adapter: Boolean = false) {
    private val loadT0 = System.nanoTime()
    private val module: Module = Module.load(ptePath, Module.LOAD_MODE_MMAP)

    /** The speech build (mobile/speech/export_omni.py) has three methods instead of forward:
     *  token_embedding, text_decoder (embeddings in) and audio_encoder. Text then goes through
     *  token_embedding + text_decoder, so it answers exactly as before. */
    val multimodal: Boolean = module.getMethods().contains("text_decoder")
    /** One file, switchable adapter (anulm.json "adapter": true): text_decoder's third input,
     *  0 unless a call is wrapped in [withAdapter]. Without it nothing extra is passed. */
    val gate = AdapterGate(adapter && multimodal)
    private var audioLoaded = false

    /** Runs [block] (one or more engine calls) with the adapter on or off; off is the default. */
    fun <T> withAdapter(on: Boolean, block: () -> T): T = gate.with(on, block)

    init {
        if (multimodal) { module.loadMethod("token_embedding"); module.loadMethod("text_decoder") }
        else module.loadMethod("forward")
        AnuLog.i(AnuLog.ENGINE, "model loaded in ${(System.nanoTime() - loadT0) / 1_000_000} ms: " +
            "${java.io.File(ptePath).length() shr 20} MB, multimodal=$multimodal, adapter=${gate.present}")
    }

    private fun posT(pos: Int) = EValue.from(Tensor.fromBlob(longArrayOf(pos.toLong()), longArrayOf(1)))

    private fun step(ids: IntArray, from: Int, to: Int, pos: Int): FloatArray {
        val n = to - from
        val t = LongArray(n) { ids[from + it].toLong() }
        if (multimodal) {
            val e = module.execute("token_embedding", EValue.from(Tensor.fromBlob(t, longArrayOf(1, n.toLong()))))
            return stepEmbeds(e[0].toTensor().dataAsFloatArray, n, pos)
        }
        val out = module.forward(EValue.from(Tensor.fromBlob(t, longArrayOf(1, n.toLong()))), posT(pos))
        return out[0].toTensor().dataAsFloatArray
    }

    private fun stepEmbeds(e: FloatArray, n: Int, pos: Int): FloatArray {
        val x = EValue.from(Tensor.fromBlob(e, longArrayOf(1, n.toLong(), HIDDEN.toLong())))
        val g = gate.input()
        val out = if (g == null) module.execute("text_decoder", x, posT(pos))
                  else module.execute("text_decoder", x, posT(pos), EValue.from(Tensor.fromBlob(g, longArrayOf(1))))
        return out[0].toTensor().dataAsFloatArray
    }

    /** log-mel (80 x frames, frames a multiple of 8, row-major) -> the decoder prefix
     *  <|speech|> + projected audio + <|text|>, as (positions, 1024) row-major. */
    fun audioPrefix(mel: FloatArray, frames: Int): Pair<FloatArray, Int> {
        check(multimodal) { "this model file has no audio encoder" }
        if (!audioLoaded) { module.loadMethod("audio_encoder"); audioLoaded = true }
        val t = module.execute("audio_encoder",
            // (1, 80, frames/8, 8): the same memory as (1, 80, frames); see export_omni.AudioFront.
            EValue.from(Tensor.fromBlob(mel, longArrayOf(1, Mel.N_MELS.toLong(), frames / 8L, 8L))))[0].toTensor()
        return t.dataAsFloatArray to t.shape()[1].toInt()
    }

    private var imageLoaded = false

    /** (3, 224, 224) pixels in [-1, 1] -> <|image|> + 49 patch vectors + <|/image|>, (51, 1024). */
    fun imagePrefix(pixels: FloatArray): Pair<FloatArray, Int> {
        check(multimodal) { "this model file has no image encoder" }
        if (!imageLoaded) { module.loadMethod("image_encoder"); imageLoaded = true }
        val t = module.execute("image_encoder",
            EValue.from(Tensor.fromBlob(pixels, longArrayOf(1, 3, Vision.SIDE.toLong(), Vision.SIDE.toLong()))))[0].toTensor()
        return t.dataAsFloatArray to t.shape()[1].toInt()
    }

    /** Token ids -> their embeddings, (n, 1024), to follow an image or audio prefix. */
    fun embed(ids: IntArray): FloatArray {
        val t = LongArray(ids.size) { ids[it].toLong() }
        return module.execute("token_embedding", EValue.from(Tensor.fromBlob(t, longArrayOf(1, t.size.toLong()))))[0]
            .toTensor().dataAsFloatArray
    }

    /** Greedy transcript after an audio prefix, as speech_encoder.transcribe does it:
     *  no repeated trigram, stop at EOS, at most [maxNew] tokens. */
    fun transcribe(prefix: FloatArray, n: Int, maxNew: Int = 64, noRepeat: Int = 3): List<Int> =
        greedyFromEmbeds(prefix, n, maxNew, noRepeat, 1f)

    /** Greedy decoding after an embeddings prefix (model.decode_from_embeds): [noRepeat] > 0 blocks
     *  repeated n-grams (speech), [rep] != 1 is the CTRL penalty over emitted tokens (images).
     *  [maxSameRun] is the loop guard's run rule alone (RepeatGuard; 0 off): a caption stuck on one
     *  id ends after 12 of them, the id kept. The PC's decode_from_embeds has no guard, so only this
     *  one rule, which a trigram block (speech) never reaches, keeps the two paths closest. */
    fun greedyFromEmbeds(prefix: FloatArray, n: Int, maxNew: Int, noRepeat: Int, rep: Float,
                         maxSameRun: Int = RepeatGuard.MAX_SAME_RUN): List<Int> {
        var logits = FloatArray(0)
        var p = 0
        while (p < n) {
            val e = minOf(p + maxChunk, n)
            logits = stepEmbeds(prefix.copyOfRange(p * HIDDEN, e * HIDDEN), e - p, p)
            p = e
        }
        val guard = RepeatGuard(maxSameRun, null)
        val out = ArrayList<Int>()
        while (out.size < maxNew && p < maxLen) {
            val l = logits.copyOf()
            if (rep != 1f) for (i in out.toSet()) l[i] = if (l[i] > 0) l[i] / rep else l[i] * rep
            if (noRepeat > 0 && out.size >= noRepeat - 1) {
                val tail = out.subList(out.size - (noRepeat - 1), out.size)
                for (j in 0..out.size - noRepeat) if (out.subList(j, j + noRepeat - 1) == tail) l[out[j + noRepeat - 1]] = Float.NEGATIVE_INFINITY
            }
            var b = 0
            for (i in 1 until l.size) if (l[i] > l[b]) b = i
            if (b == tok.eosId) break
            out.add(b)
            if (guard.push(b)) break                    // the run rule: stop here, this id kept
            logits = step(intArrayOf(b), 0, 1, p)
            p++
        }
        return out
    }

    companion object { const val HIDDEN = 1024 }

    /** [stoppedByGuard] is serve.py's stopped_by_guard: "same_run", "ngram" or null (RepeatGuard). */
    data class Stats(val promptTokens: Int, val prefillMs: Long, val genTokens: Int, val decodeMs: Long,
                     val stoppedByGuard: String? = null) {
        val tokPerSec get() = if (decodeMs > 0) genTokens * 1000.0 / decodeMs else 0.0
    }

    /**
     * Generate after [promptIds]. temperature <= 0 is exact greedy (the self-test uses it).
     * [onToken] gets the token list so far; return true to stop. [maxSameRun] and [maxRepeatNgram]
     * are the loop guard (RepeatGuard), on by default like the PC server's: a reply stuck on one id
     * or on one sentence ends on the tripping token, which is kept; 0 / null switch a rule off.
     */
    fun generate(promptIds: IntArray, maxNew: Int, temperature: Float = 0.3f, topK: Int = 40,
                 repPenalty: Float = 1.15f, seed: Long = System.nanoTime(),
                 maxSameRun: Int = RepeatGuard.MAX_SAME_RUN,
                 maxRepeatNgram: Pair<Int, Int>? = RepeatGuard.MAX_REPEAT_NGRAM,
                 onToken: (List<Int>) -> Boolean = { false }): Pair<List<Int>, Stats> {
        val rnd = Random(seed)
        val guard = RepeatGuard(maxSameRun, maxRepeatNgram)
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
            // The guard runs first after the append, as serve.py's on_token hook does: a trip keeps
            // this token and ends the reply before the app's own hook sees it.
            if (guard.push(next)) break
            if (onToken(gen)) break
            logits = step(intArrayOf(next), 0, 1, pos)
            pos++
        }
        val stats = Stats(prompt.size, prefillMs, gen.size, (System.nanoTime() - t1) / 1_000_000, guard.tripped)
        AnuLog.at(AnuLog.Level.DEBUG, AnuLog.ENGINE) {
            "generate: prompt ${stats.promptTokens} tok in ${stats.prefillMs} ms, ${stats.genTokens} tok at " +
            "%.1f tok/s".format(stats.tokPerSec) + (stats.stoppedByGuard?.let { ", stopped by guard ($it)" } ?: "") +
            (if (promptIds.size > budget) ", prompt cut from ${promptIds.size}" else "")
        }
        if (stats.stoppedByGuard != null) AnuLog.i(AnuLog.ENGINE, "reply stopped by the repeat guard (${stats.stoppedByGuard})")
        return gen to stats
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
    /**
     * Picks one of [seqs] (token sequences, each ending in EOS) by greedy decoding restricted to
     * tokens that continue some sequence: the model writes a label and cannot write anything else.
     * Once one sequence is left the rest is forced, so the model is not run for it. Same rule as
     * agent.py's LabelTrie (ties go to the lowest token id, like torch.argmax).
     */
    /** Greedy, but each token must keep the output valid: `state(bytes)` says "bad", "open" or
     *  "done" (end allowed). Looks at the [top] best tokens per step. Used for tool calls (ToolCall.kt). */
    fun constrainedGreedy(prompt: IntArray, maxNew: Int, top: Int = 256, state: (ByteArray) -> String): String {
        var logits = FloatArray(0)
        var p = 0
        while (p < prompt.size) { val e = minOf(p + maxChunk, prompt.size); logits = step(prompt, p, e, p); p = e }
        var g = ByteArray(0)
        var pos = prompt.size
        val byteCache = HashMap<Int, ByteArray>()
        for (n in 0 until maxNew) {
            if (pos >= maxLen) break
            val heap = java.util.PriorityQueue<Int>(top) { a, b -> logits[a].compareTo(logits[b]) }
            for (i in logits.indices) {
                if (heap.size < top) heap.add(i) else if (logits[i] > logits[heap.peek()!!]) { heap.poll(); heap.add(i) }
            }
            val order = heap.toList().sortedByDescending { logits[it] }
            var pick = -1
            for (t in order) {
                if (t == tok.eosId) { if (state(g) == "done") { pick = t; break } else continue }
                val tb = byteCache.getOrPut(t) { tok.bytes(listOf(t)) }
                if (tb.isNotEmpty() && state(g + tb) != "bad") { pick = t; break }
            }
            if (pick < 0 || pick == tok.eosId) break
            g += byteCache.getValue(pick)
            logits = step(intArrayOf(pick), 0, 1, pos)
            pos++
        }
        return String(g, Charsets.UTF_8).trim()
    }

    /** The tokenizer's tokens as bytes, sorted for [generateConstrained] (built on first use, ~0.1-0.3 s). */
    val vocab: TokenVocab by lazy { TokenVocab.of(tok) }

    /**
     * Greedy decoding where every token must be one [constraint] allows (logit masking over the whole vocabulary:
     * the best-scoring allowed token is taken). A token that is the only choice is not scored: it is fed to the
     * model with the next one, and when only the end is allowed decoding stops without another step. Use
     * [ToolCallGrammar][ai.anulm.sdk.decode.ToolCallGrammar] for tool calls. The result says whether the output
     * is complete (else fall back, e.g. to parse and repair).
     */
    fun generateConstrained(promptIds: IntArray, maxNew: Int, constraint: TokenConstraint): ConstrainedDecoding.Result {
        val budget = maxLen - maxNew
        val prompt = if (promptIds.size > budget) promptIds.copyOfRange(promptIds.size - budget, promptIds.size) else promptIds
        val model = object : ConstrainedDecoding.Model {
            var pos = 0
            override fun prefill(ids: IntArray): FloatArray {
                var logits = FloatArray(0)
                var p = 0
                while (p < ids.size) { val e = minOf(p + maxChunk, ids.size); logits = step(ids, p, e, p); p = e }
                pos = ids.size
                return logits
            }
            override fun feed(ids: IntArray): FloatArray = step(ids, 0, ids.size, pos).also { pos += ids.size }
        }
        return ConstrainedDecoding.greedy(model, vocab, constraint, prompt, maxNew)
    }

    fun chooseSequence(prompt: IntArray, seqs: List<IntArray>): Int {
        var logits = FloatArray(0)
        var p = 0
        while (p < prompt.size) { val e = minOf(p + maxChunk, prompt.size); logits = step(prompt, p, e, p); p = e }
        val out = ArrayList<Int>()
        var pos = prompt.size
        while (true) {
            val alive = seqs.indices.filter { i -> seqs[i].size > out.size && (out.indices).all { seqs[i][it] == out[it] } }
            if (alive.size == 1) return alive[0]
            val ok = alive.map { seqs[it][out.size] }.distinct().sorted()
            var best = ok[0]
            for (t in ok) if (logits[t] > logits[best]) best = t
            out.add(best)
            if (best == tok.eosId) return alive.first { seqs[it].size == out.size }
            logits = step(intArrayOf(best), 0, 1, pos)
            pos++
        }
    }

    /** Pronunciation (anulm/inference/pron_score.py): after an audio [prefix] of [n] positions, feed the
     *  known sentence [gold] (its tokens, then EOS) and return, per gold token, log p(token) and
     *  log p(token) - log p(best token). The model is run once per gold token, as in greedy decoding. */
    fun scoreAfterEmbeds(prefix: FloatArray, n: Int, gold: IntArray): Pair<FloatArray, FloatArray> {
        var logits = FloatArray(0)
        var p = 0
        while (p < n) {
            val e = minOf(p + maxChunk, n)
            logits = stepEmbeds(prefix.copyOfRange(p * HIDDEN, e * HIDDEN), e - p, p)
            p = e
        }
        val lp = FloatArray(gold.size); val gop = FloatArray(gold.size)
        for ((i, g) in gold.withIndex()) {
            var mx = logits[0]
            for (v in logits) if (v > mx) mx = v
            var sum = 0.0
            for (v in logits) sum += Math.exp((v - mx).toDouble())
            val lse = mx + Math.log(sum).toFloat()
            lp[i] = logits[g] - lse
            gop[i] = logits[g] - mx
            if (i < gold.size - 1 && p < maxLen) { logits = step(intArrayOf(g), 0, 1, p); p++ }
        }
        return lp to gop
    }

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
