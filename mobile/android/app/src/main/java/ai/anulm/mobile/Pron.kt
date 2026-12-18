package ai.anulm.mobile

import kotlin.math.sqrt

/**
 * Pronunciation step 1, the twin of anulm/inference/pron_score.py: how well each word of a known
 * sentence was said, from AnuLM's own ear, with no training. The engine feeds the audio, then the
 * target sentence, and reports log p of every target token (AnuLMEngine.scoreAfterEmbeds); here those
 * are grouped into words and a word is flagged when its score is below [THRESHOLD] (chosen on
 * speechocean762's train half, logs/pron/choice.json; reported once on its test half).
 * Pauses come from the waveform alone.
 */
object Pron {
    /** Feature and threshold picked on speechocean762 train (experiments/pron/eval_so762.py,
     *  logs/pron/choice.json, 18 Dec): mean log p per word, flagged below -6.2 = 1 good word in 10 sent back. */
    var FEATURE = "lp"
    var THRESHOLD = -6.2f

    data class Word(val w: String, val lp: Float, val lpMin: Float, val gop: Float) {
        fun value(feature: String = FEATURE) = when (feature) { "lp_min" -> lpMin; "gop" -> gop; else -> lp }
        val weak get() = value() < THRESHOLD
    }

    data class Result(val words: List<Word>, val pauses: Int, val longestPause: Float, val speechS: Float) {
        /** 0-100: share of the sentence's words said clearly. */
        val percent get() = if (words.isEmpty()) 0 else 100 * words.count { !it.weak } / words.size
    }

    private val WORD = Regex("[a-z0-9']+")

    /** The sentence as the ear was trained on it: lowercase words, letters, digits and apostrophes. */
    fun wordsOf(text: String): List<String> = WORD.findAll(text.lowercase()).map { it.value }.toList()

    /** Per-token scores -> per-word scores; [lens] is the token count of each word. */
    fun group(words: List<String>, lens: List<Int>, lp: FloatArray, gop: FloatArray): List<Word> {
        var k = 0
        return words.zip(lens).map { (w, n) ->
            val a = lp.copyOfRange(k, k + n); val g = gop.copyOfRange(k, k + n); k += n
            Word(w, a.average().toFloat(), a.min(), g.average().toFloat())
        }
    }

    data class Pauses(val count: Int, val longest: Float, val speechS: Float)

    /** Silences of [minPause] s or more inside the speech (not before or after), from 20 ms frame energy. */
    fun pauses(audio: FloatArray, rate: Int = 16000, frame: Float = 0.02f, minPause: Float = 0.3f): Pauses {
        val n = (rate * frame).toInt()
        val frames = audio.size / n
        if (frames == 0) return Pauses(0, 0f, 0f)
        val rms = FloatArray(frames) { f -> var s = 0.0; for (i in f * n until (f + 1) * n) s += audio[i] * audio[i]; sqrt(s / n + 1e-12).toFloat() }
        val sorted = rms.sorted()
        val pos = (frames - 1) * 0.10                       // numpy.percentile(rms, 10), linear
        val lo = pos.toInt(); val hi = minOf(lo + 1, frames - 1)
        val p10 = (sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)).toFloat()
        val thr = maxOf(p10 * 3, sorted.last() * 0.05f)
        val sp = rms.indices.filter { rms[it] > thr }
        if (sp.isEmpty()) return Pauses(0, 0f, 0f)
        var count = 0; var longest = 0f
        for (i in 1 until sp.size) {
            val gap = (sp[i] - sp[i - 1] - 1) * frame
            if (gap >= minPause - 1e-6f) { count++; if (gap > longest) longest = gap }
        }
        return Pauses(count, longest, (sp.last() - sp.first() + 1) * frame)
    }
}
