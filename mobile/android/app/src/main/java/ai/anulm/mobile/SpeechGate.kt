package ai.anulm.mobile

import ai.anulm.sdk.Mel

import kotlin.math.log10

/**
 * Is there speech in a recording, and where to cut a long one. Port of mobile/speech/speech_gate.py.
 *
 * Without this check the model writes a sentence for silence or steady noise (the stress test
 * got Hindi sentences from 3 s of silence and from 3 s of hiss). Speech rises and falls; silence
 * and hiss are flat. So: frame loudness every 20 ms, and speech means the loudest 5% of frames
 * are above -60 dBFS and at least 12 dB louder than the quietest 10%.
 *
 * Recordings over 15 s are cut at the quietest moment between 8 s and 15 s, so each piece ends in a
 * pause; the model lost many words past about 20 s on the phone.
 */
object SpeechGate {
    private const val FRAME = 320                 // 20 ms at 16 kHz
    private const val LOUD_DB = -60.0
    private const val RANGE_DB = 12.0
    private const val MAX_S = 15.0
    private const val MIN_S = 8.0
    private const val SMOOTH = 15                 // frames = 0.3 s

    fun frameDb(x: FloatArray, from: Int = 0, to: Int = x.size): DoubleArray {
        val n = maxOf(0, (to - from - FRAME) / FRAME + 1)
        return DoubleArray(n) { f ->
            var e = 0.0
            val s = from + f * FRAME
            for (i in s until s + FRAME) e += x[i].toDouble() * x[i]
            10 * log10(e / FRAME + 1e-10)
        }
    }

    private fun pct(sorted: DoubleArray, p: Double) = sorted[minOf(sorted.size - 1, (p * sorted.size).toInt())]

    fun hasSpeech(x: FloatArray, from: Int = 0, to: Int = x.size): Boolean {
        val db = frameDb(x, from, to).sortedArray()
        if (db.size < 10) return false
        val hi = pct(db, 0.95); val lo = pct(db, 0.10)
        return hi > LOUD_DB && hi - lo >= RANGE_DB
    }

    /** Sample ranges [start, end) of at most 15 s, cut at pauses. */
    fun split(x: FloatArray): List<IntRange> {
        val n = x.size
        if (n <= MAX_S * Mel.RATE) return listOf(0 until n)
        val db = frameDb(x)
        val sm = DoubleArray(db.size) { i ->
            val a = maxOf(0, i - SMOOTH / 2); val b = minOf(db.size, i + SMOOTH / 2 + 1)
            var s = 0.0
            for (j in a until b) s += db[j]
            s / (b - a)
        }
        val out = ArrayList<IntRange>()
        var start = 0
        while (n - start > MAX_S * Mel.RATE) {
            val a = (start + (MIN_S * Mel.RATE).toInt()) / FRAME
            val b = minOf((start + (MAX_S * Mel.RATE).toInt()) / FRAME, sm.size)
            var best = a
            for (i in a until b) if (sm[i] < sm[best]) best = i
            val cut = best * FRAME + FRAME / 2
            out.add(start until cut)
            start = cut
        }
        out.add(start until n)
        return out
    }
}
