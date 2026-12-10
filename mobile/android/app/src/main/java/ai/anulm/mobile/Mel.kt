package ai.anulm.mobile

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Whisper's log-mel features, as faster-whisper's FeatureExtractor computes them (the model's
 * speech projector was trained on those): 16 kHz audio + 160 zero samples, reflect-padded STFT
 * (400-point periodic Hann, hop 160), power, 80 Slaney mel filters, log10, floor at max - 8,
 * then (x + 4) / 4. The last STFT frame is dropped, as there. The phone's audio_encoder takes a
 * multiple of 8 frames, so the last 0-7 frames (at most 70 ms) are dropped after the floor.
 */
object Mel {
    const val N_MELS = 80
    const val RATE = 16000
    private const val N_FFT = 400
    private const val HOP = 160
    private const val BINS = N_FFT / 2 + 1
    const val MAX_FRAMES = 3000                 // 30 s, the encoder's window

    private val window = FloatArray(N_FFT) { (0.5 - 0.5 * cos(2 * PI * it / N_FFT)).toFloat() }
    private val cosT = FloatArray(N_FFT) { cos(2 * PI * it / N_FFT).toFloat() }
    private val sinT = FloatArray(N_FFT) { sin(2 * PI * it / N_FFT).toFloat() }
    private val filters: Array<FloatArray> = melFilters()

    private fun melFilters(): Array<FloatArray> {
        val fftFreqs = DoubleArray(BINS) { it * RATE.toDouble() / N_FFT }
        val maxMel = 45.245640471924965
        val fSp = 200.0 / 3
        val minLogMel = 1000.0 / fSp
        val logStep = ln(6.4) / 27.0
        val freqs = DoubleArray(N_MELS + 2) {
            val m = maxMel * it / (N_MELS + 1)
            if (m >= minLogMel) 1000.0 * exp(logStep * (m - minLogMel)) else fSp * m
        }
        return Array(N_MELS) { i ->
            val enorm = 2.0 / (freqs[i + 2] - freqs[i])
            FloatArray(BINS) { k ->
                val lower = -(freqs[i] - fftFreqs[k]) / (freqs[i + 1] - freqs[i])
                val upper = (freqs[i + 2] - fftFreqs[k]) / (freqs[i + 2] - freqs[i + 1])
                (max(0.0, min(lower, upper)) * enorm).toFloat()
            }
        }
    }

    /** Returns (features 80 x frames row-major, frames), frames a multiple of 8. */
    fun logMel(audio: FloatArray): Pair<FloatArray, Int> {
        val x = audio.copyOf(audio.size + HOP)                       // faster-whisper's padding=160
        val pad = N_FFT / 2
        val n = x.size
        val padded = FloatArray(n + 2 * pad) { j ->
            val i = j - pad
            when {
                i < 0 -> x[-i]                                        // numpy "reflect": no edge repeat
                i >= n -> x[2 * n - 2 - i]
                else -> x[i]
            }
        }
        val total = 1 + (padded.size - N_FFT) / HOP - 1               // drop the last frame
        val frames = min(total, MAX_FRAMES)
        val spec = Array(N_MELS) { FloatArray(frames) }
        val buf = FloatArray(N_FFT)
        val power = FloatArray(BINS)
        var top = Float.NEGATIVE_INFINITY
        for (f in 0 until frames) {
            val s = f * HOP
            for (i in 0 until N_FFT) buf[i] = padded[s + i] * window[i]
            for (k in 0 until BINS) {
                var re = 0f; var im = 0f; var idx = 0
                for (i in 0 until N_FFT) {
                    re += buf[i] * cosT[idx]; im -= buf[i] * sinT[idx]
                    idx += k; if (idx >= N_FFT) idx -= N_FFT
                }
                power[k] = re * re + im * im
            }
            for (m in 0 until N_MELS) {
                val w = filters[m]
                var acc = 0f
                for (k in 0 until BINS) acc += w[k] * power[k]
                val v = log10(max(acc, 1e-10f))
                spec[m][f] = v
                if (v > top) top = v
            }
        }
        val keep = frames / 8 * 8
        val out = FloatArray(N_MELS * keep)
        for (m in 0 until N_MELS) for (f in 0 until keep) out[m * keep + f] = (max(spec[m][f], top - 8f) + 4f) / 4f
        return out to keep
    }

    /** A 16-bit PCM WAV file -> mono float samples at 16 kHz (other rates are resampled linearly). */
    fun readWav(file: File): FloatArray {
        val b = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        require(b.getInt(0) == 0x46464952 && b.getInt(8) == 0x45564157) { "${file.name} is not a WAV file" }
        var p = 12
        var channels = 1; var rate = RATE; var bits = 16
        var data: Pair<Int, Int>? = null
        while (p + 8 <= b.limit()) {
            val id = b.getInt(p); val size = b.getInt(p + 4)
            if (id == 0x20746d66) {                                   // "fmt "
                require(b.getShort(p + 8).toInt() == 1) { "${file.name}: only PCM WAV is supported" }
                channels = b.getShort(p + 10).toInt(); rate = b.getInt(p + 12); bits = b.getShort(p + 22).toInt()
            } else if (id == 0x61746164) {                            // "data"
                data = (p + 8) to min(size, b.limit() - p - 8)
                break
            }
            p += 8 + size + (size and 1)
        }
        require(bits == 16) { "${file.name}: only 16-bit WAV is supported" }
        val (start, len) = data ?: error("${file.name}: no data chunk")
        val n = len / 2 / channels
        val mono = FloatArray(n) { i ->
            var acc = 0f
            for (c in 0 until channels) acc += b.getShort(start + 2 * (i * channels + c)) / 32768f
            acc / channels
        }
        return resample(mono, rate)
    }

    fun resample(x: FloatArray, rate: Int): FloatArray {
        if (rate == RATE || x.isEmpty()) return x
        val n = (x.size.toLong() * RATE / rate).toInt()
        return FloatArray(n) { i ->
            val t = i.toDouble() * rate / RATE
            val j = t.toInt().coerceAtMost(x.size - 1)
            val fr = (t - j).toFloat()
            x[j] * (1 - fr) + x[min(j + 1, x.size - 1)] * fr
        }
    }
}
