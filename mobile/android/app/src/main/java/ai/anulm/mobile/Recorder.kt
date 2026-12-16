package ai.anulm.mobile

import ai.anulm.sdk.Mel

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.concurrent.thread

/** 16 kHz mono microphone capture, at most 30 s (the speech encoder's window). Nothing is saved.
 *  [onLevel] gets the loudness every 0.1 s (0..1, for the wave on screen); [onEnd] is called once
 *  when the person has spoken and then been quiet for 1.2 s, or said nothing for 8 s. */
class Recorder {
    private var rec: AudioRecord? = null
    private var worker: Thread? = null
    @Volatile private var running = false
    private val samples = ArrayList<ShortArray>()

    @SuppressLint("MissingPermission")          // the UI asks for RECORD_AUDIO before calling this
    fun start(onLevel: (Float) -> Unit = {}, onEnd: () -> Unit = {}) {
        val min = AudioRecord.getMinBufferSize(Mel.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val r = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, Mel.RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(min, Mel.RATE / 5 * 2))
        check(r.state == AudioRecord.STATE_INITIALIZED) { "microphone unavailable" }
        samples.clear()
        rec = r
        running = true
        r.startRecording()
        worker = thread(name = "mic") {
            var total = 0
            val limit = Mel.RATE * 30
            var noise = 0.0; var chunks = 0; var spoke = false; var quiet = 0; var ended = false
            while (running && total < limit) {
                val buf = ShortArray(Mel.RATE / 10)
                val n = r.read(buf, 0, buf.size)
                if (n <= 0) continue
                synchronized(samples) { samples.add(buf.copyOf(n)) }; total += n
                var e = 0.0
                for (i in 0 until n) { val v = buf[i] / 32768.0; e += v * v }
                val db = 10 * kotlin.math.log10(e / n + 1e-10)
                chunks++
                // The first 0.3 s set the room's noise floor; speech is 12 dB above it.
                noise = if (chunks <= 3) (if (chunks == 1) db else minOf(noise, db)) else noise
                onLevel(((db + 60) / 50).coerceIn(0.0, 1.0).toFloat())
                if (chunks <= 3) continue
                if (db > noise + 12 && db > -55) { spoke = true; quiet = 0 } else if (spoke) quiet++
                if (!ended && ((spoke && quiet >= 12) || (!spoke && chunks >= 80))) { ended = true; onEnd() }
            }
        }
    }

    /** Stops and returns the audio as floats in [-1, 1]. */
    fun stop(): FloatArray {
        running = false
        worker?.join(1000)
        rec?.run { stop(); release() }
        rec = null
        val parts = synchronized(samples) { samples.toList() }
        val out = FloatArray(parts.sumOf { it.size })
        var i = 0
        for (p in parts) for (s in p) out[i++] = s / 32768f
        return out
    }
}
