package ai.anulm.mobile

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.concurrent.thread

/** 16 kHz mono microphone capture, at most 30 s (the speech encoder's window). Nothing is saved. */
class Recorder {
    private var rec: AudioRecord? = null
    private var worker: Thread? = null
    @Volatile private var running = false
    private val samples = ArrayList<ShortArray>()

    @SuppressLint("MissingPermission")          // the UI asks for RECORD_AUDIO before calling this
    fun start() {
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
            while (running && total < limit) {
                val buf = ShortArray(Mel.RATE / 10)
                val n = r.read(buf, 0, buf.size)
                if (n > 0) { synchronized(samples) { samples.add(buf.copyOf(n)) }; total += n }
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
