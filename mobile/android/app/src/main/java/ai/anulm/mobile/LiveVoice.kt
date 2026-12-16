package ai.anulm.mobile

import ai.anulm.sdk.Mel

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import kotlin.concurrent.thread

/**
 * The microphone of the hands-free voice loop: open the whole time, like a phone call. The voice-call
 * source with the phone's echo canceller and noise suppressor, so the answer being read aloud is mostly
 * taken out of what the microphone hears; [Vad] finds each utterance. Nothing is saved.
 *
 * [onStart]: someone began speaking (the loop stops the voice reading an answer: barge-in).
 * [onUtterance]: what they said, once they paused. [onLevel]: loudness for the wave, every 0.1 s.
 * [phoneTalking] says whether the phone is reading an answer: a barge-in then needs a clearer voice.
 * [paused] (while the model thinks) drops audio.
 */
class LiveVoice(
    private val onStart: () -> Unit,
    private val onUtterance: (FloatArray) -> Unit,
    private val onLevel: (Float) -> Unit = {},
) {
    private var rec: AudioRecord? = null
    private var aec: AcousticEchoCanceler? = null
    private var ns: NoiseSuppressor? = null
    @Volatile private var running = false
    @Volatile var paused = false
    /** True while the phone reads an answer aloud (asked every 0.1 s). */
    var phoneTalking: () -> Boolean = { false }
    private val vad = Vad()
    private var worker: Thread? = null

    val echoCancel: Boolean get() = aec?.enabled == true

    @SuppressLint("MissingPermission")          // the UI asks for RECORD_AUDIO first
    fun start() {
        if (running) return
        val min = AudioRecord.getMinBufferSize(Mel.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val r = AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, Mel.RATE, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(min, Mel.RATE / 5 * 2))
        check(r.state == AudioRecord.STATE_INITIALIZED) { "microphone unavailable" }
        if (AcousticEchoCanceler.isAvailable()) aec = AcousticEchoCanceler.create(r.audioSessionId)?.apply { enabled = true }
        if (NoiseSuppressor.isAvailable()) ns = NoiseSuppressor.create(r.audioSessionId)?.apply { enabled = true }
        rec = r; running = true; vad.reset()
        r.startRecording()
        worker = thread(name = "live-mic") {
            val buf = ShortArray(Mel.RATE / 10)
            val f = FloatArray(buf.size)
            while (running) {
                val n = r.read(buf, 0, buf.size)
                if (n <= 0) continue
                if (paused) { vad.reset(); onLevel(0f); continue }
                for (i in 0 until n) f[i] = buf[i] / 32768f
                vad.strict = phoneTalking()
                for (e in vad.feed(f, n)) when (e) {
                    is Vad.Event.Start -> onStart()
                    is Vad.Event.End -> if (SpeechGate.hasSpeech(e.audio)) onUtterance(e.audio)
                }
                onLevel(vad.level)
            }
        }
    }

    fun stop() {
        running = false
        worker?.join(1000); worker = null
        rec?.run { runCatching { stop() }; release() }; rec = null
        aec?.release(); aec = null; ns?.release(); ns = null
    }
}
