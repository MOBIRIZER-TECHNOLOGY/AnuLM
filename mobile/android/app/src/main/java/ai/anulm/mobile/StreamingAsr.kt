package ai.anulm.mobile

import java.io.File

/**
 * Streaming speech-to-text for Hindi hands-free turns: the indic-lekhan Zipformer transducer run by
 * sherpa-onnx (see docs/REVIEW_indic_lekhan_asr.md). The words come while the child speaks, so when
 * [Vad] says the utterance ended, the transcript is already there; the model's own ear ([Assistant.hear])
 * must first hear the whole clip (about 2 s on the OPPO for a 7 s question, about 10 s on the emulator).
 *
 * Hindi script only: English or Hinglish speech comes out as Devanagari nonsense, so English and mixed
 * turns stay on [Assistant.hear] ([AsrRoute]).
 *
 * This file is plain Kotlin and builds without sherpa-onnx; [AsrEngine] is the seam. The sherpa-onnx
 * engine is `SherpaEngine` in `src/sherpa/java` (added to the build only with the dependency), tests use a
 * fake.
 *
 * Use from the microphone thread (LiveVoice), in this order:
 *  - [feed] every chunk read from the microphone, speech or not: while idle only the last [preMs] are
 *    kept, so the first sounds before [Vad.Event.Start] are not lost;
 *  - [begin] on [Vad.Event.Start]: the kept audio is fed, then every chunk is decoded as it arrives and
 *    [onPartial] gets the text so far whenever it changes;
 *  - [end] on [Vad.Event.End]: flushes the last chunk and returns the final text (also to [onFinal]);
 *  - [cancel] when the utterance is dropped without an End (Vad's steady-noise rule, barge-in off, pause).
 * With [useEngineEndpoint] the recogniser's own end-of-speech rule may also finish an utterance first.
 * Decoding runs on the calling thread: about 2 % of real time on a PC core (640 ms model), so a 100 ms
 * microphone chunk costs a few ms there and an estimated 10-30 ms on a phone core.
 */
interface AsrEngine : AutoCloseable {
    fun newStream(): AsrStream
}

interface AsrStream : AutoCloseable {
    /** 16 kHz mono samples in [-1, 1]: the first [n] of [x]. */
    fun accept(x: FloatArray, n: Int)
    /** Runs the model on whatever full chunks are waiting. */
    fun decode()
    /** The text so far, raw (may carry the language token). */
    fun text(): String
    /** The engine's own end-of-speech rule fired. */
    fun isEndpoint(): Boolean
    /** No more audio: pads the tail so the last chunk is decoded, then decodes it. */
    fun finish()
}

class StreamingAsr(
    private val engine: AsrEngine,
    private val onPartial: (String) -> Unit = {},
    private val onFinal: (String) -> Unit = {},
    private val preMs: Int = 500,
    private val maxMs: Int = 20_000,
    private val useEngineEndpoint: Boolean = false,
) : AutoCloseable {
    private val ring = FloatArray(preMs * RATE / 1000)
    private var ringFill = 0
    private var ringPos = 0
    private var stream: AsrStream? = null
    private var lastPartial = ""
    private var fedMs = 0L
    /** Total decode time of the current utterance, for the LIVE timing log line. */
    var decodeMs = 0L; private set
    /** Audio milliseconds heard when the first word appeared in the current utterance (-1: none yet). */
    var firstWordAtMs = -1L; private set

    val active: Boolean get() = stream != null

    fun feed(x: FloatArray, n: Int = x.size) {
        val s = stream
        if (s == null) { keep(x, n); return }
        val t0 = System.nanoTime()
        s.accept(x, n)
        s.decode()
        decodeMs += (System.nanoTime() - t0) / 1_000_000
        fedMs += n * 1000L / RATE
        val t = clean(s.text())
        if (t != lastPartial) {
            if (firstWordAtMs < 0 && t.isNotEmpty()) firstWordAtMs = fedMs
            lastPartial = t; onPartial(t)
        }
        if (fedMs >= maxMs || (useEngineEndpoint && t.isNotEmpty() && s.isEndpoint())) end()
    }

    /** 16-bit PCM, as AudioRecord reads it. */
    fun feed(pcm: ShortArray, n: Int = pcm.size) {
        val f = FloatArray(n)
        for (i in 0 until n) f[i] = pcm[i] / 32768f
        feed(f, n)
    }

    fun begin() {
        if (stream != null) return
        val s = engine.newStream()
        stream = s; lastPartial = ""; fedMs = 0; decodeMs = 0; firstWordAtMs = -1
        if (ringFill > 0) {
            val pre = FloatArray(ringFill)
            val start = (ringPos - ringFill + ring.size) % ring.size
            for (i in 0 until ringFill) pre[i] = ring[(start + i) % ring.size]
            ringFill = 0; ringPos = 0
            feed(pre, pre.size)
        }
    }

    /** Final text of the utterance ("" when nothing was recognised or nothing had begun). */
    fun end(): String {
        val s = stream ?: return ""
        val t0 = System.nanoTime()
        s.finish()
        decodeMs += (System.nanoTime() - t0) / 1_000_000
        val t = clean(s.text())
        s.close(); stream = null
        onFinal(t)
        return t
    }

    fun cancel() {
        stream?.close(); stream = null; ringFill = 0; ringPos = 0
    }

    override fun close() { cancel(); engine.close() }

    private fun keep(x: FloatArray, n: Int) {
        if (ring.isEmpty()) return
        for (i in 0 until n) { ring[ringPos] = x[i]; ringPos = (ringPos + 1) % ring.size }
        ringFill = minOf(ring.size, ringFill + n)
    }

    companion object {
        const val RATE = 16_000
        private val LANG = Regex("""^\s*<?(hi|ta|te|ur)>\s*""")

        /** The recogniser's text for the screen and the model: the language token taken off (sherpa-onnx
         *  2.0.4 prints `<hi>` as "hi>"), spaces collapsed. */
        fun clean(raw: String): String = raw.replace(LANG, "").trim().split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")

        /** Shown in the app's About / licences screen (CC BY 4.0 asks for credit and the licence link). */
        const val ATTRIBUTION =
            "Hindi speech recognition: indic-lekhan by Henil1 (https://huggingface.co/Henil1/indic-lekhan), " +
            "licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); int8 640 ms files used unchanged. " +
            "Trained on AI4Bharat IndicVoices, Kathbath and Shrutilipi (CC BY 4.0). " +
            "Run with sherpa-onnx (k2-fsa, Apache-2.0) and ONNX Runtime (Microsoft, MIT)."
    }
}

/** Which recogniser hears a hands-free turn. */
/** Native libraries we add (sherpa-onnx, ONNX Runtime) crash in their static set-up when an arm64 app runs
 *  through an x86 emulator's arm translation (seen 2026-12-16: SIGSEGV in libsherpa-onnx-jni.so's constructors,
 *  which no try/catch can stop). On such a device they are never loaded: the model's ear and keyword search stay. */
object NativeGuard {
    val translated: Boolean
        get() = android.os.Build.SUPPORTED_ABIS.firstOrNull()?.startsWith("x86") == true
}

object AsrRoute {
    enum class Lang { HINDI, ENGLISH, MIXED }

    /** Streaming only for Hindi, and only when its files are ready; English and Hinglish keep the
     *  model's own ear, which writes both scripts. */
    fun streaming(lang: Lang, filesReady: Boolean): Boolean = lang == Lang.HINDI && filesReady
}

/** Where the downloaded recogniser files live, and whether they are complete. The files come from
 *  assets/asr_manifest.json through the SDK's ModelDownloader (checksummed, resumable), like the main
 *  model, into no-backup private storage. */
object IndicLekhanFiles {
    const val MANIFEST = "asr_manifest.json"
    const val ENCODER = "encoder.int8.onnx"
    const val DECODER = "decoder.int8.onnx"
    const val JOINER = "joiner-hi.int8.onnx"
    const val TOKENS = "tokens.txt"
    val NAMES = listOf(ENCODER, DECODER, JOINER, TOKENS)

    /** `File(ctx.noBackupFilesDir, DIR)` on the phone. */
    const val DIR = "asr_hi"

    fun missing(dir: File): List<String> = NAMES.filter { !File(dir, it).isFile || File(dir, it).length() == 0L }
}
