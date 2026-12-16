package ai.anulm.mobile

import com.k2fsa.sherpa.onnx.EndpointConfig
import com.k2fsa.sherpa.onnx.EndpointRule
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineStream
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import java.io.File

/**
 * [AsrEngine] on sherpa-onnx's OnlineRecognizer (official k2-fsa AAR, static-link-onnxruntime variant),
 * loading the indic-lekhan Hindi files from [dir] by path (not from assets: they are downloaded).
 *
 * Kept outside src/main so the app builds without the dependency; app/build.gradle.kts adds this folder
 * together with the AAR (docs/REVIEW_indic_lekhan_asr.md, "Integration").
 *
 * Endpoint rule 2 (0.8 s of silence after some words) is set for [StreamingAsr.useEngineEndpoint]; the
 * hands-free loop normally lets [Vad] end the turn instead.
 */
class SherpaEngine(dir: File, threads: Int = 2) : AsrEngine {
    init {
        val gone = IndicLekhanFiles.missing(dir)
        require(gone.isEmpty()) { "Hindi speech files missing: $gone" }
    }

    private val rec = OnlineRecognizer(
        assetManager = null,
        config = OnlineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = StreamingAsr.RATE, featureDim = 80),
            modelConfig = OnlineModelConfig(
                transducer = OnlineTransducerModelConfig(
                    encoder = File(dir, IndicLekhanFiles.ENCODER).path,
                    decoder = File(dir, IndicLekhanFiles.DECODER).path,
                    joiner = File(dir, IndicLekhanFiles.JOINER).path,
                ),
                tokens = File(dir, IndicLekhanFiles.TOKENS).path,
                numThreads = threads,
                provider = "cpu",
            ),
            endpointConfig = EndpointConfig(
                rule1 = EndpointRule(false, 2.4f, 0.0f),
                rule2 = EndpointRule(true, 0.8f, 0.0f),
                rule3 = EndpointRule(false, 0.0f, 20.0f),
            ),
            enableEndpoint = true,
            decodingMethod = "greedy_search",
        ),
    )

    override fun newStream(): AsrStream = Stream(rec.createStream(""))

    override fun close() = rec.release()

    private inner class Stream(private val s: OnlineStream) : AsrStream {
        override fun accept(x: FloatArray, n: Int) =
            s.acceptWaveform(if (n == x.size) x else x.copyOf(n), StreamingAsr.RATE)

        override fun decode() { while (rec.isReady(s)) rec.decode(s) }

        override fun text(): String = rec.getResult(s).text

        override fun isEndpoint(): Boolean = rec.isEndpoint(s)

        override fun finish() {
            s.acceptWaveform(FloatArray(StreamingAsr.RATE * 66 / 100), StreamingAsr.RATE)   // 0.66 s tail
            s.inputFinished()
            decode()
        }

        override fun close() = s.release()
    }
}
