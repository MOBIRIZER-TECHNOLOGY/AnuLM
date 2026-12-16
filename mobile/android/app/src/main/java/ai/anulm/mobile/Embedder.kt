package ai.anulm.mobile

import java.io.File
import java.nio.LongBuffer

/**
 * EmbeddingGemma (onnx-community/embeddinggemma-300m-ONNX, onnx/model_q4.onnx, 197 MB) on the phone's CPU
 * through ONNX Runtime, for meaning search in the study packs (StudyPack.searchHybrid).
 *
 * Files, in [dir] (default: the app's external files folder /embeddinggemma/, put there by a download like the
 * main model's, never in the APK): model_q4.onnx, model_q4.onnx_data (ONNX Runtime finds it next to the model),
 * tokenizer.model. One text at a time, no padding: input_ids and attention_mask (int64, [1, n]); the output
 * `sentence_embedding` [1, 768] is already mean-pooled, projected and L2-normalised.
 *
 * ONNX Runtime is called by reflection so the app still compiles while
 * `implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")` is not in build.gradle.kts; without
 * it [open] returns null and the packs fall back to keyword search. With the dependency, the reflective calls
 * are the plain Java API: OrtEnvironment.getEnvironment(), env.createSession(path, SessionOptions),
 * OnnxTensor.createTensor(env, LongBuffer, long[]), session.run(Map) -> Result.get(name).get().getValue().
 * Not thread-safe: call from one worker thread (the assistant's).
 *
 * Licence: Gemma Terms of Use (gemma.ai/resources/terms); the app must show the notice in [NOTICE].
 */
class Embedder private constructor(
    private val tok: GemmaTokenizer, private val env: Any, private val session: Any, val dir: File,
) : AutoCloseable {
    private val cEnv = Class.forName("ai.onnxruntime.OrtEnvironment")
    private val cTensor = Class.forName("ai.onnxruntime.OnnxTensor")
    private val createTensor = cTensor.getMethod("createTensor", cEnv, LongBuffer::class.java, LongArray::class.java)
    private val run = session.javaClass.getMethod("run", Map::class.java)

    /** The model's 768-number, L2-normalised vector for [text] (a prompt is added by [query], not here). */
    fun embed(text: String): FloatArray {
        var ids = tok.encode(text)
        if (ids.size > MAX_TOKENS) ids = ids.copyOf(MAX_TOKENS).also { it[MAX_TOKENS - 1] = GemmaTokenizer.EOS }
        val shape = longArrayOf(1, ids.size.toLong())
        val inp = createTensor.invoke(null, env, LongBuffer.wrap(LongArray(ids.size) { ids[it].toLong() }), shape) as AutoCloseable
        val mask = createTensor.invoke(null, env, LongBuffer.wrap(LongArray(ids.size) { 1L }), shape) as AutoCloseable
        try {
            val res = run.invoke(session, mapOf("input_ids" to inp, "attention_mask" to mask)) as AutoCloseable
            res.use {
                val opt = res.javaClass.getMethod("get", String::class.java).invoke(res, "sentence_embedding") as java.util.Optional<*>
                val v = opt.get()
                @Suppress("UNCHECKED_CAST")
                return (v.javaClass.getMethod("getValue").invoke(v) as Array<FloatArray>)[0]
            }
        } finally { inp.close(); mask.close() }
    }

    /** A student's question as a search vector, with the model card's query prompt. */
    fun query(q: String, prompt: String = PROMPT_QUERY): FloatArray = embed(prompt.replace("{query}", q))

    override fun close() { (session as AutoCloseable).close() }

    companion object {
        const val DIR = "embeddinggemma"
        const val MODEL = "model_q4.onnx"
        const val TOKENIZER = "tokenizer.model"
        const val PROMPT_QUERY = "task: search result | query: {query}"
        const val MAX_TOKENS = 512
        /** sha256 of onnx/model_q4.onnx at revision 5090578d; a pack's vectors are used only with this model. */
        const val MODEL_SHA256 = "ad1dfee81a70f7944b9b9d1cc6e48075b832881cf33fab2f2b248be78f3f0043"
        const val NOTICE = "Meaning search uses EmbeddingGemma by Google. Gemma is provided under and subject to the " +
            "Gemma Terms of Use found at gemma.ai/resources/terms"

        /** ONNX Runtime is in the app (the gradle dependency was added). */
        fun runtimeAvailable(): Boolean = runCatching { Class.forName("ai.onnxruntime.OrtEnvironment") }.isSuccess

        /** The three files are in [dir]. */
        fun present(dir: File): Boolean = listOf(MODEL, MODEL + "_data", TOKENIZER).all { File(dir, it).isFile }

        /** The embedder, or null when ONNX Runtime or a model file is missing or the model will not load. */
        fun open(dir: File, threads: Int = 4): Embedder? {
            if (!runtimeAvailable() || !present(dir)) return null
            return runCatching {
                val tok = GemmaTokenizer.read(File(dir, TOKENIZER).readBytes())
                val cEnv = Class.forName("ai.onnxruntime.OrtEnvironment")
                val cOpts = Class.forName("ai.onnxruntime.OrtSession\$SessionOptions")
                val env = cEnv.getMethod("getEnvironment").invoke(null)!!
                val opts = cOpts.getConstructor().newInstance()
                cOpts.getMethod("setIntraOpNumThreads", Int::class.javaPrimitiveType).invoke(opts, threads)
                val session = cEnv.getMethod("createSession", String::class.java, cOpts).invoke(env, File(dir, MODEL).path, opts)!!
                Embedder(tok, env, session, dir)
            }.onFailure { android.util.Log.w("Embedder", "EmbeddingGemma did not load", it) }.getOrNull()
        }

        fun open(ctx: android.content.Context): Embedder? = open(File(ctx.getExternalFilesDir(null), DIR))
    }
}
