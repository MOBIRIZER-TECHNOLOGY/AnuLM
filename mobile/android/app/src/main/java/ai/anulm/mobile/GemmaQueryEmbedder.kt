package ai.anulm.mobile

import ai.anulm.sdk.rag.QueryEmbedder

/**
 * The app's EmbeddingGemma ([Embedder], ONNX Runtime) as the SDK's [QueryEmbedder], so the SDK's pack store
 * (ai.anulm.sdk.rag.PackStore) can search by meaning without depending on ONNX Runtime. The SDK adds the pack's
 * query prompt ("task: search result | query: {query}") before calling [embed], so this passes text through.
 * Not thread-safe, like [Embedder]: search from one worker thread.
 */
class GemmaQueryEmbedder(private val e: Embedder) : QueryEmbedder, AutoCloseable {
    override val modelSha256: String get() = Embedder.MODEL_SHA256
    override fun embed(text: String): FloatArray = e.embed(text)
    override fun close() = e.close()

    companion object {
        /** Null when ONNX Runtime or the model files are missing: the SDK then searches by words and says so. */
        fun open(ctx: android.content.Context): GemmaQueryEmbedder? = Embedder.open(ctx)?.let { GemmaQueryEmbedder(it) }
    }
}
