package ai.anulm.mobile

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.Dispatchers
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** Holds the model across screen rotations; one background thread owns the engine. */
class ChatViewModel(app: Application) : AndroidViewModel(app) {
    data class Msg(
        val id: Long,
        val user: Boolean,
        val text: String,
        val answer: Assistant.Answer? = null,
        val pending: Boolean = false,       // waiting for the first text
        val image: android.graphics.Bitmap? = null,   // a photo the user asked about
        val streaming: Boolean = false,
        val ms: Long = 0,
    )

    sealed interface Load {
        data object Loading : Load
        data class Ready(val loadMs: Long, val mb: Long, val passages: Int) : Load
        data class Missing(val path: String) : Load
        data class Failed(val error: String) : Load
    }

    private val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val stopFlag = AtomicBoolean(false)
    private var nextId = 0L

    var assistant: Assistant? = null; private set
    var load by mutableStateOf<Load>(Load.Loading); private set
    var busy by mutableStateOf(false); private set
    var lang by mutableStateOf("en")
    var selfTest by mutableStateOf<String?>(null); private set
    val messages = mutableStateListOf<Msg>()

    init { viewModelScope.launch { loadModel() } }

    private suspend fun loadModel() = withContext(worker) {
        val ctx = getApplication<Application>()
        try {
            val f = File(ctx.getExternalFilesDir(null), "anulm.pte")
            if (!f.exists()) { set { load = Load.Missing(f.absolutePath) }; return@withContext }
            val tok = BpeTokenizer(ctx.assets.open("tokenizer.json").bufferedReader().readText())
            val kb = Knowledge(ctx.assets.open("knowledge.json").bufferedReader().readText())
            var templates = mapOf("en" to "Question: {q}\nAnswer:", "hi" to "प्रश्न: {q}\nउत्तर:")
            File(f.parentFile, "anulm.json").takeIf { it.exists() }?.let {
                val t = JSONObject(it.readText()).getJSONObject("templates")
                templates = mapOf("en" to t.getString("en"), "hi" to t.getString("hi"))
            }
            val t0 = System.currentTimeMillis()
            val a = Assistant(AnuLMEngine(f.absolutePath, tok), kb, templates)
            val ms = System.currentTimeMillis() - t0
            assistant = a
            set { load = Load.Ready(ms, f.length() / 1_000_000, kb.passages.size) }
        } catch (e: Throwable) {
            set { load = Load.Failed(e.toString()) }
        }
    }

    private suspend fun set(block: () -> Unit) = withContext(Dispatchers.Main) { block() }

    private fun update(id: Long, f: (Msg) -> Msg) {
        val i = messages.indexOfFirst { it.id == id }
        if (i >= 0) messages[i] = f(messages[i])
    }

    fun ask(raw: String) {
        val q = raw.trim()
        val a = assistant ?: return
        if (q.isEmpty() || busy) return
        busy = true
        stopFlag.set(false)
        messages.add(Msg(nextId++, user = true, text = q))
        val id = nextId++
        messages.add(Msg(id, user = false, text = "", pending = true))
        viewModelScope.launch {
            val t0 = System.currentTimeMillis()
            val res = try {
                withContext(worker) {
                    a.answer(q, onPartial = { partial ->
                        viewModelScope.launch(Dispatchers.Main) {
                            update(id) { if (it.answer == null) it.copy(text = partial, pending = false, streaming = true) else it }
                        }
                    }, stop = { stopFlag.get() })
                }
            } catch (e: Throwable) {
                update(id) { it.copy(text = "Something went wrong: $e", pending = false, streaming = false) }
                busy = false
                return@launch
            }
            val ms = System.currentTimeMillis() - t0
            update(id) { it.copy(text = res.text, answer = res, pending = false, streaming = false, ms = ms) }
            busy = false
        }
    }

    fun stop() = stopFlag.set(true)

    // ---------------------------------------------------------------- voice and photos
    private val recorder = Recorder()
    var listening by mutableStateOf(false); private set
    /** The latest transcript for the input box, with a counter so the same words twice still land. */
    var heard by mutableStateOf<Pair<Long, String>?>(null); private set
    var hearing by mutableStateOf(false); private set
    var voiceNote by mutableStateOf<String?>(null)

    fun startListening() {
        if (busy || listening || assistant?.engine?.multimodal != true) return
        try { recorder.start(); listening = true; voiceNote = null } catch (e: Throwable) { voiceNote = e.message }
    }

    /** Stops the microphone and puts the transcript in the input box, for the user to check and send. */
    fun stopListening() {
        if (!listening) return
        listening = false
        val audio = recorder.stop()
        val a = assistant ?: return
        if (audio.size < Mel.RATE / 2) { voiceNote = if (lang == "hi") "बहुत छोटा — बटन दबाकर बोलें" else "Too short — hold on and speak"; return }
        busy = true; hearing = true
        viewModelScope.launch {
            val h = try { withContext(worker) { a.hear(audio) } } catch (e: Throwable) { null }
            hearing = false; busy = false
            if (h == null || h.text.isBlank()) voiceNote = if (lang == "hi") "समझ नहीं आया, फिर से बोलें" else "Didn't catch that, try again"
            else heard = (nextId++ to h.text)
        }
    }

    /** A photo, with an optional question from the input box: caption or short answer. */
    fun look(bitmap: android.graphics.Bitmap, question: String) {
        val a = assistant ?: return
        if (busy || !a.engine.multimodal) return
        busy = true
        val q = question.trim()
        messages.add(Msg(nextId++, user = true, text = q, image = bitmap))
        val id = nextId++
        messages.add(Msg(id, user = false, text = "", pending = true))
        viewModelScope.launch {
            val t0 = System.currentTimeMillis()
            try {
                val s = withContext(worker) { a.look(bitmap, q) }
                val lang = a.langOf(q.ifEmpty { "x" })
                val ans = Assistant.Answer(Assistant.Kind.LOOK, lang, s.text.ifBlank { "…" })
                update(id) { it.copy(text = ans.text, answer = ans, pending = false, ms = System.currentTimeMillis() - t0) }
            } catch (e: Throwable) {
                update(id) { it.copy(text = "Could not read the photo: $e", pending = false) }
            }
            busy = false
        }
    }

    fun clear() { if (!busy) messages.clear() }

    fun runSelfTest() {
        val a = assistant ?: return
        if (busy) return
        busy = true
        selfTest = "Running…"
        viewModelScope.launch {
            val (ok, report) = withContext(worker) { DevTools.selfTest(getApplication(), a) }
            selfTest = (if (ok) "All checks passed\n" else "SOME CHECKS FAILED\n") + report
            busy = false
        }
    }

    /** adb entry points run on the engine thread too. */
    fun runScript(name: String) = viewModelScope.launch {
        while (assistant == null && load is Load.Loading) kotlinx.coroutines.delay(200)
        val a = assistant ?: return@launch
        busy = true
        withContext(worker) { DevTools.runScript(getApplication(), a, name) }
        busy = false
    }

    fun runAsr(name: String) = viewModelScope.launch {
        while (assistant == null && load is Load.Loading) kotlinx.coroutines.delay(200)
        val a = assistant ?: return@launch
        busy = true
        withContext(worker) { DevTools.runAsr(getApplication(), a, name) }
        busy = false
    }

    fun runLook(name: String) = viewModelScope.launch {
        while (assistant == null && load is Load.Loading) kotlinx.coroutines.delay(200)
        val a = assistant ?: return@launch
        busy = true
        withContext(worker) { DevTools.runLook(getApplication(), a, name) }
        busy = false
    }

    override fun onCleared() {
        assistant?.engine?.close()
        worker.close()
    }
}
