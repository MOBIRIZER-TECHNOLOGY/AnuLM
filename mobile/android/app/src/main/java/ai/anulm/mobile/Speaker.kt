package ai.anulm.mobile

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.Locale

/**
 * Reads answers aloud with the phone's own text-to-speech engine (Google's, or the maker's). Only
 * voices installed on the phone are used: an engine may otherwise choose a "server" voice, which
 * sends the text to the internet (Google's does for Hindi when the Hindi voice is not downloaded).
 * Hindi answers use a hi-IN voice and English ones en-IN, then any English voice.
 */
class Speaker(ctx: Context, private val onFail: (lang: String) -> Unit = {}) {
    private val main = Handler(Looper.getMainLooper())
    @Volatile private var ready = false
    @Volatile private var speakingLang = "en"
    /** The message being read now, for the stop button. */
    var speaking by mutableStateOf<Long?>(null); private set
    var available by mutableStateOf(true); private set
    /** Speech rate, 1 = the voice's normal (UI point 19: the child's chosen speed, Profile.speechRate). */
    @Volatile var rate = 1f
    /** The word being spoken now, as the voice says it: (message id, word, a counter that moves on every word), for
     *  the karaoke highlight (UI point 18). Null when nothing is spoken. Engines that do not report word ranges
     *  leave it null; the text is then read without a highlight, as before. */
    var word by mutableStateOf<Spoken?>(null); private set
    class Spoken(val id: Long, val word: String, val n: Int)
    private var wordN = 0
    /** The text of each utterance, to cut the word out of a reported range. */
    private val said = java.util.concurrent.ConcurrentHashMap<String, String>()

    private val tts: TextToSpeech = TextToSpeech(ctx.applicationContext) { status ->
        ready = status == TextToSpeech.SUCCESS
        main.post { available = ready }
    }.also { t ->
        t.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String) {}
            override fun onRangeStart(id: String, start: Int, end: Int, frame: Int) {
                val t = said[id] ?: return
                val base = id.substringBefore('.').toLongOrNull() ?: return
                if (start < 0 || end > t.length || start >= end) return
                val w = t.substring(start, end)
                main.post { if (speaking == base) word = Spoken(base, w, ++wordN) }
            }
            // Utterance ids: "<message id>" and, for parts queued later, "<message id>.<n>". The message is
            // being spoken until the last of its parts is done.
            override fun onDone(id: String) {
                synthDone.remove(id)?.invoke(true)
                outstanding.remove(id)
                said.remove(id)
                val base = id.substringBefore('.')
                main.post { if (speaking?.toString() == base && outstanding.none { it.substringBefore('.') == base }) { speaking = null; word = null } }
            }
            // A voice listed as on the phone whose data was never downloaded fails here (Google's
            // Hindi voices do): the person is told how to add it, nothing goes to the network.
            @Suppress("OVERRIDE_DEPRECATION") override fun onError(id: String) { onError(id, TextToSpeech.ERROR) }
            override fun onError(id: String, code: Int) {
                synthDone.remove(id)?.let { it(false); return }
                val l = speakingLang; onDone(id); main.post { onFail(l) } }
            override fun onStop(id: String, interrupted: Boolean) { onDone(id) }
        })
    }

    /** An installed, offline voice for the language, best match first; null if the phone has none. */
    fun voiceFor(lang: String): Voice? {
        val offline = (try { tts.voices } catch (e: Throwable) { null } ?: return null).filter { v ->
            !v.isNetworkConnectionRequired && TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in v.features
        }
        val wanted = if (lang == "hi") listOf("hi-IN", "hi") else listOf("en-IN", "en-GB", "en-US", "en")
        for (tag in wanted) {
            val want = Locale.forLanguageTag(tag)
            offline.filter { v -> v.locale.language == want.language && (want.country.isEmpty() || v.locale.country == want.country) }
                .minByOrNull { it.latency }?.let { return it }
        }
        return null
    }

    /** Plain words: no markdown marks, links or code fences, which voices read out as symbols. */
    fun clean(text: String): String = text
        .replace(Regex("```[\\s\\S]*?```"), " ")
        .replace(Regex("https?://\\S+"), " ")
        .replace(Regex("[*_#`>|]+"), " ")
        .replace(Regex("\\s+"), " ").trim()

    companion object {
        /** A spoken answer to a spoken question: its first two sentences, at most ~220 characters,
         *  cut at a sentence end (। . ! ?). Listening is harder than reading; the screen has the rest. */
        fun brief(text: String): String {
            val parts = Regex("""(?<=[।.!?])\s+""").split(text.trim()).filter { it.isNotBlank() }
            val out = StringBuilder()
            for (p in parts) {
                if (out.isNotEmpty() && (out.length + p.length > 220 || out.count { it in "।.!?" } >= 2)) break
                if (out.isNotEmpty()) out.append(' ')
                out.append(p)
            }
            return out.toString().ifEmpty { text }
        }
    }

    private val synthDone = java.util.concurrent.ConcurrentHashMap<String, (Boolean) -> Unit>()

    /** Speaks [text] into a WAV [file] instead of the speaker (the demo's "child asking aloud"), with the same
     *  offline voice; false when there is no voice for the language or the engine fails. */
    suspend fun synthesize(text: String, lang: String, file: java.io.File): Boolean {
        if (!ready) return false
        val voice = voiceFor(lang) ?: return false
        val id = "synth.${System.nanoTime()}"
        return kotlinx.coroutines.withTimeoutOrNull(20_000) {
            kotlinx.coroutines.suspendCancellableCoroutine { cont ->
                synthDone[id] = { ok -> if (cont.isActive) cont.resumeWith(Result.success(ok)) }
                cont.invokeOnCancellation { synthDone.remove(id) }
                tts.voice = voice
                @Suppress("DEPRECATION")
                val params = android.os.Bundle().apply {
                    putString(TextToSpeech.Engine.KEY_FEATURE_NETWORK_SYNTHESIS, "false")
                    putString(TextToSpeech.Engine.KEY_FEATURE_EMBEDDED_SYNTHESIS, "true")
                }
                if (tts.synthesizeToFile(clean(text), params, file, id) != TextToSpeech.SUCCESS) synthDone.remove(id)?.invoke(false)
            }
        } ?: false
    }

    /** Reads [text] for message [id]; false when there is no voice for the language. */
    fun speak(id: Long, text: String, lang: String): Boolean {
        if (!ready) return false
        val voice = voiceFor(lang) ?: return false
        tts.voice = voice
        tts.setSpeechRate(rate)
        val say = clean(text).take(TextToSpeech.getMaxSpeechInputLength() - 1)
        if (say.isEmpty()) return false
        speaking = id
        word = null
        speakingLang = lang
        outstanding.clear(); outstanding.add(id.toString())
        said.clear(); said[id.toString()] = say
        @Suppress("DEPRECATION")   // older engines read these; newer ones go by the voice chosen above
        val params = android.os.Bundle().apply {    // never the network voice, even as a fallback
            putString(TextToSpeech.Engine.KEY_FEATURE_NETWORK_SYNTHESIS, "false")
            putString(TextToSpeech.Engine.KEY_FEATURE_EMBEDDED_SYNTHESIS, "true")
        }
        tts.speak(say, TextToSpeech.QUEUE_FLUSH, params, id.toString())
        return true
    }

    /** Queues [text] after what message [id] is saying now (the rest of an answer whose first sentence
     *  was read while the model was still writing); starts it fresh when nothing of [id] is playing. */
    fun speakMore(id: Long, text: String, lang: String): Boolean {
        if (speaking != id) return speak(id, text, lang)
        val say = clean(text).take(TextToSpeech.getMaxSpeechInputLength() - 1)
        if (say.isEmpty()) return false
        val uid = "$id.${++part}"
        outstanding.add(uid)
        said[uid] = say
        @Suppress("DEPRECATION")
        val params = android.os.Bundle().apply {
            putString(TextToSpeech.Engine.KEY_FEATURE_NETWORK_SYNTHESIS, "false")
            putString(TextToSpeech.Engine.KEY_FEATURE_EMBEDDED_SYNTHESIS, "true")
        }
        tts.speak(say, TextToSpeech.QUEUE_ADD, params, uid)
        return true
    }
    private val outstanding = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()
    private var part = 0

    fun stop() { outstanding.clear(); said.clear(); tts.stop(); speaking = null; word = null }

    fun shutdown() { tts.stop(); tts.shutdown() }
}
