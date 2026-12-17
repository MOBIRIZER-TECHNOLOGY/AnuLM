package ai.anulm.mobile

import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.VolumeOff
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material3.Icon
import android.annotation.SuppressLint
import android.webkit.JavascriptInterface
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView

/**
 * "See it move": a chapter's live animations, drawn by the offline engine (assets/anim/engine.html) step by step,
 * each step's line shown and (with the sound on) read aloud. The child can pause, go back, go on and replay in the
 * engine's own buttons, and pick another of the chapter's scenes above it.
 */
@Composable
fun ScenePlayer(vm: ChatViewModel, kid: KidViewModel, packId: String, no: Int, start: Int) {
    val lang = vm.lang
    if (!kid.loaded) return
    val scenes = Anim.forChapter(packId, no)
    val s = kid.subject(packId)
    if (scenes.isEmpty() || s == null) { LaunchedEffect(Unit) { kid.back() }; return }
    var i by remember { mutableIntStateOf(start.coerceIn(0, scenes.size - 1)) }
    val prefs = androidx.compose.ui.platform.LocalContext.current.getSharedPreferences(SceneSound.PREFS, 0)
    // the sound switch is remembered: a child who turned the voice off does not get it back on the next scene
    var sound by remember { mutableStateOf(prefs.getBoolean(SceneSound.KEY, true) && !SceneSound.debugMute) }
    val party = rememberCelebrator()
    val st = s.style
    val speakNow by rememberUpdatedState<(String) -> Unit> { text -> if (sound && text.isNotBlank()) vm.speaker.speak(SPEAK_ID, text, lang) }
    DisposableEffect(Unit) { onDispose { vm.speaker.stop() } }

    Box(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize()) {
            KidTopBar(s.chapter(no)?.title(lang) ?: s.title(lang), lang, onBack = { kid.back() }, subject = st) {
                IconButton(onClick = { sound = !sound; prefs.edit().putBoolean(SceneSound.KEY, sound).apply(); if (!sound) vm.speaker.stop() }, Modifier.size(48.dp)) {
                    Icon(if (sound) Icons.AutoMirrored.Rounded.VolumeUp else Icons.AutoMirrored.Rounded.VolumeOff,
                        if (sound) tr(lang, "Sound on", "आवाज़ चालू") else tr(lang, "Sound off", "आवाज़ बंद"))
                }
            }
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 14.dp)) {
                // wraps instead of scrolling: the last chip was cut at the edge ("समान f")
                @OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)
                if (scenes.size > 1) androidx.compose.foundation.layout.FlowRow(Modifier.padding(vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    for ((k, sc) in scenes.withIndex()) {
                        val on = k == i
                        StatChip(sc.emoji, sc.title(lang), if (on) Color(st.color) else soft(st.color), if (on) Color.White else onSoft(st.color)) { vm.speaker.stop(); i = k }
                    }
                }
                Spacer(Modifier.height(6.dp))
                SceneView(scenes[i].json(lang), Modifier.fillMaxWidth().height(420.dp).shadow(6.dp, RoundedCornerShape(24.dp)).clip(RoundedCornerShape(24.dp)).background(Color.White),
                    onStep = { _, _, text -> speakNow(text) }, onDone = { party.fire(CelebrateKind.STAR) })
                Spacer(Modifier.height(14.dp))
                val tip = tr(lang, "Tip: the big button stops and starts it; the arrows go back and on; the round arrow plays it again.",
                    "सुझाव: बड़ा बटन रोकता और चलाता है; तीर पीछे-आगे ले जाते हैं; गोल तीर फिर से चलाता है।")
                Text(tip, style = MaterialTheme.typography.bodySmall.fit(tip), color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(12.dp))
                BigButton("💬", tr(lang, "Ask about this chapter", "इस अध्याय पर पूछो"), {
                    vm.speaker.stop(); kid.go(Route.Chat)
                    if (vm.pack(packId) != null) vm.openChapterChat(packId, no, intro = false)
                }, bg = soft(st.color), fg = onSoft(st.color))
                Spacer(Modifier.height(16.dp))
                Spacer(Modifier.navigationBarsPadding())
            }
        }
        CelebrationHost(party)
    }
}

private const val SPEAK_ID = -7700L

/** The animations' narration switch, kept between scenes; [debugMute] is set by a debug intent (MainActivity). */
object SceneSound {
    const val PREFS = "anulm_ui"
    const val KEY = "scene_sound"
    @Volatile var debugMute = false
}

/**
 * The engine in a WebView: plays [scene] once loaded and again whenever it changes. Network loads are blocked (the
 * engine is one local file). [onStep] and [onDone] come back on the main thread.
 */
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun SceneView(scene: String, modifier: Modifier = Modifier, onStep: (Int, Int, String) -> Unit = { _, _, _ -> }, onDone: () -> Unit = {}) {
    val step by rememberUpdatedState(onStep)
    val done by rememberUpdatedState(onDone)
    val holder = remember { arrayOfNulls<WebView>(1) }
    val ready = remember { mutableStateOf(false) }
    AndroidView(factory = { ctx ->
        WebView(ctx).apply {
            // fill the box Compose gives it: with the default wrap-content size the page's 100% height is 0 and the
            // engine (picture on top, buttons at the bottom) has nowhere to lay out
            layoutParams = android.view.ViewGroup.LayoutParams(android.view.ViewGroup.LayoutParams.MATCH_PARENT, android.view.ViewGroup.LayoutParams.MATCH_PARENT)
            settings.javaScriptEnabled = true
            settings.blockNetworkLoads = true
            settings.allowContentAccess = false
            setBackgroundColor(android.graphics.Color.WHITE)
            val main = android.os.Handler(android.os.Looper.getMainLooper())
            addJavascriptInterface(object {
                @JavascriptInterface fun onStep(i: Int, n: Int, text: String) { main.post { step(i, n, text) } }
                @JavascriptInterface fun onDone() { main.post { done() } }
            }, "AnuAnim")
            webViewClient = object : WebViewClient() {
                override fun onPageFinished(v: WebView, url: String) { ready.value = true }
            }
            loadUrl("file:///android_asset/anim/engine.html")
            holder[0] = this
        }
    }, modifier = modifier, onRelease = { it.destroy() })
    LaunchedEffect(scene, ready.value) {
        if (ready.value) holder[0]?.evaluateJavascript("play(${org.json.JSONObject.quote(scene)})", null)
    }
}
