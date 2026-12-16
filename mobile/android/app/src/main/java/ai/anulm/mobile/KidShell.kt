package ai.anulm.mobile

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBars
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * The kid app: onboarding, then the home for the child's class, subjects, chapters, progress, settings and the
 * "see it move" animations; Learn, Practice and the answer-sheet check (LearnUi.kt) and the chat (Ui.kt's AnuApp)
 * are places in it. Screens slide in from the right going deeper and back from the left.
 */
@Composable
fun KidApp(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    val nav = kid.nav
    // Work for the chat that needs the packs, which load with the model: done as soon as they are there.
    var pending by remember { mutableStateOf<(() -> Boolean)?>(null) }
    LaunchedEffect(vm.allPacks, pending) { pending?.let { if (it()) pending = null } }
    // Anything learned (Learn, Practice) counts as a study day in the calendar.
    val progressVersion by vm.progress.version.collectAsState()
    LaunchedEffect(progressVersion) { if (progressVersion > 0) kid.studied() }

    BackHandler(enabled = nav.canBack) { kid.back() }

    val actions = remember(vm, kid) { KidActions(vm, kid) { pending = it } }
    // A Surface, so every text gets the theme's colour on the dark theme too (not black on dark).
    androidx.compose.material3.Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        AnimatedContent(targetState = nav.top, label = "kid-nav", transitionSpec = {
            val fwd = NavState.depth(targetState) > NavState.depth(initialState) ||
                (NavState.depth(targetState) == NavState.depth(initialState) && kid.nav.forward)
            val d = 320
            (slideInHorizontally(tween(d)) { w -> if (fwd) w / 4 else -w / 4 } + fadeIn(tween(d)))
                .togetherWith(slideOutHorizontally(tween(d)) { w -> if (fwd) -w / 6 else w / 6 } + fadeOut(tween(d / 2)))
        }) { r ->
            when (r) {
                Route.Onboarding -> Onboarding(vm, kid, onDone = { p -> kid.finishOnboarding(p); vm.closeTutorial() })
                Route.Home -> KidHome(vm, kid, actions)
                is Route.Subject -> SubjectScreen(vm, kid, r.packId, actions)
                is Route.Chapter -> ChapterScreen(vm, kid, r.packId, r.no, actions)
                is Route.Progress -> ProgressScreen(vm, kid, r.packId)
                Route.Settings -> SettingsScreen(vm, kid)
                Route.Chat -> ChatPlace(vm, kid)
                is Route.Learn -> NeedsPack(vm, kid, r.packId) {
                    LearnScreen(vm, r.packId, r.no, lang, onClose = { kid.back() }, onPractice = { kid.replace(Route.Practice(r.packId, r.no)) })
                }
                is Route.Practice -> NeedsPack(vm, kid, r.packId) { PracticeScreen(vm, r.packId, r.no, lang, onClose = { kid.back() }) }
                is Route.SheetCheck -> NeedsPack(vm, kid, r.packId) { SheetCheckScreen(vm, r.packId, lang, onClose = { kid.back() }) }
                is Route.Scene -> ScenePlayer(vm, kid, r.packId, r.no, r.index)
            }
        }
    }
}

/** What the buttons on the kid screens do; one place, so home, subject and chapter screens agree. */
class KidActions(private val vm: ChatViewModel, private val kid: KidViewModel, private val later: ((() -> Boolean)?) -> Unit) {
    /** A fresh free chat: no subject, no demo. */
    fun askAnything() {
        if (!vm.busy) { vm.closeDemo(); vm.closeScope(); vm.clear() }
        kid.go(Route.Chat)
    }
    /** Scan a page, check a copy, the voice tutor: the chat's input bar owns the camera and the microphone. */
    fun chatTool(req: String) {
        if (!vm.busy) { vm.closeScope() }
        vm.studyRequest = req
        kid.go(Route.Chat)
    }
    fun subjectChat(packId: String) {
        kid.go(Route.Chat)
        later { if (vm.pack(packId) != null) { vm.openSubjectChat(packId); true } else false }
    }
    fun chapterChat(packId: String, no: Int) {
        kid.studied(packId, no, "chat")
        kid.go(Route.Chat)
        later { if (vm.pack(packId) != null) { vm.openChapterChat(packId, no); true } else false }
    }
    fun learn(packId: String, no: Int) { kid.studied(packId, no, "learn"); kid.go(Route.Learn(packId, no)) }
    fun practice(packId: String, no: Int?) { kid.studied(packId, no ?: 0, "practice"); kid.go(Route.Practice(packId, no)) }
    fun sheet(packId: String) { kid.studied(); kid.go(Route.SheetCheck(packId)) }
    fun scene(packId: String, no: Int, i: Int = 0) { kid.studied(packId, no, "scene"); kid.go(Route.Scene(packId, no, i)) }
    fun chapter(packId: String, no: Int) { kid.markOpened(packId, no); kid.go(Route.Chapter(packId, no)) }
}

/** The chat (Ui.kt) with a kid top bar over it: back goes to the kid screens; the chat keeps its state. */
@Composable
private fun ChatPlace(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    Column(Modifier.fillMaxSize()) {
        if (kid.nav.canBack) KidTopBar(vm.scope ?: vm.demo?.titleIn(lang) ?: tr(lang, "Ask anything", "कुछ भी पूछो"), lang,
            onBack = { vm.speaker.stop(); kid.back() }, emoji = "💬")
        // The bar above already took the status bar's room, so the chat's own top bar does not add it again.
        Box(Modifier.weight(1f).then(if (kid.nav.canBack) Modifier.consumeWindowInsets(WindowInsets.statusBars) else Modifier)) { AnuApp(vm) }
    }
}

/** Learn, Practice and the sheet check need the subject's pack, which loads with the model: wait for it here. */
@Composable
private fun NeedsPack(vm: ChatViewModel, kid: KidViewModel, packId: String, content: @Composable () -> Unit) {
    if (vm.pack(packId) != null) { content(); return }
    val lang = vm.lang
    Column(Modifier.fillMaxSize()) {
        KidTopBar(kid.subject(packId)?.title(lang) ?: "", lang, onBack = { kid.back() }, emoji = kid.subject(packId)?.style?.emoji)
        Column(Modifier.fillMaxSize().padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Spacer(Modifier.height(60.dp))
            Text("📚", fontSize = 64.sp)
            Spacer(Modifier.height(16.dp))
            when (vm.load) {
                is ChatViewModel.Load.Missing, is ChatViewModel.Load.Failed -> {
                    val t = tr(lang, "First the study helper needs its model. Open the chat to get it.", "पहले पढ़ाई के साथी का मॉडल चाहिए। उसे लेने के लिए चैट खोलो।")
                    Text(t, style = MaterialTheme.typography.titleMedium.fit(t), textAlign = TextAlign.Center)
                    Spacer(Modifier.height(16.dp))
                    TextButton(onClick = { kid.go(Route.Chat) }) { Text(tr(lang, "Open the chat", "चैट खोलो")) }
                }
                else -> {
                    val t = tr(lang, "Getting your book ready…", "तुम्हारी किताब तैयार हो रही है…")
                    Text(t, style = MaterialTheme.typography.titleMedium.fit(t), textAlign = TextAlign.Center)
                    Spacer(Modifier.height(20.dp))
                    LinearProgressIndicator(Modifier.fillMaxWidth(0.6f))
                }
            }
        }
    }
}
