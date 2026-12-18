package ai.anulm.mobile

import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Chat
import androidx.compose.material.icons.automirrored.rounded.MenuBook
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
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
    // Free questions are answered from the child's class books (all books when the class has none yet), not from
    // another class's book that happens to share a word.
    LaunchedEffect(kid.profile.classNo, kid.subjects, kid.loaded) {
        if (kid.loaded && !kid.devChat) vm.setClassPacks(kid.classSubjects.map { it.packId }.toSet().ifEmpty { kid.subjects.map { it.packId }.toSet() }.ifEmpty { null })
    }

    LaunchedEffect(kid.profile.readAloud, kid.devChat) { vm.readAloud = kid.profile.readAloud && !kid.devChat }
    LaunchedEffect(kid.profile.voiceSpeed, kid.profile.classNo) { vm.speaker.rate = kid.profile.speechRate() }

    val actions = remember(vm, kid) { KidActions(vm, kid) { pending = it } }
    // a screen read aloud by "फिर सुनाओ" stops when the child goes to another screen
    LaunchedEffect(nav.top) { if (vm.speaker.speaking == SCREEN_SPEECH) vm.speaker.stop() }
    // A Surface, so every text gets the theme's colour on the dark theme too (not black on dark).
    androidx.compose.runtime.CompositionLocalProvider(LocalReplay provides vm.speaker) {
    androidx.compose.material3.Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
      Column(Modifier.fillMaxSize()) {
        AnimatedContent(modifier = Modifier.weight(1f), targetState = nav.top, label = "kid-nav", transitionSpec = {
            val fwd = NavState.depth(targetState) > NavState.depth(initialState) ||
                (NavState.depth(targetState) == NavState.depth(initialState) && kid.nav.forward)
            val d = 320
            (slideInHorizontally(tween(d)) { w -> if (fwd) w / 4 else -w / 4 } + fadeIn(tween(d)))
                .togetherWith(slideOutHorizontally(tween(d)) { w -> if (fwd) -w / 6 else w / 6 } + fadeOut(tween(d / 2)))
        }) { r ->
            when (r) {
                Route.Onboarding -> Onboarding(vm, kid, onDone = { p -> kid.finishOnboarding(p); vm.closeTutorial() })
                Route.Home -> KidHome(vm, kid, actions)
                Route.Check -> CheckScreen(vm, kid, actions)
                Route.Me -> MeScreen(vm, kid)
                is Route.Subject -> SubjectScreen(vm, kid, r.packId, actions)
                is Route.Chapter -> ChapterScreen(vm, kid, r.packId, r.no, actions)
                is Route.Progress -> ProgressScreen(vm, kid, r.packId)
                Route.Settings -> SettingsScreen(vm, kid)
                Route.Memory -> MemoryScreen(vm, kid)
                Route.English -> EnglishScreen(vm, kid)
                Route.Todo -> TodoScreen(vm, kid)
                Route.Chat -> ChatPlace(vm, kid)
                is Route.Learn -> NeedsPack(vm, kid, r.packId) {
                    LearnScreen(vm, r.packId, r.no, lang, onClose = { kid.back() }, onPractice = { kid.replace(Route.Practice(r.packId, r.no)) },
                        onScene = if (Anim.forChapter(r.packId, r.no).isNotEmpty()) { { actions.scene(r.packId, r.no) } } else null)
                }
                is Route.Practice -> NeedsPack(vm, kid, r.packId) { PracticeScreen(vm, r.packId, r.no, lang, onClose = { kid.back() }) }
                is Route.SheetCheck -> NeedsPack(vm, kid, r.packId) { SheetCheckScreen(vm, r.packId, lang, onClose = { kid.back() }) }
                is Route.Scene -> ScenePlayer(vm, kid, r.packId, r.no, r.index)
            }
        }
        // the four bottom tabs (UI point 8), on the four tab screens only: deeper screens keep the whole height
        if (nav.top in NavState.TABS && !kid.devChat) KidTabBar(nav.top, lang) { r -> vm.speaker.stop(); kid.tab(r) }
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
        later { if (vm.pack(packId) != null) { vm.openSubjectChat(packId, intro = false); true } else false }
    }
    fun chapterChat(packId: String, no: Int) {
        kid.studied(packId, no, "chat")
        kid.go(Route.Chat)
        later { if (vm.pack(packId) != null) { vm.openChapterChat(packId, no, intro = false); true } else false }
    }
    fun learn(packId: String, no: Int) { kid.studied(packId, no, "learn"); kid.go(Route.Learn(packId, no)) }
    fun practice(packId: String, no: Int?) { kid.studied(packId, no ?: 0, "practice"); kid.go(Route.Practice(packId, no)) }
    fun sheet(packId: String) { kid.studied(); kid.go(Route.SheetCheck(packId)) }
    fun scene(packId: String, no: Int, i: Int = 0) { kid.studied(packId, no, "scene"); kid.go(Route.Scene(packId, no, i)) }
    fun chapter(packId: String, no: Int) { kid.markOpened(packId, no); kid.go(Route.Chapter(packId, no)) }
}

/** The chat (Ui.kt) under the kid top bar: back goes to the kid screens; the chat keeps its state. Its new-chat and
 *  menu buttons sit in the same bar; an empty chat suggests questions on the open chapter or subject. */
@Composable
private fun ChatPlace(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    if (!kid.nav.canBack) { AnuApp(vm); return }
    val suggest = remember(lang, vm.scopePack, vm.scopeChapter, vm.allPacks, kid.subjects, kid.profile.classNo) { KidSuggest.questions(vm, kid, lang) }
    AnuApp(vm, kidBar = { actions ->
        KidTopBar(vm.scope ?: vm.demo?.titleIn(lang) ?: tr(lang, "Ask anything", "कुछ भी पूछो"), lang,
            onBack = { vm.speaker.stop(); kid.back() }, icon = Icons.AutoMirrored.Rounded.Chat, subject = vm.scopePack?.let { kid.subject(it)?.style },
            say = vm.messages.lastOrNull { !it.user && !it.pending }?.let { m -> m.answer?.text?.ifBlank { null } ?: m.text }?.ifBlank { null } ?: tr(lang, "Ask anything: type, speak, or take a photo.", "कुछ भी पूछो: लिखकर, बोलकर या फ़ोटो से।"),
            actions = actions)
    }, suggest = suggest)
}

/** Questions a child can tap in an empty chat: on the open chapter's topics, the open subject's chapters, or one
 *  topic from each subject of the class. Short, in the screen's language, and askable of the book packs. */
object KidSuggest {
    fun questions(vm: ChatViewModel, kid: KidViewModel, lang: String): List<String> {
        val pack = vm.scopePack
        val no = vm.scopeChapter
        // a topic inside an English sentence: "Tell me about poles of a magnet" (not "Poles"; "DNA" stays)
        fun about(t: String) = tr(lang, "Tell me about ${if (t.length > 1 && t[1].isLowerCase()) t.replaceFirstChar { it.lowercaseChar() } else t}", "$t के बारे में बताओ")
        fun explain(t: String) = tr(lang, "Explain $t in simple words", "$t आसान शब्दों में समझाओ")
        if (pack != null) {
            val chs = vm.chapters(pack)
            if (no != null) {
                val ch = chs.firstOrNull { it.no == no } ?: return emptyList()
                val topics = (if (lang == "hi") ch.topicsHi else ch.topics).ifEmpty { ch.topics }.filter { it.isNotBlank() }.distinct()
                return (topics.take(2).map { about(it) } + explain(ch.title(lang)) +
                    tr(lang, "Give me an example from ${ch.title(lang)}", "${ch.title(lang)} का एक उदाहरण दो")).distinct().take(4)
            }
            return chs.take(4).map { explain(it.title(lang)) }
        }
        return kid.classSubjects.ifEmpty { kid.subjects }.mapNotNull { s -> s.chapters.firstOrNull()?.let { ch -> ch.topics(lang).firstOrNull()?.let { about(it) } ?: explain(ch.title(lang)) } }.take(4)
    }
}

/** Learn, Practice and the sheet check need the subject's pack, which loads with the model: wait for it here. */
@Composable
private fun NeedsPack(vm: ChatViewModel, kid: KidViewModel, packId: String, content: @Composable () -> Unit) {
    if (vm.pack(packId) != null) { content(); return }
    val lang = vm.lang
    Column(Modifier.fillMaxSize()) {
        KidTopBar(kid.subject(packId)?.title(lang) ?: "", lang, onBack = { kid.back() }, subject = kid.subject(packId)?.style)
        Column(Modifier.fillMaxSize().padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Spacer(Modifier.height(60.dp))
            val st = kid.subject(packId)?.style
            Box(Modifier.size(112.dp).clip(CircleShape).background(if (st != null) subjectBrush(st) else androidx.compose.ui.graphics.SolidColor(MaterialTheme.colorScheme.primary)),
                contentAlignment = Alignment.Center) {
                Icon(Icons.AutoMirrored.Rounded.MenuBook, null, tint = Color.White, modifier = Modifier.size(56.dp))
            }
            Spacer(Modifier.height(20.dp))
            when (vm.load) {
                is ChatViewModel.Load.Missing, is ChatViewModel.Load.Failed -> {
                    val t = tr(lang, "First the study helper needs its model. Open the chat to get it.", "पहले पढ़ाई के साथी का मॉडल चाहिए। उसे लेने के लिए चैट खोलो।")
                    Text(t, style = MaterialTheme.typography.titleMedium.fit(t), textAlign = TextAlign.Center)
                    Spacer(Modifier.height(16.dp))
                    // a real button (it was a small text link): this is the only way on from here
                    Button(onClick = { kid.go(Route.Chat) }, Modifier.heightIn(min = 56.dp).fillMaxWidth(0.8f), shape = RoundedCornerShape(28.dp)) {
                        Icon(Icons.AutoMirrored.Rounded.Chat, null); Spacer(Modifier.width(10.dp))
                        val b = tr(lang, "Open the chat", "चैट खोलो")
                        Text(b, style = MaterialTheme.typography.titleMedium.fit(b))
                    }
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
