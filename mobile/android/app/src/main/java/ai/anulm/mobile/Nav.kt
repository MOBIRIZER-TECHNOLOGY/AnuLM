package ai.anulm.mobile

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Where the kid app is. The chat (Ui.kt's AnuApp) is one of the places, not the whole app. */
sealed interface Route {
    data object Onboarding : Route
    data object Home : Route
    /** "जाँचो" tab (UI point 8): copy check, page scan and answer-sheet check in one place (CheckScreen.kt). */
    data object Check : Route
    /** "मेरा" tab: progress, tasks, what the app remembers, settings (CheckScreen.kt). */
    data object Me : Route
    data class Subject(val packId: String) : Route
    data class Chapter(val packId: String, val no: Int) : Route
    /** Progress of one subject, or of every subject of the class when [packId] is null. */
    data class Progress(val packId: String? = null) : Route
    data object Settings : Route
    /** "What I remember": the facts the child told and the study diary, to see and delete (MemoryScreen.kt). */
    data object Memory : Route
    /** "English सीखो": spoken English practice for Hindi speakers (EnglishScreen.kt). */
    data object English : Route
    /** "मेरे काम": to-do lists on the phone (TodoScreen.kt). */
    data object Todo : Route
    /** The chat screen (free questions, page scan, copy check, voice tutor, a subject's or chapter's chat). */
    data object Chat : Route
    data class Learn(val packId: String, val no: Int) : Route
    data class Practice(val packId: String, val no: Int?) : Route
    data class SheetCheck(val packId: String) : Route
    /** "See it move": the chapter's live animations, starting at scene [index]. */
    data class Scene(val packId: String, val no: Int, val index: Int = 0) : Route
}

/** A back stack, immutable, so the moves are tested on the PC; [forward] says which way the last move went (the
 *  slide animation follows it). */
data class NavState(val stack: List<Route>, val forward: Boolean = true) {
    val top: Route get() = stack.last()
    val canBack: Boolean get() = stack.size > 1

    /** Opens [r] on top; going to the screen already open does nothing; going Home clears the stack. */
    fun go(r: Route): NavState = when {
        r == top -> this
        r == Route.Home -> NavState(listOf(Route.Home), forward = false)
        else -> NavState(stack.filter { it != r } + r, forward = true)
    }

    /** A bottom tab (UI point 8): home alone, or home under the tab, so back from a tab goes home and back again
     *  closes the app. The slide follows the tabs' order. */
    fun tab(r: Route): NavState {
        if (r == top) return this
        val from = TABS.indexOf(stack.lastOrNull { it in TABS } ?: Route.Home)
        val to = TABS.indexOf(r).coerceAtLeast(0)
        return NavState(if (r == Route.Home) listOf(Route.Home) else listOf(Route.Home, r), forward = to > from)
    }

    /** One step back, or null at the root (the activity then closes as usual). */
    fun back(): NavState? = if (canBack) NavState(stack.dropLast(1), forward = false) else null

    /** Swaps the open screen for [r] (the next animation in a row, onboarding done → home). */
    fun replace(r: Route): NavState = NavState(stack.dropLast(1) + r, forward = true)

    companion object {
        /** The four bottom tabs, in order: पढ़ो, जाँचो, बोलो, मेरा. */
        val TABS: List<Route> = listOf(Route.Home, Route.Check, Route.English, Route.Me)
        /** The first screen: the chat alone for adb test runs and `--es open tutorial` (as before the kid app); the
         *  chat over home when opened to listen (Quick Settings tile); onboarding the first time; else home. */
        fun start(onboarded: Boolean, devChat: Boolean, voice: Boolean = false): NavState = when {
            devChat -> NavState(listOf(Route.Chat))
            !onboarded -> NavState(listOf(Route.Onboarding))
            voice -> NavState(listOf(Route.Home, Route.Chat))
            else -> NavState(listOf(Route.Home))
        }
        /** A route from debug text: home, subject:<pack>, chapter:<pack>:<no>, progress[:<pack>], settings,
         *  scene:<pack>:<no>[:<i>], chat, onboarding, learn:<pack>:<no>, practice:<pack>:<no>; null if not understood. */
        fun route(spec: String): Route? {
            val p = spec.trim().split(':')
            fun n(i: Int) = p.getOrNull(i)?.toIntOrNull()
            return when (p[0]) {
                "home" -> Route.Home
                "check" -> Route.Check
                "me" -> Route.Me
                "onboarding" -> Route.Onboarding
                "settings" -> Route.Settings
                "memory" -> Route.Memory
                "english" -> Route.English
                "todo" -> Route.Todo
                "chat" -> Route.Chat
                "progress" -> Route.Progress(p.getOrNull(1))
                "subject" -> p.getOrNull(1)?.let { Route.Subject(it) }
                "chapter" -> p.getOrNull(1)?.let { id -> n(2)?.let { Route.Chapter(id, it) } }
                "learn" -> p.getOrNull(1)?.let { id -> n(2)?.let { Route.Learn(id, it) } }
                "practice" -> p.getOrNull(1)?.let { id -> Route.Practice(id, n(2)) }
                "sheet" -> p.getOrNull(1)?.let { Route.SheetCheck(it) }
                "scene" -> p.getOrNull(1)?.let { id -> n(2)?.let { Route.Scene(id, it, n(3) ?: 0) } }
                else -> null
            }
        }

        /** The text for [r] that [route] reads back (the back stack is kept this way when Android ends the app in
         *  the background). */
        fun spec(r: Route): String = when (r) {
            Route.Home -> "home"
            Route.Check -> "check"
            Route.Me -> "me"
            Route.Onboarding -> "onboarding"
            Route.Settings -> "settings"
            Route.Memory -> "memory"
            Route.English -> "english"
            Route.Todo -> "todo"
            Route.Chat -> "chat"
            is Route.Progress -> if (r.packId == null) "progress" else "progress:${r.packId}"
            is Route.Subject -> "subject:${r.packId}"
            is Route.Chapter -> "chapter:${r.packId}:${r.no}"
            is Route.Learn -> "learn:${r.packId}:${r.no}"
            is Route.Practice -> if (r.no == null) "practice:${r.packId}" else "practice:${r.packId}:${r.no}"
            is Route.SheetCheck -> "sheet:${r.packId}"
            is Route.Scene -> "scene:${r.packId}:${r.no}:${r.index}"
        }

        /** A saved back stack read back; null if empty or any part is not understood (then the app starts afresh). */
        fun restore(specs: List<String>?): NavState? {
            val rs = specs?.map { route(it) ?: return null }?.takeIf { it.isNotEmpty() } ?: return null
            return NavState(rs, forward = false)
        }

        /** Depth for the slide direction: deeper screens come in from the right. */
        fun depth(r: Route): Int = when (r) {
            Route.Onboarding, Route.Home, Route.Check, Route.Me -> 0
            is Route.Subject, is Route.Progress, Route.Settings, Route.Chat, Route.English, Route.Todo -> 1
            is Route.Chapter, Route.Memory -> 2
            else -> 3
        }
    }
}

/**
 * The kid app's state: the profile, the subjects on the phone and where the child is. Lives as long as the
 * activity (survives turning the phone). The model, chat and study logic stay in [ChatViewModel].
 */
class KidViewModel(app: Application, private val saved: androidx.lifecycle.SavedStateHandle) : AndroidViewModel(app) {
    val store = ProfileStore(PrefsKeyValue.of(app))
    var profile by mutableStateOf(store.load()); private set
    var subjects by mutableStateOf<List<KidSubject>>(emptyList()); private set
    var loaded by mutableStateOf(false); private set
    private var navState by mutableStateOf(NavState(listOf(Route.Home)))
    /** Where the child is. Every move is also written to the saved state, so a screen comes back after Android ends
     *  the app in the background (a swipe from recents or a force stop starts at home, as it should). */
    var nav: NavState
        get() = navState
        private set(n) { navState = n; saved[NAV_KEY] = ArrayList(n.stack.map(NavState::spec)) }
    private var started = false
    /** Study days, re-read after [studied] so the streak chip moves at once. */
    var days by mutableStateOf(store.studiedDays()); private set

    init {
        viewModelScope.launch {
            val s = withContext(Dispatchers.IO) { runCatching { KidCatalog.load(getApplication()) }.getOrDefault(emptyList()) }
            subjects = s; loaded = true
        }
    }

    /** Called once by the activity: the first screen. */
    /** Started for an adb test run (the chat alone, as before the kid app): the kid app's class scoping stays off. */
    var devChat = false; private set

    fun start(devChat: Boolean, forceOnboarding: Boolean, voice: Boolean = false) {
        if (started) return
        started = true
        this.devChat = devChat
        val back = if (devChat || forceOnboarding || voice || !profile.onboarded) null else NavState.restore(saved.get<ArrayList<String>>(NAV_KEY))
        nav = back ?: NavState.start(profile.onboarded && !forceOnboarding, devChat, voice)
    }

    fun go(r: Route) { nav = nav.go(r) }
    fun tab(r: Route) { nav = nav.tab(r) }
    fun back(): Boolean { val b = nav.back() ?: return false; nav = b; return true }
    fun replace(r: Route) { nav = nav.replace(r) }

    fun save(p: Profile) { store.save(p); profile = store.load() }
    /** Confetti on the home screen right after onboarding. */
    var welcome by mutableStateOf(false)
    fun finishOnboarding(p: Profile) { save(p.copy(onboarded = true)); welcome = true; nav = NavState(listOf(Route.Home), forward = true) }
    /** Debug and Settings: show onboarding again (nothing is deleted). */
    fun redoOnboarding() { store.reset(); profile = store.load(); nav = NavState(listOf(Route.Onboarding), forward = true) }

    fun studied(packId: String? = null, chapterNo: Int? = null, what: String = "chapter") {
        store.markStudied()
        days = store.studiedDays()
        if (packId != null && chapterNo != null) store.setLast(packId, chapterNo, what)
    }

    /** The chapter opened last, for the "continue" card (not a study day by itself). */
    fun markOpened(packId: String, chapterNo: Int) = store.setLast(packId, chapterNo, "chapter")

    /** Debug: open a screen from text ("chapter:class6_maths:7"); see MainActivity. */
    fun debugOpen(spec: String) { NavState.route(spec)?.let { r -> nav = NavState(if (r == Route.Home) listOf(Route.Home) else listOf(Route.Home, r)) } }

    val classSubjects: List<KidSubject> get() = KidCatalog.forClass(subjects, profile.classNo)

    private companion object { const val NAV_KEY = "kid_nav" }
    fun subject(packId: String) = subjects.firstOrNull { it.packId == packId }
}
