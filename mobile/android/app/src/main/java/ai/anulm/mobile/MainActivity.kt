package ai.anulm.mobile

import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import java.util.concurrent.Executors

/**
 * AnuLM on the phone, fully offline: the kid study app (KidShell.kt: onboarding, home, subjects, chapters,
 * progress, animations) over [KidViewModel], with the chat screen (Ui.kt) over [ChatViewModel] as one of its places.
 * The model file (anulm.pte) is not in the APK: a store bundle carries it in an asset pack that
 * ModelStore unpacks on first launch; a developer pushes it with adb to this app's
 * external files folder. Developer modes (bench, dump, script) are in [DevTools].
 */
class MainActivity : ComponentActivity() {
    private val vm: ChatViewModel by viewModels()
    private val kid: KidViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Local crash log (CrashLog.kt): stack trace only, in private files; a note on the next start.
        CrashLog.install(applicationContext)
        if (savedInstanceState == null && CrashLog.takePending(this)) android.widget.Toast.makeText(this,
            if (resources.configuration.locales[0].language == "hi") "पिछली बार ऐप अचानक बंद हो गया था। माफ़ करना!"
            else "AnuLM closed unexpectedly last time. Sorry!", android.widget.Toast.LENGTH_LONG).show()
        if (BuildConfig.DEBUG) ChatViewModel.debugNoModel = intent.getBooleanExtra("nomodel", false)
        // debug: "--ez mute true" opens the animations with their narration off (screenshots at night, a quiet room)
        if (BuildConfig.DEBUG) SceneSound.debugMute = intent.getBooleanExtra("mute", false)
        enableEdgeToEdge()
        // Android throttles a screen-off app to a third of its speed; keep the screen on while open.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // Developer modes (adb test runs) exist only in debug builds: a release build ignores the
        // extras, so no other app can start a benchmark or write test files through this activity.
        val dev = BuildConfig.DEBUG
        val bench = if (dev) intent.getStringExtra("bench") else null
        val devRun = dev && (bench != null || intent.hasExtra("dump") || intent.hasExtra("script") || intent.hasExtra("asr") ||
            intent.hasExtra("look") || intent.hasExtra("show") || intent.hasExtra("agent") || intent.hasExtra("fontscale") ||
            intent.hasExtra("remindcheck") || intent.hasExtra("study") || intent.hasExtra("ragbench"))
        // adb test runs (bench, dump, script, asr) show over the lock screen, so the screen-on
        // flag above holds and the phone does not throttle or freeze the run. So does
        // `--es open tutorial`, which checks the tutorial by screenshot.
        if (dev) if (devRun || intent.hasExtra(Tutorial.EXTRA_OPEN) || intent.hasExtra("onboarding") || intent.hasExtra("kid")) {
            if (android.os.Build.VERSION.SDK_INT >= 27) { setShowWhenLocked(true); setTurnScreenOn(true) }
        }
        // Developer runs and `--es open tutorial` start on the chat, exactly as before the kid app, with the old
        // tutorial; on a normal first launch the kid app's onboarding takes the tutorial's place.
        val openTutorial = intent.getStringExtra(Tutorial.EXTRA_OPEN) == Tutorial.EXTRA_TUTORIAL
        val devChat = devRun || openTutorial
        if (savedInstanceState == null && devChat && Tutorial.showOnStart(vm.tutorialSeen, intent.getStringExtra(Tutorial.EXTRA_OPEN), devRun))
            vm.openTutorial()
        // Debug only: `--ez onboarding true` shows the onboarding again without wiping anything.
        kid.start(devChat, forceOnboarding = dev && intent.getBooleanExtra("onboarding", false),
            voice = intent.getBooleanExtra("voice", false))
        // Debug only: `--es kid subject:class6_maths` (home, subject:<pack>, chapter:<pack>:<no>, progress[:<pack>],
        // settings, scene:<pack>:<no>:<i>, chat) opens a kid screen at once, for screenshots.
        // Debug only: `--es lang hi|en` sets the screen language first (screenshots of both).
        if (dev && savedInstanceState == null) intent.getStringExtra("lang")?.takeIf { it == "hi" || it == "en" }?.let { vm.lang = it }
        if (dev && savedInstanceState == null) intent.getStringExtra("kid")?.let { kid.debugOpen(it) }
        when {
            bench != null -> Executors.newSingleThreadExecutor().execute {
                DevTools.benchmark(this, bench, intent.getIntExtra("threads", 0)) }
            !dev -> {}
            intent.hasExtra("remindcheck") -> Executors.newSingleThreadExecutor().execute { DevTools.reminderCheck(this) }
            intent.hasExtra("dump") -> Executors.newSingleThreadExecutor().execute {
                DevTools.dumpLogits(this, intent.getStringExtra("file") ?: "anulm.pte") }
            intent.hasExtra("script") && savedInstanceState == null -> vm.runScript(intent.getStringExtra("script")!!)
            intent.hasExtra("asr") && savedInstanceState == null -> vm.runAsr(intent.getStringExtra("asr")!!)
            intent.hasExtra("look") && savedInstanceState == null -> vm.runLook(intent.getStringExtra("look")!!)
            intent.hasExtra("agent") && savedInstanceState == null -> vm.runAgent()
            intent.hasExtra("study") && savedInstanceState == null -> vm.runStudy(intent.getStringExtra("study") ?: "all")
            intent.hasExtra("ragbench") && savedInstanceState == null -> Executors.newSingleThreadExecutor().execute { DevRagBench.run(this, intent.getStringExtra("ragbench")!!) }
        }
        // The Quick Settings tile and the launcher shortcut open the app listening.
        if (savedInstanceState == null && intent.getBooleanExtra("voice", false)) vm.autoListen = true
        // Debug only: --ef fontscale 2.0 draws the app at 200% text, for the accessibility check
        // (some phones do not let adb change the system font size).
        val fontScale = if (dev) intent.getFloatExtra("fontscale", 0f) else 0f
        setContent { AnuTheme(vm.lang, if (kid.devChat) Profile.LOOK_PHONE else kid.profile.look) {
            if (fontScale > 0f) androidx.compose.runtime.CompositionLocalProvider(androidx.compose.ui.platform.LocalDensity provides
                androidx.compose.ui.unit.Density(androidx.compose.ui.platform.LocalDensity.current.density, fontScale)) { KidApp(vm, kid) }
            else KidApp(vm, kid)
        } }
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        if (intent.getBooleanExtra("voice", false)) { vm.autoListen = true; kid.go(Route.Chat) }
        if (intent.getStringExtra(Tutorial.EXTRA_OPEN) == Tutorial.EXTRA_TUTORIAL) { kid.go(Route.Chat); vm.openTutorial() }
        if (BuildConfig.DEBUG && intent.getBooleanExtra("onboarding", false)) kid.redoOnboarding()
    }
}
