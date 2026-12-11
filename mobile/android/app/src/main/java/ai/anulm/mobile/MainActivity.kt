package ai.anulm.mobile

import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import java.util.concurrent.Executors

/**
 * AnuLM on the phone, fully offline: the chat screen (Ui.kt) over [ChatViewModel].
 * The model file (anulm.pte) is not in the APK: a store bundle carries it in an asset pack that
 * ModelStore unpacks on first launch; a developer pushes it with adb to this app's
 * external files folder. Developer modes (bench, dump, script) are in [DevTools].
 */
class MainActivity : ComponentActivity() {
    private val vm: ChatViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Android throttles a screen-off app to a third of its speed; keep the screen on while open.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // Developer modes (adb test runs) exist only in debug builds: a release build ignores the
        // extras, so no other app can start a benchmark or write test files through this activity.
        val dev = BuildConfig.DEBUG
        val bench = if (dev) intent.getStringExtra("bench") else null
        // adb test runs (bench, dump, script, asr) show over the lock screen, so the screen-on
        // flag above holds and the phone does not throttle or freeze the run.
        if (dev) if (bench != null || intent.hasExtra("dump") || intent.hasExtra("script") || intent.hasExtra("asr") ||
            intent.hasExtra("look") || intent.hasExtra("show") || intent.hasExtra("agent")) {
            if (android.os.Build.VERSION.SDK_INT >= 27) { setShowWhenLocked(true); setTurnScreenOn(true) }
        }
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
        }
        setContent { AnuTheme(vm.lang) { AnuApp(vm) } }
    }
}
