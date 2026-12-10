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
 * The model file (anulm.pte) is not in the APK; it is pushed with adb to this app's
 * external files folder. Developer modes (bench, dump, script) are in [DevTools].
 */
class MainActivity : ComponentActivity() {
    private val vm: ChatViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Android throttles a screen-off app to a third of its speed; keep the screen on while open.
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val bench = intent.getStringExtra("bench")
        when {
            bench != null -> Executors.newSingleThreadExecutor().execute {
                DevTools.benchmark(this, bench, intent.getIntExtra("threads", 0)) }
            intent.hasExtra("dump") -> Executors.newSingleThreadExecutor().execute {
                DevTools.dumpLogits(this, intent.getStringExtra("file") ?: "anulm.pte") }
            intent.hasExtra("script") && savedInstanceState == null -> vm.runScript(intent.getStringExtra("script")!!)
        }
        setContent { AnuTheme { AnuApp(vm) } }
    }
}
