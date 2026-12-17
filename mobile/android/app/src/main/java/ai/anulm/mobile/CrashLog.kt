package ai.anulm.mobile

import java.io.File

/**
 * A local crash log, never sent anywhere: an uncaught exception's stack trace goes to the app's private
 * files (`files/crash/crash_<time>.txt`, the last [KEEP] kept), and the next start shows a short "closed
 * unexpectedly" note. The trace holds exception class names and code lines only: exception messages are
 * left out, since one can carry what the child typed (e.g. "For input string: ..."). The previous handler
 * still runs, so Android shows its own crash dialog and ends the process as usual.
 *
 * Read on a test phone with `adb shell run-as ai.anulm.mobile cat files/crash/<file>` (debug builds); in a
 * release build line numbers map back through app/build/outputs/mapping/release/mapping.txt.
 */
object CrashLog {
    const val KEEP = 5
    private const val PENDING = "pending"
    @Volatile private var installed = false

    /** Once per process (an activity made again on rotation must not chain the handler to itself). */
    @Synchronized fun install(ctx: android.content.Context) {
        if (installed) return
        installed = true
        val dir = File(ctx.filesDir, "crash")
        val version = "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})"
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, e ->
            try { write(dir, format(e, thread.name, version, System.currentTimeMillis())) } catch (_: Throwable) {}
            previous?.uncaughtException(thread, e)
        }
    }

    /** True once after a crash: the caller shows the note, and the flag is cleared. */
    fun takePending(ctx: android.content.Context): Boolean = takePending(File(ctx.filesDir, "crash"))

    fun takePending(dir: File): Boolean {
        val f = File(dir, PENDING)
        return f.isFile && f.delete()
    }

    fun write(dir: File, text: String, now: Long = System.currentTimeMillis()) {
        dir.mkdirs()
        File(dir, "crash_$now.txt").writeText(text)
        File(dir, PENDING).writeText(now.toString())
        dir.listFiles { f -> f.name.startsWith("crash_") }?.sortedByDescending { it.name }?.drop(KEEP)?.forEach { it.delete() }
    }

    /** The trace without any exception message: class names, frames and causes only. */
    fun format(e: Throwable, thread: String, version: String, now: Long): String {
        val sb = StringBuilder("AnuLM $version crashed at $now on thread $thread\n")
        var t: Throwable? = e
        var depth = 0
        val seen = HashSet<Throwable>()
        while (t != null && depth < 8 && seen.add(t)) {
            sb.append(if (depth == 0) "" else "Caused by: ").append(t.javaClass.name).append('\n')
            for (f in t.stackTrace.take(40)) sb.append("    at ").append(f.className).append('.').append(f.methodName)
                .append('(').append(f.fileName ?: "?").append(':').append(f.lineNumber).append(")\n")
            t = t.cause; depth++
        }
        return sb.toString()
    }
}
