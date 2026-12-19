package ai.anulm.sdk

import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * The SDK's one log. Every SDK line goes through here, so the app can set the level, send the lines to
 * its own log, and save the recent ones as a file the owner can share when something goes wrong.
 *
 * Privacy: lines carry what happened and how long it took, never what the child said, typed, read or
 * photographed. Use [len] for any user text ("q=<42 chars>") instead of the text itself. The SDK's own
 * calls follow this; [LogTest] checks the tags and the ring.
 *
 * Tags (one per area; the app's tags are its own):
 *  - `AnuLM.Engine`   model load, prefill / decode timing, loop-guard stops
 *  - `AnuLM.Tools`    a tool call allowed, asked, refused or failed (tool name and policy only)
 *  - `AnuLM.Rag`      pack open / build / adopt, search timing and hit counts, embedder drift
 *  - `AnuLM.Graph`    graph runs: steps, interrupts, the step limit
 *  - `AnuLM.Download` model download: start, resume, retries, checksum, errors
 *  - `AnuLM.Memory`   memory store open and size (no entries)
 */
object AnuLog {
    enum class Level { VERBOSE, DEBUG, INFO, WARN, ERROR, OFF }

    const val ENGINE = "AnuLM.Engine"
    const val TOOLS = "AnuLM.Tools"
    const val RAG = "AnuLM.Rag"
    const val GRAPH = "AnuLM.Graph"
    const val DOWNLOAD = "AnuLM.Download"
    const val MEMORY = "AnuLM.Memory"
    val TAGS = listOf(ENGINE, TOOLS, RAG, GRAPH, DOWNLOAD, MEMORY)

    /** Where lines go besides the ring. Default: Android logcat when it exists, nothing on a plain JVM. */
    fun interface Sink { fun write(level: Level, tag: String, msg: String, t: Throwable?) }

    @Volatile var level: Level = Level.INFO
    @Volatile var sink: Sink = Logcat

    /** How many recent lines [lines] / [save] keep. */
    const val RING = 500
    private val ring = ArrayDeque<String>(RING)

    fun v(tag: String, msg: String) = log(Level.VERBOSE, tag, msg, null)
    fun d(tag: String, msg: String) = log(Level.DEBUG, tag, msg, null)
    fun i(tag: String, msg: String) = log(Level.INFO, tag, msg, null)
    fun w(tag: String, msg: String, t: Throwable? = null) = log(Level.WARN, tag, msg, t)
    fun e(tag: String, msg: String, t: Throwable? = null) = log(Level.ERROR, tag, msg, t)

    /** Lazily built line: [msg] runs only when [lvl] is on, so a VERBOSE line costs nothing when off. */
    inline fun at(lvl: Level, tag: String, msg: () -> String) { if (on(lvl)) log(lvl, tag, msg(), null) }

    fun on(lvl: Level): Boolean = lvl != Level.OFF && lvl.ordinal >= level.ordinal

    /** User text never goes in a line; its length does. */
    fun len(s: CharSequence?): String = if (s == null) "<none>" else "<${s.length} chars>"

    fun log(lvl: Level, tag: String, msg: String, t: Throwable?) {
        if (!on(lvl)) return
        val line = "${stamp()} ${lvl.name[0]} $tag: $msg" + (t?.let { " (${it.javaClass.simpleName})" } ?: "")
        synchronized(ring) {
            if (ring.size == RING) ring.removeFirst()
            ring.addLast(line)
        }
        try { sink.write(lvl, tag, msg, t) } catch (_: Throwable) { }
    }

    /** The recent lines, oldest first. */
    fun lines(): List<String> = synchronized(ring) { ring.toList() }

    fun clear() = synchronized(ring) { ring.clear() }

    /** Writes the recent lines to [file] (for a share sheet) and returns it. Exception names, never stack
     *  frames with values, and no user text, so the file is safe to send. */
    fun save(file: File, header: String = ""): File {
        file.parentFile?.mkdirs()
        val recent = lines()   // outside buildString: there lines() would split the builder itself
        file.writeText(buildString {
            appendLine("AnuLM SDK log, saved ${stamp()}, level ${level.name}")
            if (header.isNotEmpty()) appendLine(header)
            recent.forEach { appendLine(it) }
        })
        return file
    }

    private val fmt = ThreadLocal.withInitial { SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.US) }
    private fun stamp(): String = fmt.get()!!.format(Date())

    /** android.util.Log, looked up once; a plain JVM (unit tests) has no logcat, so nothing is written. */
    object Logcat : Sink {
        private val methods = try {
            val c = Class.forName("android.util.Log")
            listOf("v", "d", "i", "w", "e").map { c.getMethod(it, String::class.java, String::class.java, Throwable::class.java) }
        } catch (_: Throwable) { null }

        override fun write(level: Level, tag: String, msg: String, t: Throwable?) {
            val m = methods ?: return
            if (level == Level.OFF) return
            try { m[level.ordinal].invoke(null, tag, msg, t) } catch (_: Throwable) { }
        }
    }
}
