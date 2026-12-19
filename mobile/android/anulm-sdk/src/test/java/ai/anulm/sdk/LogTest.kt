package ai.anulm.sdk

import ai.anulm.sdk.graph.START
import ai.anulm.sdk.graph.END
import ai.anulm.sdk.graph.StateGraph
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File

class LogTest {
    private val seen = ArrayList<Triple<AnuLog.Level, String, String>>()

    @Before fun setUp() {
        AnuLog.clear(); seen.clear()
        AnuLog.level = AnuLog.Level.DEBUG
        AnuLog.sink = AnuLog.Sink { l, t, m, _ -> seen += Triple(l, t, m) }
    }

    @After fun tearDown() { AnuLog.level = AnuLog.Level.INFO; AnuLog.sink = AnuLog.Logcat; AnuLog.clear() }

    @Test fun levelFilters() {
        AnuLog.level = AnuLog.Level.WARN
        AnuLog.i(AnuLog.ENGINE, "hidden")
        AnuLog.w(AnuLog.ENGINE, "shown")
        var built = false
        AnuLog.at(AnuLog.Level.DEBUG, AnuLog.ENGINE) { built = true; "lazy" }
        assertFalse("a line below the level is not even built", built)
        assertEquals(listOf("shown"), seen.map { it.third })
        AnuLog.level = AnuLog.Level.OFF
        AnuLog.e(AnuLog.ENGINE, "off")
        assertEquals(1, seen.size)
    }

    @Test fun ringKeepsTheLastLines() {
        repeat(AnuLog.RING + 7) { AnuLog.i(AnuLog.RAG, "n$it") }
        val l = AnuLog.lines()
        assertEquals(AnuLog.RING, l.size)
        assertTrue(l.first().endsWith("I AnuLM.Rag: n7"))
        assertTrue(l.last().endsWith("n${AnuLog.RING + 6}"))
    }

    @Test fun saveWritesAFile() {
        AnuLog.w(AnuLog.DOWNLOAD, "x", IllegalStateException("secret detail"))
        val f = AnuLog.save(File.createTempFile("anulog", ".txt"), "app 1.0")
        val text = f.readText()
        assertTrue(text.startsWith("AnuLM SDK log"))
        assertTrue(text.contains("app 1.0"))
        assertTrue(text, text.contains("(IllegalStateException)"))
        assertFalse("no exception message", text.contains("secret detail"))
        f.delete()
    }

    @Test fun lenHidesText() {
        assertEquals("<5 chars>", AnuLog.len("hello"))
        assertEquals("<none>", AnuLog.len(null))
    }

    @Test fun jvmLogcatSinkIsSilent() {
        AnuLog.sink = AnuLog.Logcat
        AnuLog.e(AnuLog.ENGINE, "no logcat on the JVM")   // must not throw
        assertEquals(1, AnuLog.lines().size)
    }

    @Test fun toolLinesNameTheToolNotTheArguments() = runBlocking {
        val reg = ToolRegistry()
        reg.register(Tool("set_timer", "Set a timer", listOf(Param("minutes", "how long", required = true)), Policy.ALLOW)) {
            ToolResult.ok("set")
        }
        reg.invoke(Call("set_timer", mapOf("minutes" to "my secret 42"))) { true }
        reg.invoke(Call("nope", emptyMap())) { true }
        val tools = seen.filter { it.second == AnuLog.TOOLS }.map { it.third }
        assertEquals(2, tools.size)
        assertTrue(tools[0], tools[0].startsWith("set_timer (ALLOW): ran"))
        assertTrue(tools[1], tools[1].contains("UNKNOWN_TOOL"))
        assertFalse(seen.any { "secret" in it.third })
    }

    @Test fun graphRunLogsItsPath() = runBlocking {
        val g = StateGraph<Int>()
            .addNode("a") { it + 1 }.addNode("b") { it * 2 }
            .addEdge(START, "a").addEdge("a", "b").addEdge("b", END)
            .compile()
        assertEquals(4, (g.run(1) as ai.anulm.sdk.graph.RunResult.Done).state)
        val line = seen.single { it.second == AnuLog.GRAPH }.third
        assertTrue(line, line.startsWith("done in ") && line.endsWith(": a>b"))
    }

    @Test fun everyTagHasThePrefix() {
        assertTrue(AnuLog.TAGS.all { it.startsWith("AnuLM.") && it.length <= 23 })   // logcat's old 23-char limit
    }
}
