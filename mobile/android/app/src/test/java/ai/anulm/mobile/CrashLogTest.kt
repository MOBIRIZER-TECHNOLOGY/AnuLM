package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** CrashLog.kt (no child's text in a crash file) and the release build's R8 rules (proguard-rules.pro). */
class CrashLogTest {
    @Test fun traceHasNoExceptionMessages() {
        val e = IllegalStateException("मेरा नाम रिया है, फ़ोन 9876543210",
            NumberFormatException("For input string: \"what is photosynthesis\""))
        val s = CrashLog.format(e, "main", "0.3.0 (3)", 1L)
        assertTrue(s.contains("java.lang.IllegalStateException"))
        assertTrue(s.contains("Caused by: java.lang.NumberFormatException"))
        assertTrue(s.contains("CrashLogTest.traceHasNoExceptionMessages"))
        for (bad in listOf("रिया", "9876543210", "photosynthesis", "input string")) assertFalse(bad, s.contains(bad))
    }

    @Test fun causeLoopEnds() {
        val a = RuntimeException("a"); val b = RuntimeException("b", a); a.initCause(b)
        val s = CrashLog.format(a, "t", "v", 0L)
        assertEquals(2, Regex("java.lang.RuntimeException").findAll(s).count())
    }

    @Test fun pendingOnceAndOnlyLastFiveKept() {
        val dir = Files.createTempDirectory("crash").toFile()
        try {
            assertFalse(CrashLog.takePending(dir))
            for (i in 1..7) CrashLog.write(dir, "trace $i", now = 1000L + i)
            assertEquals(CrashLog.KEEP, dir.listFiles { f -> f.name.startsWith("crash_") }!!.size)
            assertTrue(File(dir, "crash_1007.txt").isFile)
            assertFalse(File(dir, "crash_1002.txt").exists())
            assertTrue(CrashLog.takePending(dir))
            assertFalse(CrashLog.takePending(dir))
        } finally { dir.deleteRecursively() }
    }

    /** Release builds shrink with R8; these keeps stop it from removing classes that native code finds by
     *  name (a release-only crash), and the Log rule drops info lines that could print the child's words. */
    @Test fun releaseRulesKeepNativeBindingsAndDropInfoLogs() {
        val rules = File("proguard-rules.pro").readText()
        for (k in listOf("org.pytorch.executorch.**", "com.facebook.jni.**", "ai.onnxruntime.**",
                "com.k2fsa.sherpa.onnx.**", "ai.anulm.sdk.rag.SqlException")) assertTrue(k, rules.contains("-keep class $k"))
        assertTrue(Regex("""-assumenosideeffects class android\.util\.Log \{[^}]*int i\(\.\.\.\)""").containsMatchIn(rules))
        val gradle = File("build.gradle.kts").readText()
        assertTrue(gradle.contains("isMinifyEnabled = true") && gradle.contains("isShrinkResources = true"))
    }
}
