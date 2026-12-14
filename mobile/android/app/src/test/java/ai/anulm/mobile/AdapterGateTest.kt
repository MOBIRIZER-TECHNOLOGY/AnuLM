package ai.anulm.mobile

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The one-file adapter switch (AdapterGate.kt): what text_decoder gets as its third input. */
class AdapterGateTest {
    @Test fun noAdapterPassesNothingExtra() {
        val g = AdapterGate(present = false)
        assertNull(g.input())
        g.with(true) { assertNull(g.input()) }       // a model without the adapter runs as before
        assertNull(g.input())
    }

    @Test fun offByDefault() {
        val g = AdapterGate(present = true)
        assertFalse(g.on)
        assertArrayEquals(floatArrayOf(0f), g.input(), 0f)
    }

    @Test fun onOnlyInsideTheCall() {
        val g = AdapterGate(present = true)
        val seen = g.with(true) { g.input()!![0] }
        assertEquals(1f, seen, 0f)
        assertArrayEquals(floatArrayOf(0f), g.input(), 0f)
    }

    @Test fun restoredAfterAThrow() {
        val g = AdapterGate(present = true)
        try { g.with(true) { throw IllegalStateException("decode failed") } } catch (_: IllegalStateException) {}
        assertFalse(g.on)
    }

    @Test fun nestedCallsPutBackTheOuterSetting() {
        val g = AdapterGate(present = true)
        g.with(true) {
            g.with(false) { assertArrayEquals(floatArrayOf(0f), g.input(), 0f) }
            assertTrue(g.on)
        }
        assertFalse(g.on)
    }
}
