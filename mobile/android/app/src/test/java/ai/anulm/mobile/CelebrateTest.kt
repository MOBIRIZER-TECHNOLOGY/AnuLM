package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CelebrateTest {
    @Test fun confettiStartsAboveAndFallsThroughTheScreen() {
        val ps = Confetti.make(60, seed = 7)
        assertEquals(60, ps.size)
        assertEquals(ps, Confetti.make(60, seed = 7))                 // same seed, same confetti
        for (p in ps) {
            assertTrue(Confetti.at(p, 0f).second < 0f)                // starts above the top edge
            assertTrue(Confetti.at(p, 3f).second > 1f)                // gone below the bottom within 3 s
            assertTrue(Confetti.at(p, 1f).second > Confetti.at(p, 0.5f).second)
        }
    }

    @Test fun popOvershootsThenSettlesAtOne() {
        assertEquals(0f, Confetti.overshoot(0f), 1e-5f)
        assertEquals(1f, Confetti.overshoot(1f), 1e-5f)
        assertTrue((1..99).any { Confetti.overshoot(it / 100f) > 1f })
    }

    @Test fun sparksGoAllTheWayRound() {
        val s = Confetti.sparks(12)
        assertEquals(12, s.size)
        assertTrue(s.maxOf { it.angle } > 5.5f)
    }
}
