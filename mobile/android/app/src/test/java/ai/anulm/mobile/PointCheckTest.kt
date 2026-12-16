package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PointCheckTest {
    private val protein = listOf(listOf("dal", "pulses", "beans", "egg", "milk", "paneer"), listOf("build", "repair", "growth", "grow"))

    @Test fun findsPointsAndEndings() {
        val r = PointCheck.check(listOf("Eggs and dal give protein.", "It repairs our body."), protein)
        assertEquals(2, r.score); assertEquals(2, r.marks)
    }

    @Test fun missingPointIsMarked() {
        val r = PointCheck.check(listOf("Paneer has protein."), protein)
        assertEquals(1, r.score)
        assertFalse(r.points[1].found)
        assertTrue(PointCheck.report(r, "Q", "Model", hi = false).contains("← missing"))
    }

    @Test fun oneLetterMisreadStillCounts() {
        assertTrue(PointCheck.found(listOf("evaporation"), "water goes up by evaporatlon"))
        assertFalse(PointCheck.found(listOf("dal"), "dull"))          // short words must match exactly
    }

    @Test fun hindiPhrases() {
        val pts = listOf(listOf("ग्राम सभा", "गाँव के सभी वयस्क"), listOf("सरपंच"))
        val r = PointCheck.check(listOf("गाँव के सभी वयस्क लोग", "ग्राम सभा के सदस्य हैं।"), pts)
        assertEquals(1, r.score)
        assertTrue(PointCheck.report(r, "प्रश्न", "", hi = true).contains("छूट गया"))
    }

    @Test fun multiWordNeedsEveryWord() {
        assertFalse(PointCheck.found(listOf("north pole"), "the pole of a magnet"))
        assertTrue(PointCheck.found(listOf("north pole"), "North and south poles; the north pole points north"))
    }
}
