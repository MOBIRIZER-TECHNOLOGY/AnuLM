package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PhotoQualityTest {
    private val w = 40; private val h = 30

    @Test fun darkPhoto() = assertEquals(PhotoQuality.Problem.DARK, PhotoQuality.problem(IntArray(w * h) { 20 }, w, h))

    @Test fun flatGreyIsBlurry() = assertEquals(PhotoQuality.Problem.BLURRY, PhotoQuality.problem(IntArray(w * h) { 180 }, w, h))

    @Test fun writingIsSharp() {
        // dark strokes every 4th column on white paper
        val g = IntArray(w * h) { if ((it % w) % 4 == 0 && (it / w) in 5..25) 30 else 230 }
        assertNull(PhotoQuality.problem(g, w, h))
    }
}
