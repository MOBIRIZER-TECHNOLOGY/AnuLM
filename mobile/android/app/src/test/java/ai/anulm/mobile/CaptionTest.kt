package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Test

class CaptionTest {
    @Test fun cutsBackToLastSentence() {
        assertEquals(
            "A close-up view of a black metal frame.",
            Assistant.whole("A close-up view of a black metal frame. The rod is facing the right side of the frame, and"))
    }

    @Test fun dropsDanglingWords() {
        assertEquals("A black metal rod with a black metal frame attached to the left side…",
            Assistant.whole("A black metal rod with a black metal frame attached to the left side of the"))
    }

    @Test fun keepsFinishedText() {
        assertEquals("A red car.", Assistant.whole("A red car."))
        assertEquals("", Assistant.whole(""))
    }
}
