package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Test

/** Answers to a spoken question are read in short: the first two sentences. */
class SpeakerTest {
    @Test fun briefKeepsTwoSentences() {
        assertEquals("पहला वाक्य। दूसरा वाक्य।", Speaker.brief("पहला वाक्य। दूसरा वाक्य। तीसरा वाक्य।"))
        assertEquals("One. Two?", Speaker.brief("One. Two? Three!"))
        assertEquals("No sentence end here", Speaker.brief("No sentence end here"))
    }

    @Test fun briefStopsBeforeALongSentence() {
        val long = "x".repeat(300) + "."
        assertEquals("Short.", Speaker.brief("Short. $long"))
    }
}
