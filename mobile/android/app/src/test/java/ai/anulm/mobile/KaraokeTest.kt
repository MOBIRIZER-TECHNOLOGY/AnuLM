package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class KaraokeTest {
    @Test fun aRepeatedWordLightsUpInOrder() {
        val t = "पानी गरम करो, फिर पानी भाप बनता है।"
        val a = Karaoke.find(t, "पानी", 0)!!
        assertEquals(0, a.first)
        val b = Karaoke.find(t, "पानी", a.last + 1)!!
        assertEquals(t.indexOf("पानी", 1), b.first)
    }

    @Test fun punctuationTheVoiceKeepsIsIgnored() {
        val t = "Water boils at 100 degrees."
        val r = Karaoke.find(t, "degrees.", 0)!!
        assertEquals("degrees", t.substring(r))
    }

    @Test fun aWordNotShownDoesNotJumpBack() {
        val t = "one two three"
        assertNull(Karaoke.find(t, "one", 4))
        assertNull(Karaoke.find(t, "...", 0))
    }
}
