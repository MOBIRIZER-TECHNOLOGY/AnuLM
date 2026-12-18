package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Test

/** UI point 19: the voice is slower for young classes until the child picks a speed. */
class VoiceSpeedTest {
    @Test fun defaultFollowsTheClass() {
        assertEquals(Profile.SPEED_SLOW, Profile(classNo = 6).speed())
        assertEquals(Profile.SPEED_NORMAL, Profile(classNo = 9).speed())
        assertEquals(0.8f, Profile(classNo = 7).speechRate())
    }

    @Test fun aChosenSpeedWins() {
        assertEquals(1.2f, Profile(classNo = 6, voiceSpeed = Profile.SPEED_FAST).speechRate())
        assertEquals(Profile.SPEED_NORMAL, Profile(classNo = 10, voiceSpeed = "junk").speed())
    }
}
