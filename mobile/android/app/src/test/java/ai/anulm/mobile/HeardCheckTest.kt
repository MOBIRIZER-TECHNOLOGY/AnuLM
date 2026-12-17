package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Live voice: too little speech is asked again (in the app's language), real questions go through. */
class HeardCheckTest {
    @Test fun whatTheOppoHeardIsAskedAgain() {
        // The two turns from the OPPO run on 17 Dec that got a wrong answer.
        assertTrue(HeardCheck.tooLittle("यह"))
        assertTrue(HeardCheck.tooLittle("*"))
    }

    @Test fun noiseAndFillersAreAskedAgain() {
        for (t in listOf("", "  ", "...", "?!", "हम्म", "हाँ", "वो।", "क्या?", "uh", "Um.", "OK", "the", "a", "ji"))
            assertTrue("should ask again: \"$t\"", HeardCheck.tooLittle(t))
    }

    @Test fun realQuestionsAndLoneRealWordsGoThrough() {
        for (t in listOf("चुंबक के कितने ध्रुव होते हैं?", "How many poles does a magnet have?", "magnet", "चुंबक",
                "photosynthesis", "यह क्या है?", "2 + 2", "250 plus 175", "25", "hello"))
            assertFalse("should go through: \"$t\"", HeardCheck.tooLittle(t))
    }

    @Test fun phantomCaptionLinesAreAskedAgain() {
        // What the OPPO's ear wrote for an English "this" on 17 Dec.
        for (t in listOf("इस tutorial में हम सीखेंगे कि:", "Thanks for watching!", "Please subscribe to my channel",
                "देखने के लिए धन्यवाद"))
            assertTrue("should ask again: \"$t\"", HeardCheck.tooLittle(t))
        // A real question that only mentions a tutorial goes through.
        assertFalse(HeardCheck.tooLittle("What is a tutorial?"))
        assertFalse(HeardCheck.tooLittle("इस tutorial में हम सीखेंगे कि पौधे भोजन कैसे बनाते हैं, यह प्रक्रिया क्या कहलाती है?"))
    }

    @Test fun junkIsOnlyNoWordsAtAll() {
        assertTrue(HeardCheck.junk("*"))
        assertTrue(HeardCheck.junk(" . , "))
        assertFalse(HeardCheck.junk("यह"))
        assertFalse(HeardCheck.junk("a"))
    }

    @Test fun askAgainIsInTheAppsLanguage() {
        assertEquals("समझ नहीं आया। फिर से बोलिए।", HeardCheck.sayAgain(hi = true))
        assertEquals("I didn't catch that. Please say it again.", HeardCheck.sayAgain(hi = false))
    }
}
