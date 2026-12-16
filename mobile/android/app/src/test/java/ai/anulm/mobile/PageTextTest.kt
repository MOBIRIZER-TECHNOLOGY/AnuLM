package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** PageText on a made-up page (our own sentences, not a book's). */
class PageTextTest {
    private val page = listOf(
        "प्रकाश संश्लेषण में पौधे सूर्य के प्रकाश की ऊर्जा से भोजन बनाते हैं। यह क्रिया पत्तियों में",
        "होती है। पत्ती की कोशिकाओं में हरितलवक होते हैं जिनमें पर्णहरित नाम का वर्णक होता है।",
        "", "Ohm's law says that the current through a conductor is proportional to the voltage across it.",
        "The unit of resistance is the ohm.")

    @Test fun linesBecomeSentencePieces() {
        val p = PageText.pieces(page, size = 120)
        assertTrue(p.size >= 3)
        assertTrue(p.all { it.endsWith("।") || it.endsWith(".") })
        assertTrue(p.any { it.contains("पत्तियों में होती है") })            // a sentence over two lines is joined
    }

    @Test fun theFittingPieceIsFound() {
        val p = PageText.pieces(page, size = 120)
        assertTrue(PageText.best("पर्णहरित वर्णक कहाँ होता है?", p, k = 1)[0].contains("पर्णहरित"))
        assertTrue(PageText.best("What is the unit of resistance?", p, k = 1)[0].contains("ohm"))
        assertEquals(emptyList<String>(), PageText.best("Who won the cricket match?", p))
    }
}

class PageTextOcrTest {
    @Test fun wordsMatchDespiteAMisplacedVowelSign() {
        // OCR of a printed page: "नयिम" for नियम, "वदियुत" for विद्युत.
        assertEquals(PageText.words("ओम का नियम"), PageText.words("ओम का नयिम"))
        assertEquals(PageText.words("विद्युत धारा"), PageText.words("वदियुत धारा"))
    }

    @Test fun aDandaNextToEqualsIsTheLetterI() {
        assertEquals("V = I x R", PageText.fixDanda("V =। x R"))
        assertEquals(listOf("Ohm's law says V = I x R, where R is the resistance."),
            PageText.pieces(listOf("Ohm's law says V =। x R, where R is the resistance.")))
    }
}
