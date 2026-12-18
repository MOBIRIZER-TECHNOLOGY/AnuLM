package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Test

class PhotoMarksTest {
    @Test fun marksFollowTheNonBlankLines() {
        val lines = listOf(
            Ocr.Line("2x + 3 = 11", 10, 5, 20, 0.9f, 200),
            Ocr.Line(" ", 40, 5, 20, 0.9f, 10),
            Ocr.Line("2x = 8", 70, 5, 20, 0.9f, 120),
            Ocr.Line("x = 5", 100, 5, 20, 0.5f, 100),
        )
        val m = listOf(CopyCheck.Mark.GIVEN, CopyCheck.Mark.RIGHT, CopyCheck.Mark.WRONG)
        val b = PhotoMarks.boxes(lines, m)
        assertEquals(2, b.size)                                  // the copied question gets no mark
        assertEquals(PhotoMarks.Kind.RIGHT, b[0].kind); assertEquals(70, b[0].top); assertEquals(125, b[0].right)
        assertEquals(PhotoMarks.Kind.WRONG, b[1].kind); assertEquals(100, b[1].top)
    }

    @Test fun aLineWithNoBoxIsSkipped() {
        val b = PhotoMarks.boxes(listOf(Ocr.Line("x = 4", 0, 0, 0, 1f)), listOf(CopyCheck.Mark.RIGHT))
        assertEquals(0, b.size)
    }

    @Test fun onlyTheFirstMistakeIsRed() {
        val lines = (0 until 4).map { Ocr.Line("l$it", it * 30, 0, 20, 0.9f, 100) }
        val m = listOf(CopyCheck.Mark.RIGHT, CopyCheck.Mark.WRONG, CopyCheck.Mark.WRONG, CopyCheck.Mark.RIGHT)
        val k = PhotoMarks.boxes(lines, m, firstWrong = 1).map { it.kind }
        assertEquals(listOf(PhotoMarks.Kind.RIGHT, PhotoMarks.Kind.WRONG, PhotoMarks.Kind.AFTER, PhotoMarks.Kind.AFTER), k)
    }
}
