package ai.anulm.mobile

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** A label or tool name the model wrote as its whole answer is never shown to the student. */
class BareLabelTest {
    @Test fun labelsAndToolNamesAreNotAnswers() {
        // "cooking_recipe" was the whole reply on the OPPO on 17 Dec.
        for (t in listOf("cooking_recipe", "Cooking_Recipe.", "unsupported", "answer", "set_alarm", "qa_factoid", "foo_bar_baz"))
            assertTrue("label: \"$t\"", Assistant.bareLabel(t))
    }

    @Test fun realAnswersAreKept() {
        for (t in listOf("A magnet has two poles.", "चुंबक के दो ध्रुव होते हैं।", "590", "Photosynthesis", "set alarm for 6"))
            assertFalse("answer: \"$t\"", Assistant.bareLabel(t))
    }
}
