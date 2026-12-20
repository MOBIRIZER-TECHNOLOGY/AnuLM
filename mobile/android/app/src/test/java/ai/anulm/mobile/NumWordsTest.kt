package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** The same cases as the Python twin (tests/num_words.jsonl). */
class NumWordsTest {
    @Test fun cases() {
        val f = generateSequence(File("").absoluteFile) { it.parentFile }.map { File(it, "tests/num_words.jsonl") }.first { it.exists() }
        val rows = f.readLines().filter { it.isNotBlank() }.map { JSONObject(it) }
        assertTrue(rows.size >= 18)
        for (r in rows) assertEquals(r.getString("a"), NumWords.toDigits(r.getString("q")))
    }

    @Test fun reportedQuestionGoesToTheCalculator() {
        val q = "मेरे पास बारह आम थे, मैंने पाँच खा लिए, कितने बचे?"
        assertTrue(!CalcSteps.isWordProblem(q) && CalcSteps.isWordProblem(NumWords.toDigits(q)))
    }
}
