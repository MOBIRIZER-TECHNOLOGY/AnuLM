package ai.anulm.sdk.graph

import ai.anulm.sdk.rag.Filter
import ai.anulm.sdk.rag.Hit
import ai.anulm.sdk.rag.SearchMode
import ai.anulm.sdk.rag.SearchResult
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RagGraphTest {
    private fun hit(text: String, accepted: Boolean = true) = Hit("c1", text, 12, "पृष्ठीय क्षेत्रफल और आयतन", "गोले का आयतन", "hi",
        "anulm_written", null, 1.0, 1, 1, 0.6, 2, accepted)

    private val sphere = hit("गोले का आयतन = (4/3) π r³ होता है, जहाँ r गोले की त्रिज्या है। उदाहरण: r = 3 cm हो तो आयतन 36π cm³।")

    private fun retriever(vararg hits: Hit) = Retriever { q, f ->
        SearchResult(q, SearchMode.HYBRID, SearchMode.HYBRID, hits.toList(), 2)
    }

    @Test fun supportedAnswerPassesUnmarked() = runBlocking {
        val g = RagGraph.build(retriever(sphere), { _, _ -> "गोले का आयतन (4/3) π r³ होता है, r त्रिज्या है।" })
        val r = g.run(RagState("गोले का आयतन"))
        assertTrue(r is RunResult.Done)
        assertEquals(listOf("retrieve", "answer", "check"), r.trace.map { it.node })
        assertEquals(true, r.state.supported)
        assertFalse(r.state.notSure)
        assertEquals("गोले का आयतन (4/3) π r³ होता है, r त्रिज्या है।", r.state.final)
    }

    @Test fun unsupportedAnswerIsMarkedNotSure() = runBlocking {
        val g = RagGraph.build(retriever(sphere), { _, _ -> "प्रकाश संश्लेषण में पौधे सूर्य के प्रकाश से भोजन बनाते हैं" })
        val r = g.run(RagState("गोले का आयतन"))
        assertEquals(false, r.state.supported)
        assertTrue(r.state.final!!.startsWith("पक्का नहीं: "))
    }

    @Test fun noAcceptedBookTextMeansNotSureInTheQuestionsLanguage() = runBlocking {
        val g = RagGraph.build(retriever(hit("unrelated", accepted = false)), { _, hits ->
            assertTrue(hits.isEmpty()); "The capital of India is New Delhi" })
        val r = g.run(RagState("what is the capital of India"))
        assertEquals(false, r.state.supported)
        assertEquals("Not sure: The capital of India is New Delhi", r.state.final)
    }

    @Test fun shortNumericAnswerWithBookTextIsSupported() = runBlocking {
        val g = RagGraph.build(retriever(sphere), { _, _ -> "36π cm³" })
        assertEquals(true, g.run(RagState("r = 3 वाले गोले का आयतन")).state.supported)
    }

    @Test fun filterReachesTheRetriever() = runBlocking {
        var seen: Filter? = null
        val g = RagGraph.build({ q, f -> seen = f; SearchResult(q, SearchMode.HYBRID, SearchMode.KEYWORD, emptyList(), 1, "word search only: no embedder") },
            { _, _ -> "x" })
        val r = g.run(RagState("q", Filter(classNo = 10, subject = "maths")))
        assertEquals(Filter(classNo = 10, subject = "maths"), seen)
        assertTrue(r.state.search!!.fellBack)
    }

    private fun paged(page: String?) = Hit("c2", "गोले का आयतन (4/3) π r³ होता है, r त्रिज्या है।", 12, "आयतन", "गोले का आयतन", "hi",
        "own_book", page, 1.0, 1, 1, 0.6, 2, true)

    @Test fun bookWithoutAMatchSaysSoAndDoesNotAskTheModel() = runBlocking {
        val g = RagGraph.book(retriever(hit("unrelated", accepted = false)), { _, _ -> error("the model must not be asked") })
        val hi = g.run(RagState("भारत की राजधानी क्या है")).state
        assertTrue(hi.notFound)
        assertEquals(RagGraph.NOT_FOUND_HI, hi.final)
        assertEquals(RagGraph.NOT_FOUND_EN, g.run(RagState("what is the capital of India")).state.final)
    }

    @Test fun bookAnswerShowsThePageOfTheBestHit() = runBlocking {
        val g = RagGraph.book(retriever(paged("112"), paged("113"), paged("112")), { _, _ -> "गोले का आयतन (4/3) π r³ होता है, r त्रिज्या है।" })
        val s = g.run(RagState("गोले का आयतन")).state
        assertEquals(listOf("112", "113"), s.pages)
        assertTrue(s.final!!.endsWith("\n(पेज 112)"))
    }

    @Test fun bookNeverInventsAPageOrCitesAnUnsupportedAnswer() = runBlocking {
        val noPage = RagGraph.book(retriever(paged(null)), { _, _ -> "गोले का आयतन (4/3) π r³ होता है, r त्रिज्या है।" }).run(RagState("गोले का आयतन")).state
        assertEquals("गोले का आयतन (4/3) π r³ होता है, r त्रिज्या है।", noPage.final)
        val wrong = RagGraph.book(retriever(paged("112")), { _, _ -> "प्रकाश संश्लेषण में पौधे सूर्य के प्रकाश से भोजन बनाते हैं" }).run(RagState("गोले का आयतन")).state
        assertTrue(wrong.final!!.startsWith("पक्का नहीं: ") && "112" !in wrong.final!!)
    }
}
