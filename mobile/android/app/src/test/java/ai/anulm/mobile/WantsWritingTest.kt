package ai.anulm.mobile

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Knowledge.wantsWriting: a story or poem to write skips book search; a question about one in a book does not. */
class WantsWritingTest {
    private val kb = Knowledge(File("src/main/assets/knowledge.json").readText())

    @Test fun storiesAndPoemsToWrite() {
        assertTrue(kb.wantsWriting("Tell me a short story about a farmer"))
        assertTrue(kb.wantsWriting("ek kavita sunao"))
        assertTrue(kb.wantsWriting("मुझे एक कहानी सुनाओ"))
    }

    @Test fun questionsAboutABookStoryStaySearched() {
        assertFalse(kb.wantsWriting("What is the moral of the story?"))
        assertFalse(kb.wantsWriting("Who is the poet of this poem?"))
        assertFalse(kb.wantsWriting("इस कहानी का सार क्या है?"))
        assertFalse(kb.wantsWriting("What is a magnet?"))
    }
}
