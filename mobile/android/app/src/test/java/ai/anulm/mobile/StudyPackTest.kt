package ai.anulm.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/** StudyPack on a tiny pack of our own sentences. */
class StudyPackTest {
    private val chunks = listOf(
        """{"id":"c1","chapter":"द्विघात समीकरण","topic":"मूल","lang":"hi","text":"द्विघात समीकरण ax² + bx + c = 0 के मूल सूत्र से निकलते हैं: x = (−b ± √(b² − 4ac)) / 2a।","keys":"द्विघात quadratic मूल roots सूत्र formula","src":"anulm_written"}""",
        """{"id":"c2","chapter":"समांतर श्रेढ़ी","topic":"n वाँ पद","lang":"hi","text":"समांतर श्रेढ़ी का n वाँ पद a + (n − 1)d होता है, जहाँ a पहला पद और d सार्व अंतर है।","keys":"समांतर श्रेढ़ी AP arithmetic progression पद term","src":"anulm_written"}""",
        """{"id":"c3","chapter":"प्रायिकता","topic":"परिभाषा","lang":"hi","text":"किसी घटना की प्रायिकता = अनुकूल परिणामों की संख्या ÷ कुल परिणामों की संख्या। यह 0 और 1 के बीच होती है।","keys":"प्रायिकता probability घटना event","src":"anulm_written"}""",
    ).joinToString("\n")

    private fun pack(tamper: Boolean = false): ByteArray {
        val files = mapOf("chunks.jsonl" to chunks.toByteArray(), "questions.jsonl" to ByteArray(0))
        val man = JSONObject().put("pack_id", "class10_maths_hi").put("class", "10").put("subject", "गणित").put("version", "1")
            .put("files", JSONObject().apply { files.forEach { (n, b) -> put(n, JSONObject().put("sha256", StudyPack.sha256(b)).put("size", b.size)) } })
        val bos = ByteArrayOutputStream()
        ZipOutputStream(bos).use { z ->
            z.putNextEntry(ZipEntry("manifest.json")); z.write(man.toString().toByteArray()); z.closeEntry()
            files.forEach { (n, b) -> z.putNextEntry(ZipEntry(n)); z.write(if (tamper && n == "chunks.jsonl") b + " ".toByteArray() else b); z.closeEntry() }
        }
        return bos.toByteArray()
    }

    @Test fun findsTheRightChunk() {
        val p = StudyPack.read(ByteArrayInputStream(pack()))
        assertEquals(3, p.chunks.size)
        assertEquals("c1", p.search("द्विघात समीकरण के मूल कैसे निकालें?").first().chunk.id)
        assertEquals("c2", p.search("AP ka nth term formula kya hai? arithmetic progression").first().chunk.id)
        assertEquals("c3", p.search("probability की परिभाषा क्या है").first().chunk.id)
        assertTrue(p.search("भारत की राजधानी क्या है").isEmpty())
        // A tap on a chapter: its chunks, even with only one word of the question in the pack.
        assertEquals("c2", p.chapter("समांतर श्रेढ़ी: आसान भाषा में समझाइए").first().id)
        assertTrue(p.chapter("भारत की राजधानी").isEmpty())
    }

    @Test fun aChangedFileIsRefused() {
        val e = runCatching { StudyPack.read(ByteArrayInputStream(pack(tamper = true))) }.exceptionOrNull()
        assertTrue(e?.message.orEmpty().contains("checksum"))
    }
}

class StudyPackChapterTest {
    @Test fun askingWordsDoNotCount() {
        assertEquals(setOf(PageText.words("त्रिभुज").first()), StudyPack.query("त्रिभुज: आसान भाषा में समझाइए"))
    }
}
