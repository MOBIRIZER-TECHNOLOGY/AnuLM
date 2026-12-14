package ai.anulm.mobile

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * The phone's BPE against the PC's: the shipped assets/tokenizer.json must give the ids the
 * `tokenizers` library gives (src/test/resources/tokenizer_parity.jsonl, written by
 * mobile/tokenizer_parity.py; rerun it whenever the asset changes), and the digit flag in a
 * tokenizer.json must switch the split the way hf_tokenizer.py / bpe.py define it.
 */
class BpeTokenizerTest {
    private val assets = File("src/main/assets")

    @Test fun shippedTokenizerMatchesThePc() {
        val tok = BpeTokenizer(File(assets, "tokenizer.json").readText())
        val lines = File("src/test/resources/tokenizer_parity.jsonl").readLines().filter { it.isNotBlank() }
        assertTrue(lines.size >= 10)
        for (line in lines) {
            val c = JSONObject(line)
            val want = c.getJSONArray("ids").let { x -> IntArray(x.length()) { x.getInt(it) } }
            assertArrayEquals(c.getString("text"), want, tok.encode(c.getString("text")))
        }
    }

    // A toy tokenizer.json: the byte symbols used below (space is GPT-2's "Ġ") and three merges
    // that would join "71", "10" and " 7" unless digits are isolated.
    private fun toy(regex: String): BpeTokenizer {
        val vocab = JSONObject()
        var id = 0
        for (s in listOf("Ġ") + ('0'..'9').map { it.toString() } + ('a'..'z').map { it.toString() } +
                 listOf("71", "10", "Ġ7")) vocab.put(s, id++)
        val merges = JSONArray().put(JSONArray(listOf("7", "1"))).put(JSONArray(listOf("1", "0"))).put(JSONArray(listOf("Ġ", "7")))
        val json = JSONObject()
            .put("pre_tokenizer", JSONObject().put("type", "Sequence").put("pretokenizers", JSONArray().put(
                JSONObject().put("type", "Split").put("pattern", JSONObject().put("Regex", regex)).put("behavior", "Isolated"))))
            .put("added_tokens", JSONArray().put(JSONObject().put("id", id).put("content", "<|endoftext|>")))
            .put("model", JSONObject().put("vocab", vocab).put("merges", merges))
        return BpeTokenizer(json.toString())
    }

    private fun pieces(tok: BpeTokenizer, text: String) = tok.encode(text).map { tok.bytesToText(tok.bytes(listOf(it))) }

    @Test fun digitsAreIsolatedWhenTheJsonSaysSo() {
        val tok = toy("\\s*\\p{Nd}|\\s*[^\\s\\p{Nd}]+|\\s+")
        assertTrue(tok.digits)
        assertEquals(listOf(" 7", "1", "0"), pieces(tok, " 710"))          // the space stays on the first digit
        assertEquals(listOf("a", "1", "b"), pieces(tok, "a1b"))
        assertEquals(" 710 ab 9", tok.bytesToText(tok.bytes(tok.encode(" 710 ab 9").toList())))
    }

    @Test fun wordsSplitAsBeforeWithoutTheFlag() {
        val tok = toy("\\s*\\S+|\\s+")
        assertFalse(tok.digits)
        assertTrue("71 should merge", pieces(tok, " 710").contains("71"))
    }
}
