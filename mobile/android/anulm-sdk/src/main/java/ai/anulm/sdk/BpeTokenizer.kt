package ai.anulm.sdk

import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.regex.Pattern

/**
 * AnuLM's byte-level BPE, read from the release's tokenizer.json.
 *
 * Must agree token for token with anulm/bpe.py (and the HF tokenizer.json built
 * from it, anulm/hf/hf_tokenizer.py):
 *  - pre-tokenize on `\s*\S+|\s+` (a word with its leading whitespace, or a run
 *    of whitespace); merges never cross a chunk. Java's \s is ASCII-only unless
 *    UNICODE_CHARACTER_CLASS is set; Rust's (the HF library) is Unicode.
 *  - a tokenizer whose Split regex names `\p{Nd}` (hf_tokenizer.py SPLIT_DIGITS, from a
 *    BPE saved with digits isolated) cuts every digit, ASCII or Devanagari, into a chunk of
 *    its own, the whitespace before a number staying on its first digit: " 710" -> " 7" "1" "0".
 *  - bytes are spelled with GPT-2's bytes-to-unicode table;
 *  - merges are applied lowest rank first.
 * The app's self-test checks prompt ids against the PC tokenizer.
 */
class BpeTokenizer(json: String) {
    private val vocab = HashMap<String, Int>()
    private val idToToken: Array<String>
    private val ranks = HashMap<String, Int>()
    private val byteToChar = CharArray(256)
    private val charToByte = HashMap<Char, Int>()
    private val cache = HashMap<String, IntArray>()
    // Rust's (HF tokenizers) \s is Unicode White_Space. Android's ICU regex rejects
    // UNICODE_CHARACTER_CLASS and its own \s omits U+000B and U+0085, so spell the set out.
    private val ws = "\\t\\n\\u000B\\f\\r \\u0085\\u00A0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000"
    private val split: Pattern
    /** True when the tokenizer.json isolates digits (one token per digit). */
    val digits: Boolean
    val eosId: Int
    /** Ids of the added (special) tokens, EOS among them: never part of plain text. */
    val specialIds: Set<Int>

    init {
        val root = JSONObject(json)
        val model = root.getJSONObject("model")
        digits = splitRegexes(root).any { it.contains("\\p{Nd}") }
        split = if (digits) Pattern.compile("[$ws]*\\p{Nd}|[$ws]*[^$ws\\p{Nd}]+|[$ws]+")
                else Pattern.compile("[$ws]*[^$ws]+|[$ws]+")
        val v = model.getJSONObject("vocab")
        var maxId = 0
        for (k in v.keys()) { val id = v.getInt(k); vocab[k] = id; if (id > maxId) maxId = id }
        val added = root.optJSONArray("added_tokens") ?: JSONArray()
        val special = HashSet<Int>()
        for (i in 0 until added.length()) {
            val t = added.getJSONObject(i); vocab[t.getString("content")] = t.getInt("id")
            maxId = maxOf(maxId, t.getInt("id")); special += t.getInt("id")
        }
        idToToken = Array(maxId + 1) { "" }
        for ((k, id) in vocab) idToToken[id] = k
        val merges = model.getJSONArray("merges")
        for (i in 0 until merges.length()) {
            val m = merges.get(i)
            val (a, b) = if (m is JSONArray) Pair(m.getString(0), m.getString(1))
                         else (m as String).split(" ", limit = 2).let { Pair(it[0], it[1]) }
            ranks[a + "\u0000" + b] = i
        }
        // GPT-2 bytes_to_unicode
        val printable = (('!'.code..'~'.code) + ('¡'.code..'¬'.code) + ('®'.code..'ÿ'.code)).toMutableList()
        val chars = printable.toMutableList()
        var n = 0
        for (b in 0 until 256) if (b !in printable) { printable.add(b); chars.add(256 + n); n++ }
        for (i in printable.indices) { byteToChar[printable[i]] = chars[i].toChar(); charToByte[chars[i].toChar()] = printable[i] }
        eosId = vocab["<|endoftext|>"] ?: error("tokenizer has no <|endoftext|>")
        specialIds = special + eosId
    }

    /** The Regex patterns of the json's Split pre-tokenizers, one or a Sequence of them. */
    private fun splitRegexes(root: JSONObject): List<String> {
        val pre = root.optJSONObject("pre_tokenizer") ?: return emptyList()
        val parts = pre.optJSONArray("pretokenizers")
        val items = if (parts != null) (0 until parts.length()).map { parts.getJSONObject(it) } else listOf(pre)
        return items.filter { it.optString("type") == "Split" }
            .mapNotNull { it.optJSONObject("pattern")?.optString("Regex", null) }
    }

    fun encode(text: String): IntArray {
        val out = ArrayList<Int>()
        val m = split.matcher(text)
        while (m.find()) for (id in encodeChunk(m.group())) out.add(id)
        return out.toIntArray()
    }

    private fun encodeChunk(chunk: String): IntArray = cache.getOrPut(chunk) {
        val bytes = chunk.toByteArray(Charsets.UTF_8)
        var syms = ArrayList<String>(bytes.size)
        for (b in bytes) syms.add(byteToChar[b.toInt() and 0xff].toString())
        while (syms.size > 1) {
            var best = Int.MAX_VALUE; var bestI = -1
            for (i in 0 until syms.size - 1) {
                val r = ranks[syms[i] + "\u0000" + syms[i + 1]] ?: continue
                if (r < best) { best = r; bestI = i }
            }
            if (bestI < 0) break
            val a = syms[bestI]; val b = syms[bestI + 1]
            val next = ArrayList<String>(syms.size)
            var i = 0
            while (i < syms.size) {
                if (i < syms.size - 1 && syms[i] == a && syms[i + 1] == b) { next.add(a + b); i += 2 }
                else { next.add(syms[i]); i++ }
            }
            syms = next
        }
        IntArray(syms.size) { vocab[syms[it]] ?: error("no id for symbol ${syms[it]}") }
    }

    /** Number of token ids (the model's vocabulary). */
    val size: Int get() = idToToken.size


    /** The bytes one token stands for (empty for EOS or an id out of range). */
    fun tokenBytes(id: Int): ByteArray = bytes(listOf(id))

    /** Raw bytes of a token sequence (EOS dropped). Decode with [bytesToText]. */
    fun bytes(ids: List<Int>): ByteArray {
        val bo = ByteArrayOutputStream()
        for (id in ids) {
            if (id == eosId || id >= idToToken.size) continue
            for (c in idToToken[id]) bo.write(charToByte[c] ?: continue)
        }
        return bo.toByteArray()
    }

    /** UTF-8 text of the complete characters only, so streaming never shows a broken half. */
    fun bytesToText(b: ByteArray): String {
        var end = b.size
        // Back off over a trailing incomplete multi-byte sequence.
        var i = b.size - 1; var cont = 0
        while (i >= 0 && (b[i].toInt() and 0xC0) == 0x80 && cont < 3) { i--; cont++ }
        if (i >= 0) {
            val lead = b[i].toInt() and 0xff
            val need = when { lead >= 0xF0 -> 4; lead >= 0xE0 -> 3; lead >= 0xC0 -> 2; else -> 1 }
            if (need > cont + 1) end = i
        }
        return String(b, 0, end, Charsets.UTF_8)
    }
}
