package ai.anulm.mobile

import java.util.PriorityQueue

/**
 * EmbeddingGemma's tokenizer (Gemma 3 SentencePiece BPE, 262,144 pieces) in plain Kotlin, read from the
 * model's own tokenizer.model, so no native tokenizer library is needed. A line-by-line port of
 * edtech/packs/vectors/gemma_tok.py, which gives the same ids as the reference (sentencepiece and the HF
 * tokenizer.json) on all 2,435 pack texts and 449 search prompts.
 *
 *  1. spaces become "▁" (no dummy prefix, no other normalisation);
 *  2. user-defined pieces (newline runs, "▁▁" runs, <table> tags ...) are cut out first, longest match;
 *  3. the rest starts as one symbol per code point; a code point with no piece becomes its UTF-8 bytes (<0xXX>);
 *  4. the adjacent pair whose joined text is a normal piece with the highest score merges first (leftmost on a
 *     tie), until no pair joins;
 *  5. framed as <bos> ... <eos>.
 */
class GemmaTokenizer private constructor(
    private val normal: HashMap<String, Int>, private val score: FloatArray,
    private val user: HashMap<String, Int>, private val byteId: IntArray, private val unk: Int,
) {
    private val maxUser = user.keys.maxOfOrNull { it.codePointCount(0, it.length) } ?: 0

    fun encode(text: String, frame: Boolean = true): IntArray {
        val cps = text.replace(' ', '▁').codePoints().toArray().map { String(Character.toChars(it)) }
        val ids = ArrayList<Int>()
        if (frame) ids += BOS
        var start = 0; var i = 0
        while (i < cps.size) {
            var hit: String? = null
            for (len in minOf(maxUser, cps.size - i) downTo 1) {
                val s = cps.subList(i, i + len).joinToString("")
                if (s in user) { hit = s; break }
            }
            if (hit == null) { i++; continue }
            bpe(cps.subList(start, i), ids); ids += user.getValue(hit)
            i += hit.codePointCount(0, hit.length); start = i
        }
        bpe(cps.subList(start, cps.size), ids)
        if (frame) ids += EOS
        return ids.toIntArray()
    }

    private class Cand(val score: Float, val a: Int, val left: String, val right: String)

    private fun bpe(cps: List<String>, out: MutableList<Int>) {
        val n = cps.size
        if (n == 0) return
        val sym = cps.toTypedArray()
        val prev = IntArray(n) { it - 1 }
        val next = IntArray(n) { if (it == n - 1) -1 else it + 1 }
        val alive = BooleanArray(n) { true }
        val heap = PriorityQueue<Cand>(compareByDescending<Cand> { it.score }.thenBy { it.a })
        fun push(a: Int) {
            val b = next[a]
            if (b < 0) return
            val id = normal[sym[a] + sym[b]] ?: return
            heap.add(Cand(score[id], a, sym[a], sym[b]))
        }
        for (a in 0 until n - 1) push(a)
        while (heap.isNotEmpty()) {
            val c = heap.poll()
            val a = c.a
            if (!alive[a]) continue
            val b = next[a]
            if (b < 0 || !alive[b] || sym[a] != c.left || sym[b] != c.right) continue     // stale
            sym[a] = c.left + c.right; alive[b] = false
            next[a] = next[b]
            if (next[b] >= 0) prev[next[b]] = a
            if (prev[a] >= 0) push(prev[a])
            push(a)
        }
        var i = 0
        while (i in 0 until n) {
            if (alive[i]) {
                val id = normal[sym[i]]
                if (id != null) out += id
                else for (b in sym[i].toByteArray(Charsets.UTF_8)) out += byteId[b.toInt() and 0xFF].takeIf { it >= 0 } ?: unk
                i = next[i]
            } else i++
        }
    }

    companion object {
        const val PAD = 0; const val EOS = 1; const val BOS = 2
        private const val NORMAL = 1; private const val UNKNOWN = 2; private const val USER = 4; private const val BYTE = 6

        /** Reads a SentencePiece ModelProto (tokenizer.model): field 1 is the repeated piece {1 text, 2 score, 3 type}. */
        fun read(b: ByteArray): GemmaTokenizer {
            val normal = HashMap<String, Int>(1 shl 19); val user = HashMap<String, Int>()
            val scores = ArrayList<Float>(1 shl 18); val byteId = IntArray(256) { -1 }
            var unk = 0
            var i = 0
            fun varint(): Long { var v = 0L; var s = 0; while (true) { val x = b[i++].toInt() and 0xFF; v = v or ((x and 0x7F).toLong() shl s); s += 7; if (x < 0x80) return v } }
            fun skip(wt: Int) { when (wt) { 0 -> varint(); 1 -> i += 8; 2 -> { val n = varint().toInt(); i += n }; 5 -> i += 4; else -> error("tokenizer.model: wire type $wt") } }
            while (i < b.size) {
                val key = varint().toInt()
                if (key ushr 3 != 1 || key and 7 != 2) { skip(key and 7); continue }
                val end = varint().toInt() + i
                var text = ""; var sc = 0f; var type = NORMAL
                while (i < end) {
                    val k = varint().toInt()
                    when {
                        k == (1 shl 3 or 2) -> { val n = varint().toInt(); text = String(b, i, n, Charsets.UTF_8); i += n }
                        k == (2 shl 3 or 5) -> { sc = java.lang.Float.intBitsToFloat((b[i].toInt() and 0xFF) or ((b[i + 1].toInt() and 0xFF) shl 8) or
                            ((b[i + 2].toInt() and 0xFF) shl 16) or ((b[i + 3].toInt() and 0xFF) shl 24)); i += 4 }
                        k == (3 shl 3 or 0) -> type = varint().toInt()
                        else -> skip(k and 7)
                    }
                }
                val id = scores.size
                scores += sc
                when (type) {
                    NORMAL -> normal[text] = id
                    USER -> user[text] = id
                    BYTE -> Regex("""<0x([0-9A-Fa-f]{2})>""").matchEntire(text)?.let { byteId[it.groupValues[1].toInt(16)] = id }
                    UNKNOWN -> unk = id
                }
            }
            check(normal.isNotEmpty()) { "tokenizer.model has no pieces" }
            return GemmaTokenizer(normal, scores.toFloatArray(), user, byteId, unk)
        }
    }
}
