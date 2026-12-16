package ai.anulm.mobile

import kotlin.math.sqrt

/**
 * The small, pure parts of meaning (vector) search, kept apart from ONNX Runtime so they run in JVM tests:
 * float16 decoding of a pack's vectors.f16, Matryoshka truncation, dot-product ranking and reciprocal rank
 * fusion of the keyword and vector rankings.
 *
 * Why plain arrays and not sqlite-vec: a pack has hundreds to a few thousand chunks; 102 chunks x 256 dims is
 * 26k multiply-adds per question (well under a millisecond on the phone), and even 5,000 chunks is 1.3M (a few
 * ms). Android's system SQLite cannot load extensions, so sqlite-vec would mean shipping a second SQLite build
 * for no gain at this size (edtech/packs/REVIEW_vector_search.md).
 */
object VecMath {
    /** IEEE 754 half (bits in the low 16 bits) to float; android.util.Half is not in JVM tests. */
    fun halfToFloat(h: Int): Float {
        val sign = (h ushr 15) and 1
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x3FF
        val bits = when {
            exp == 0 && mant == 0 -> sign shl 31
            exp == 0 -> {                                   // subnormal: normalise
                var e = -1; var m = mant
                while (m and 0x400 == 0) { m = m shl 1; e++ }
                (sign shl 31) or ((127 - 15 - e) shl 23) or ((m and 0x3FF) shl 13)
            }
            exp == 31 -> (sign shl 31) or (0xFF shl 23) or (mant shl 13)
            else -> (sign shl 31) or ((exp - 15 + 127) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }

    /** [count] x [dims] little-endian float16 rows -> one row-major FloatArray. */
    fun readF16(b: ByteArray, count: Int, dims: Int): FloatArray {
        require(b.size == count * dims * 2) { "vectors: ${b.size} bytes, want ${count * dims * 2}" }
        return FloatArray(count * dims) { i -> halfToFloat((b[2 * i].toInt() and 0xFF) or ((b[2 * i + 1].toInt() and 0xFF) shl 8)) }
    }

    /** The first [dims] numbers of [v], L2-normalised (Matryoshka: EmbeddingGemma's 768 -> 512/256/128). */
    fun truncate(v: FloatArray, dims: Int): FloatArray {
        val d = minOf(dims, v.size)
        var s = 0.0
        for (i in 0 until d) s += v[i].toDouble() * v[i]
        val n = sqrt(s).coerceAtLeast(1e-12).toFloat()
        return FloatArray(d) { v[it] / n }
    }

    /** Cosine of [q] (normalised, length dims) with every row of [m] (normalised rows), best [k] first. */
    fun top(m: FloatArray, dims: Int, q: FloatArray, k: Int): List<Pair<Int, Float>> {
        require(q.size == dims && m.size % dims == 0)
        val n = m.size / dims
        val s = FloatArray(n)
        for (r in 0 until n) {
            var acc = 0f; val o = r * dims
            for (j in 0 until dims) acc += m[o + j] * q[j]
            s[r] = acc
        }
        return (0 until n).sortedWith(compareByDescending<Int> { s[it] }.thenBy { it }).take(k).map { it to s[it] }
    }

    /** Reciprocal rank fusion: sum of 1 / (k + rank) over the rankings (rank from 1); best first, ties by id. */
    fun rrf(rankings: List<List<Int>>, k: Int = 60): List<Pair<Int, Double>> {
        val s = HashMap<Int, Double>()
        for (r in rankings) r.forEachIndexed { i, id -> s[id] = (s[id] ?: 0.0) + 1.0 / (k + i + 1) }
        return s.entries.sortedWith(compareByDescending<Map.Entry<Int, Double>> { it.value }.thenBy { it.key }).map { it.key to it.value }
    }
}
