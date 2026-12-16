package ai.anulm.sdk.rag

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class RulesTest {
    @Test fun rrfSumsReciprocalRanksAndBreaksTiesByKey() {
        val r = Rules.rrf(listOf(listOf(3L, 1L, 2L), listOf(1L, 4L)), k = 60)
        assertEquals(listOf(1L, 3L, 4L, 2L), r.map { it.first })
        assertEquals(1.0 / 62 + 1.0 / 61, r[0].second, 1e-12)
        assertEquals(1.0 / 61, r[1].second, 1e-12)
        // 4 and 2 both second-or-third in one list: 4 is rank 2 (1/62), 2 is rank 3 (1/63)
        val tie = Rules.rrf(listOf(listOf(5L), listOf(2L)), k = 60)
        assertEquals(listOf(2L, 5L), tie.map { it.first })    // same score: lower key first
    }

    @Test fun rrfOfOneListKeepsItsOrder() {
        assertEquals(listOf(9L, 2L, 7L), Rules.rrf(listOf(listOf(9L, 2L, 7L))).map { it.first })
        assertTrue(Rules.rrf(listOf(emptyList(), emptyList())).isEmpty())
    }

    @Test fun acceptRuleWordsOrCosine() {
        assertTrue(Rules.accept(shared = 2, queryWords = 4, cosine = Double.NaN, minCosine = 0.40))   // 2 of 4 words
        assertFalse(Rules.accept(shared = 2, queryWords = 5, cosine = Double.NaN, minCosine = 0.40))  // less than half
        assertFalse(Rules.accept(shared = 1, queryWords = 1, cosine = Double.NaN, minCosine = 0.40))  // one word is not enough
        assertTrue(Rules.accept(shared = 0, queryWords = 3, cosine = 0.40, minCosine = 0.40))         // meaning match
        assertFalse(Rules.accept(shared = 0, queryWords = 3, cosine = 0.399, minCosine = 0.40))
        assertTrue(Rules.accept(shared = 0, queryWords = 3, cosine = 0.35, minCosine = 0.30))         // configurable
    }

    @Test fun filterSqlInFixedOrderWithArgs() {
        assertEquals("" to emptyList<Any?>(), Filter.NONE.sql("c."))
        val (sql, args) = Filter(classNo = 10, subject = "maths", language = "hi", chapter = "त्रिभुज").sql("c.")
        assertEquals(" AND c.class = ? AND c.subject = ? AND c.language = ? AND c.chapter = ?", sql)
        assertEquals(listOf<Any?>(10, "maths", "hi", "त्रिभुज"), args)
        assertEquals(" AND language = ?" to listOf<Any?>("en"), Filter(language = "en").sql(""))
    }

    @Test fun truncateCutsAndNormalises() {
        val v = Rules.truncate(floatArrayOf(3f, 4f, 100f), 2)
        assertArrayEquals(floatArrayOf(0.6f, 0.8f), v, 1e-6f)
        assertEquals(2, Rules.truncate(floatArrayOf(1f, 0f), 256).size)        // shorter vector: kept whole
    }

    @Test fun f32BlobRoundTripsLittleEndian() {
        val v = floatArrayOf(1f, -0.5f, 0.25f)
        val b = Rules.f32Blob(v)
        assertEquals(12, b.size)
        assertEquals(0x3F.toByte(), b[3]); assertEquals(0x80.toByte(), b[2])  // 1.0f = 0x3F800000, LE
        assertArrayEquals(v, Rules.fromF32Blob(b), 0f)
    }

    @Test fun halfFloatDecoding() {
        assertEquals(1.0f, Pack.halfToFloat(0x3C00), 0f)
        assertEquals(-2.0f, Pack.halfToFloat(0xC000), 0f)
        assertEquals(0.0f, Pack.halfToFloat(0x0000), 0f)
        assertTrue(abs(Pack.halfToFloat(0x0001) - 5.96e-8f) < 1e-9f)            // smallest subnormal
        assertArrayEquals(floatArrayOf(1f, 0.5f), Pack.readF16(byteArrayOf(0x00, 0x3C, 0x00, 0x38), 2, 1), 0f)
    }

    @Test fun textNormMatchesTheAppsWordRule() {
        // PageText.words: lower case, stop words out, Hindi vowel signs and virama removed, distinct.
        assertEquals(listOf("नयम"), TextNorm.words("नियम"))
        assertEquals(TextNorm.words("नियम"), TextNorm.words("नयिम"))                // OCR order of ि
        assertEquals(listOf("ap", "ka", "10th", "term", "kaise", "nikale"), TextNorm.words("AP ka 10th term kaise nikale"))
        assertEquals(listOf("गल", "आयतन"), TextNorm.words("गोले का आयतन"))
        assertEquals(listOf("sum", "terms"), TextNorm.words("The sum of the terms, the SUM"))
    }

    @Test fun textNormV2JoinersAndNfc() {
        // ZWJ / ZWNJ after a virama (keyboards' explicit half forms) no longer split a word
        assertEquals(TextNorm.words("क्षेत्रफल"), TextNorm.words("क्\u200Dषेत्रफल"))
        assertEquals(TextNorm.words("क्षेत्रफल"), TextNorm.words("क्\u200Cषेत्रफल"))
        assertEquals(listOf("कषतरफल"), TextNorm.words("क्\u200Dषेत्रफल"))
        assertEquals(listOf("क", "षतरफल"), TextNorm.words("क्\u200Dषेत्रफल", clean = false))   // pagetext-v1 split it
        // a nukta letter as one code point (U+095B) or two (ज + U+093C) is one word
        assertEquals(TextNorm.words("ज\u093Cमीन"), TextNorm.words("\u095Bमीन"))
        assertEquals(TextNorm.queryWords("\u095Bमीन का क्षेत्रफल"), TextNorm.queryWords("ज़मीन का क्षेत्रफल"))
        assertEquals("pagetext-v2", TextNorm.VERSION)
        assertEquals("unicode61 remove_diacritics 2 categories 'L* N* Co M*'", PackStore.TOKENIZE)
        assertTrue(PackStore.ddl(0).any { it.contains("tokenize = \"${PackStore.TOKENIZE}\"") })
    }

    @Test fun queryWordsDropAskingWordsAndFtsQueryQuotes() {
        assertEquals(listOf("तरभज"), TextNorm.queryWords("त्रिभुज आसान भाषा में समझाइए"))
        assertEquals(listOf("ap", "ka", "10th", "term", "nikale"), TextNorm.queryWords("AP ka 10th term kaise nikale"))
        assertEquals("\"ap\" OR \"term\"", TextNorm.ftsQuery(listOf("ap", "term")))
        assertEquals("\"a\"\"b\"", TextNorm.ftsQuery(listOf("a\"b")))
        assertNull(TextNorm.ftsQuery(emptyList()))
    }
}
