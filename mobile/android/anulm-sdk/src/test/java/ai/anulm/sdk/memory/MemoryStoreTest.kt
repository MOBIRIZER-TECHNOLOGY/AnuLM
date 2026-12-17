package ai.anulm.sdk.memory

import ai.anulm.sdk.rag.QueryEmbedder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class MemoryStoreTest {
    private fun tmp(): File = Files.createTempDirectory("mem").toFile().resolve("memory.json")

    /** A stand-in for EmbeddingGemma: words (prompt dropped) hashed into 64 numbers, plus a synonym table, so
     *  "exam" and "test" land close as a real model puts them. */
    private class FakeEmbedder : QueryEmbedder {
        override val modelSha256 = "fake"
        private val same = mapOf("test" to "exam", "परीक्षा" to "exam", "pariksha" to "exam")
        override fun embed(text: String): FloatArray {
            val v = FloatArray(64)
            val body = text.substringAfter("query: ").substringAfter("text: ")
            for (w in MemoryStore.words(body)) v[Math.floorMod((same[w] ?: w).hashCode(), 64)] += 1f
            return v
        }
    }

    @Test fun factsByWordsWithoutAModel() {
        val m = MemoryStore(tmp())
        m.add(MemoryStore.Kind.FACT, "my exam is on 20 March")
        m.add(MemoryStore.Kind.FACT, "my best friend is Riya")
        assertEquals("my exam is on 20 March", m.search("when is my exam?").first().item.text)
        assertTrue(m.search("what colour is the sky").isEmpty())
    }

    @Test fun factsByMeaning() {
        val m = MemoryStore(tmp(), FakeEmbedder())
        m.add(MemoryStore.Kind.FACT, "my exam is on 20 March")
        m.add(MemoryStore.Kind.FACT, "my best friend is Riya")
        // no word in common with the fact; the meaning matches
        val h = m.search("when is the test", kinds = setOf(MemoryStore.Kind.FACT)).first()
        assertEquals("my exam is on 20 March", h.item.text)
        assertFalse(h.cosine.isNaN())
    }

    @Test fun keptOnDiskAndForgotten() {
        val f = tmp()
        val m = MemoryStore(f, FakeEmbedder())
        val a = m.add(MemoryStore.Kind.FACT, "my exam is on 20 March")
        m.add(MemoryStore.Kind.EPISODE, "studied Science chapter 4", mapOf("pack" to "class6_science"), at = 1000L)
        val again = MemoryStore(f, FakeEmbedder())
        assertEquals(2, again.size())
        assertEquals("class6_science", again.all(MemoryStore.Kind.EPISODE).first().tags["pack"])
        assertTrue(again.forget(a.id))
        assertEquals(1, MemoryStore(f).size())
        again.clear()
        assertEquals(0, MemoryStore(f).size())
    }

    @Test fun sameTextOnceAndEpisodesByTime() {
        val m = MemoryStore(tmp())
        m.add(MemoryStore.Kind.FACT, "My exam is on 20 March")
        m.add(MemoryStore.Kind.FACT, "my exam is on 20 march.")
        assertEquals(1, m.size())
        m.add(MemoryStore.Kind.EPISODE, "studied maths chapter 2", at = 100L)
        m.add(MemoryStore.Kind.EPISODE, "studied science chapter 4", at = 5000L)
        val recent = m.search("studied", kinds = setOf(MemoryStore.Kind.EPISODE), since = 1000L)
        assertEquals(listOf("studied science chapter 4"), recent.map { it.item.text })
    }

    @Test fun upsertKeepsOneLinePerKey() {
        val m = MemoryStore(tmp())
        m.upsert(MemoryStore.Kind.EPISODE, "learn|sci|4|day1", "Science 4: 2 of 10 steps")
        m.upsert(MemoryStore.Kind.EPISODE, "learn|sci|4|day1", "Science 4: 5 of 10 steps")
        m.upsert(MemoryStore.Kind.EPISODE, "learn|sci|4|day2", "Science 4: 9 of 10 steps")
        assertEquals(listOf("Science 4: 5 of 10 steps", "Science 4: 9 of 10 steps"), m.all().map { it.text })
    }

    @Test fun oldestEpisodesGoFirst() {
        var t = 0L
        val m = MemoryStore(tmp(), now = { ++t }, maxItems = 3)
        m.add(MemoryStore.Kind.FACT, "fact one")
        m.add(MemoryStore.Kind.EPISODE, "episode one")
        m.add(MemoryStore.Kind.EPISODE, "episode two")
        m.add(MemoryStore.Kind.EPISODE, "episode three")
        assertEquals(listOf("fact one", "episode two", "episode three"), m.all().map { it.text })
    }

    @Test fun aBrokenFileIsAnEmptyMemory() {
        val f = tmp()
        f.parentFile.mkdirs()
        f.writeText("{not json")
        val m = MemoryStore(f)
        assertEquals(0, m.size())
        m.add(MemoryStore.Kind.FACT, "x is y")
        assertEquals(1, MemoryStore(f).size())
    }
}
