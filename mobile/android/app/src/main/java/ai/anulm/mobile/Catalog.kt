package ai.anulm.mobile

import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.util.zip.ZipInputStream

/**
 * What the kid screens list: the subjects of a class and their chapters and topics, read from the study packs on the
 * phone (assets/packs and files/packs) without loading the model, so the home screen is ready at once. Only
 * manifest.json, chunks.jsonl and demo.json are read from each pack; pictures and vectors are skipped. This is the
 * packs' own table of contents, not a second copy of the course: ChatViewModel.chapters (the Learn work) has the
 * same list once the model has loaded.
 */
data class KidChapter(val no: Int, val titleEn: String, val titleHi: String, val topicsEn: List<String>, val topicsHi: List<String>) {
    fun title(lang: String) = if (lang == "hi") titleHi.ifBlank { titleEn } else titleEn.ifBlank { titleHi }
    fun topics(lang: String) = if (lang == "hi") topicsHi.ifEmpty { topicsEn } else topicsEn.ifEmpty { topicsHi }
}

data class KidSubject(val packId: String, val classNo: Int, val subject: String, val titleEn: String, val titleHi: String,
                      val chapters: List<KidChapter>, val demo: Boolean) {
    fun title(lang: String) = if (lang == "hi") titleHi else titleEn
    /** Just the subject word ("Maths", "गणित"), for cards that already say the class. */
    fun name(lang: String) = SubjectStyle.of(subject).let { if (lang == "hi") it.hi else it.en }
    val style get() = SubjectStyle.of(subject)
    fun chapter(no: Int) = chapters.firstOrNull { it.no == no }
}

/** One colour, a second colour for the gradient, and an emoji per subject. */
data class SubjectStyle(val key: String, val en: String, val hi: String, val emoji: String, val color: Long, val color2: Long) {
    companion object {
        val ALL = listOf(
            SubjectStyle("maths", "Maths", "गणित", "➗", 0xFF6C3CE0, 0xFF9C6BFF),
            SubjectStyle("science", "Science", "विज्ञान", "🔬", 0xFF00897B, 0xFF26C6A6),
            SubjectStyle("english", "English", "अंग्रेज़ी", "🔤", 0xFFE65100, 0xFFFF8F3A),
            SubjectStyle("hindi", "Hindi", "हिंदी", "अ", 0xFFC2185B, 0xFFF0508A),
            SubjectStyle("social", "Social Science", "सामाजिक विज्ञान", "🌏", 0xFF1565C0, 0xFF42A0F5),
        )
        private val OTHER = SubjectStyle("other", "Study", "पढ़ाई", "📘", 0xFF455A64, 0xFF78909C)
        fun of(key: String) = ALL.firstOrNull { it.key == key } ?: OTHER
        /** Subjects in this order on the home screen. */
        fun order(key: String) = ALL.indexOfFirst { it.key == key }.let { if (it < 0) 99 else it }
    }
}

object KidCatalog {
    /** A pack's subject and chapters from its manifest, chunk lines and demo.json (null when it has no chapters). */
    fun parse(manifest: JSONObject, chunkLines: Sequence<String>, demo: JSONObject?): KidSubject? {
        val id = manifest.optString("pack_id").ifBlank { return null }
        val cls = manifest.optInt("class", 0)
        val subject = manifest.optString("subject")
        class Acc(var en: String = "", var hi: String = "", val tEn: LinkedHashSet<String> = LinkedHashSet(), val tHi: LinkedHashSet<String> = LinkedHashSet())
        val byNo = sortedMapOf<Int, Acc>()
        for (line in chunkLines) {
            val l = line.trim(); if (l.isEmpty()) continue
            val o = runCatching { JSONObject(l) }.getOrNull() ?: continue
            val no = o.optInt("chapter_no", 0).takeIf { it > 0 } ?: continue
            val a = byNo.getOrPut(no) { Acc() }
            val ch = o.optString("chapter"); val topic = o.optString("topic")
            if (o.optString("lang", "hi") == "en") { if (a.en.isBlank()) a.en = ch; if (topic.isNotBlank()) a.tEn += topic }
            else { if (a.hi.isBlank()) a.hi = ch; if (topic.isNotBlank()) a.tHi += topic }
        }
        if (byNo.isEmpty()) return null
        val st = SubjectStyle.of(subject)
        val title = demo?.optJSONObject("title")
        val en = title?.optString("en")?.takeIf { it.isNotBlank() } ?: "Class $cls ${st.en}"
        val hi = title?.optString("hi")?.takeIf { it.isNotBlank() } ?: "कक्षा $cls ${st.hi}"
        return KidSubject(id, cls, subject, en, hi, byNo.map { (no, a) -> KidChapter(no, a.en, a.hi, a.tEn.toList(), a.tHi.toList()) }, demo != null)
    }

    /** Reads the three small files of a pack zip; skips the rest without keeping it. */
    fun read(input: InputStream): KidSubject? {
        var man: JSONObject? = null; var chunks: String? = null; var demo: JSONObject? = null
        ZipInputStream(input.buffered()).use { z ->
            while (true) {
                val e = z.nextEntry ?: break
                when (e.name.substringAfterLast('/')) {
                    "manifest.json" -> man = JSONObject(String(z.readBytes(), Charsets.UTF_8))
                    "chunks.jsonl" -> chunks = String(z.readBytes(), Charsets.UTF_8)
                    "demo.json" -> demo = JSONObject(String(z.readBytes(), Charsets.UTF_8))
                }
            }
        }
        return parse(man ?: return null, (chunks ?: return null).lineSequence(), demo)
    }

    /** Every pack on the phone, one per pack_id (the highest version, a downloaded one first), in subject order. */
    fun load(ctx: android.content.Context): List<KidSubject> {
        data class V(val s: KidSubject, val version: Double)
        val best = LinkedHashMap<String, V>()
        fun add(version: Double, s: KidSubject?) {
            s ?: return
            val have = best[s.packId]
            if (have == null || version > have.version) best[s.packId] = V(s, version)
        }
        fun versionOf(name: String) = Regex("_v(\\d+(?:\\.\\d+)?)\\.pack$").find(name)?.groupValues?.get(1)?.toDoubleOrNull() ?: 0.0
        File(ctx.filesDir, "packs").listFiles { f -> f.name.endsWith(".pack") }?.sortedBy { it.name }?.forEach { f ->
            add(versionOf(f.name) + 0.001, runCatching { f.inputStream().use { read(it) } }.getOrNull())
        }
        runCatching { ctx.assets.list("packs") }.getOrNull()?.filter { it.endsWith(".pack") }?.sorted()?.forEach { n ->
            add(versionOf(n), runCatching { ctx.assets.open("packs/$n").use { read(it) } }.getOrNull())
        }
        return sorted(best.values.map { it.s })
    }

    fun sorted(all: List<KidSubject>) = all.sortedWith(compareBy({ it.classNo }, { SubjectStyle.order(it.subject) }, { it.packId }))

    /** The subjects for [classNo]; classes with no packs get none (the screen says "coming soon"). */
    fun forClass(all: List<KidSubject>, classNo: Int) = all.filter { it.classNo == classNo }

    /** Classes that have at least one pack. */
    fun classesWithPacks(all: List<KidSubject>): Set<Int> = all.map { it.classNo }.toSet()
}
