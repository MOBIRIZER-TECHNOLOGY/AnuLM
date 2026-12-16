package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Learn, Practice and the answer sheet on the real Class 6 demo packs (src/main/assets/packs). */
class Class6LearnPacksTest {
    private val packs = File("src/main/assets/packs").listFiles { f -> f.name.startsWith("class6_") && f.name.endsWith(".pack") }!!
        .sortedBy { it.name }.map { f -> f.inputStream().use { StudyPack.read(it) } }

    @Test fun everyStepAcceptsItsOwnAnswerAndRefusesAWrongOne() {
        var n = 0
        for (p in packs) for (s in p.learn) {
            assertEquals("${s.id} answer", Learn.Verdict.RIGHT, Learn.judge(s, s.answer))
            if (s.type == "mcq") for (o in s.options.filter { it != s.answer })
                assertEquals("${s.id} option $o", Learn.Verdict.WRONG, Learn.judge(s, o))
            Answers.num(s.answer)?.let { v -> assertEquals("${s.id} off by 7", Learn.Verdict.WRONG, Learn.judge(s, Learn.fmt(v + 7))) }
            n++
        }
        assertTrue("learn steps: $n", n > 300)
    }

    @Test fun everyChapterHasAPracticeSetThatMarksRightAnswersFull() {
        for (p in packs) for (l in listOf("en", "hi")) for (ch in ChapterInfo.of(p)) {
            val qs = Practice.fromChapter(p, ch.no, l)
            if (p.chunks.none { it.chapterNo == ch.no && it.lang == l }) continue
            assertTrue("${p.id} $l ch${ch.no}: ${qs.size} questions", qs.size in 4..10)
            for (q in qs) {
                val right = if (q.kind == "short" && q.numbers.isNotEmpty()) Learn.fmt(q.numbers.first()) else q.answer
                assertEquals("${p.id} $l ${q.src} ${q.q} / $right", q.marks, Practice.mark(q, right, l).score)
                if (q.kind == "mcq") assertTrue(q.options.contains(q.answer))
            }
            // Learn works for every chapter (own steps or made ones)
            assertTrue("${p.id} $l ch${ch.no} steps", Learn.steps(p, ch.no, l).size >= 2)
        }
    }

    @Test fun demoPagesMakeAPracticeSet() {
        for (p in packs) for (l in listOf("en", "hi")) {
            val ps = p.demo!!.getJSONObject("page_scan").getJSONObject(l)
            val lines = listOf(ps.getString("heading")) + (0 until ps.getJSONArray("lines").length()).map { ps.getJSONArray("lines").getString(it) }
            val qs = Practice.fromPage(lines, l, p)
            assertTrue("${p.id} $l page: ${qs.size}", qs.size >= 4)
            for (q in qs) assertEquals("${p.id} $l ${q.q}", q.marks, Practice.mark(q, q.answer, l).score)
        }
    }

    @Test fun bundledAnswerSheetsLoseMarksExactlyWhereMeant() {
        for (p in packs) for (l in listOf("en", "hi")) {
            val sh = p.demo!!.getJSONObject("answer_sheet").getJSONObject(l)
            val ids = (0 until sh.getJSONArray("questions").length()).map { sh.getJSONArray("questions").getString(it) }
            val lines = (0 until sh.getJSONArray("handwritten").length()).map { sh.getJSONArray("handwritten").getString(it) }
            val want = (0 until sh.getJSONArray("wrong").length()).map { sh.getJSONArray("wrong").getInt(it) }
            val qs = Practice.fromIds(p, ids)
            assertEquals(ids.size, qs.size)
            val m = Paper.check(qs, lines, l)
            assertEquals("${p.id} $l " + m.joinToString { "${it.q.no}:${it.score}/${it.q.marks} ${it.note}" }, want, m.filter { !it.ok }.map { it.q.no })
            assertTrue(p.extra("sheet_$l.jpg") != null)
        }
    }
}
