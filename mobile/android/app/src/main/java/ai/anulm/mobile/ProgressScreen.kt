package ai.anulm.mobile

import androidx.compose.material.icons.rounded.Insights
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.time.LocalDate

/**
 * Progress, kind and not stressful: the streak calendar (last 14 days), stars, and per subject or per chapter the
 * steps learned, the best practice score and the topics to look at again. Never red marks, never "failed".
 */
@Composable
fun ProgressScreen(vm: ChatViewModel, kid: KidViewModel, packId: String?) {
    val lang = vm.lang
    val ver by vm.progress.version.collectAsState()
    val subject = packId?.let { kid.subject(it) }
    val subjects = if (subject != null) listOf(subject) else kid.classSubjects
    val stars = remember(ver) { vm.progress.totalStars() }
    val streak = remember(ver, kid.days) { maxOf(vm.progress.streakDays(), Streak.days(kid.days)) }
    val days = remember(kid.days) { Streak.lastDays(kid.days, LocalDate.now(), 14) }

    Column(Modifier.fillMaxSize()) {
        KidTopBar(subject?.let { tr(lang, "${it.name(lang)}: progress", "${it.name(lang)}: प्रगति") } ?: tr(lang, "My progress", "मेरी प्रगति"),
            lang, onBack = { kid.back() }, icon = androidx.compose.material.icons.Icons.Rounded.Insights, subject = subject?.style)
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 18.dp, end = 18.dp, bottom = 28.dp)) {
            item {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.enter(0)) {
                    BigStat("🔥", "$streak", tr(lang, if (streak == 1) "day in a row" else "days in a row", "दिन लगातार"), 0xFFFF6D00, Modifier.weight(1f))
                    BigStat("⭐", "$stars", tr(lang, "stars", "सितारे"), 0xFFFFB300, Modifier.weight(1f))
                }
                Spacer(Modifier.height(12.dp))
                StreakCalendar(days, lang, Modifier.enter(1))
            }
            // A class with no chapters yet: say so kindly (the stars above are kept from any class).
            if (subjects.isEmpty()) item(key = "none") {
                Column(Modifier.fillMaxWidth().padding(top = 22.dp).clip(RoundedCornerShape(24.dp)).background(MaterialTheme.colorScheme.surfaceContainerLow).padding(18.dp)) {
                    Text("🚧", fontSize = 34.sp)
                    val t = tr(lang, "Class ${kid.profile.classNo} chapters are coming soon. Your stars are safe!",
                        "कक्षा ${kid.profile.classNo} के अध्याय जल्द आ रहे हैं। तुम्हारे सितारे सुरक्षित हैं!")
                    Text(t, style = MaterialTheme.typography.titleMedium.fit(t), fontWeight = FontWeight.Bold)
                }
            }
            for (s in subjects) {
                val rows = vm.progress.let { pr -> s.chapters.map { it to pr.chapter(s.packId, it.no) } }
                val f = KidProgressMath.subject(rows.map { (_, p) -> KidProgressMath.chapter(p.stepsDone, p.stepsTotal, p.bestPracticePct) })
                item(key = s.packId) {
                    Row(Modifier.padding(top = 22.dp, bottom = 8.dp).enter(2), verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(40.dp).clip(RoundedCornerShape(13.dp)).background(subjectBrush(s.style)), contentAlignment = Alignment.Center) {
                            SubjectIcon(s.style.key, Modifier.size(24.dp))
                        }
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f)) {
                            val t = s.title(lang)
                            Text(t, style = MaterialTheme.typography.titleMedium.fit(t), fontWeight = FontWeight.Bold)
                            val c = KidProgressMath.cheer(f, lang)
                            Text(c, style = MaterialTheme.typography.bodySmall.fit(c), color = onSoft(s.style.color))
                        }
                        Text("${(f * 100).toInt()}%", fontWeight = FontWeight.Bold, fontSize = 18.sp, color = onSoft(s.style.color))
                    }
                }
                // All chapters for one subject; for the overview only the ones started (a short, happy list).
                val shown = if (subject != null) rows else rows.filter { (_, p) -> p.stepsDone > 0 || p.bestPracticePct >= 0 }
                if (shown.isEmpty()) item(key = s.packId + "-none") {
                    val t = tr(lang, "Not started yet: pick a chapter and press Learn!", "अभी शुरू नहीं किया: कोई अध्याय चुनो और 'सीखो' दबाओ!")
                    Text(t, style = MaterialTheme.typography.bodyMedium.fit(t), color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                items(shown, key = { s.packId + "-" + it.first.no }) { (ch, p) -> ChapterProgressRow(s, ch, p, lang) { kid.go(Route.Chapter(s.packId, ch.no)) } }
            }
            item { Spacer(Modifier.navigationBarsPadding()) }
        }
    }
}

@Composable
private fun BigStat(emoji: String, value: String, label: String, color: Long, modifier: Modifier) {
    Column(modifier.clip(RoundedCornerShape(24.dp)).background(Brush.linearGradient(listOf(soft(color), soft(color).copy(alpha = 0.06f))))
        .semantics(mergeDescendants = true) {}.padding(16.dp)) {
        Text(emoji, fontSize = 30.sp)
        Text(value, fontSize = 34.sp, fontWeight = FontWeight.Black, color = onSoft(color))
        Text(label, style = MaterialTheme.typography.bodyMedium.fit(label), color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** Fourteen days, oldest first: a flame on a study day, an empty circle otherwise; today has a ring. */
@Composable
private fun StreakCalendar(days: List<Pair<LocalDate, Boolean>>, lang: String, modifier: Modifier) {
    val n = days.count { it.second }
    Column(modifier.fillMaxWidth().clip(RoundedCornerShape(24.dp)).background(MaterialTheme.colorScheme.surfaceContainerLow).padding(14.dp)
        .semantics(mergeDescendants = true) { contentDescription = tr(lang, "Studied on $n of the last 14 days", "पिछले 14 में से $n दिन पढ़ाई की") }) {
        val t = tr(lang, "Last 14 days", "पिछले 14 दिन")
        Text(t, style = MaterialTheme.typography.titleSmall.fit(t), fontWeight = FontWeight.Bold)
        Spacer(Modifier.height(10.dp))
        val letters = if (lang == "hi") listOf("सो", "मं", "बु", "गु", "शु", "श", "र") else listOf("M", "T", "W", "T", "F", "S", "S")
        for (week in days.chunked(7)) {
            Row(Modifier.fillMaxWidth().padding(bottom = 6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                for ((d, on) in week) {
                    val today = d == LocalDate.now()
                    Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                        val l = letters[d.dayOfWeek.value - 1]
                        Text(l, style = MaterialTheme.typography.labelSmall.fit(l), color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Box(Modifier.fillMaxWidth().aspectRatio(1f).clip(CircleShape)
                            .background(if (on) Brush.linearGradient(listOf(Color(0xFFFF9800), Color(0xFFFF5722))) else Brush.linearGradient(listOf(soft(0xFF9E9E9E), soft(0xFF9E9E9E))))
                            .then(if (today) Modifier.padding(2.dp) else Modifier), contentAlignment = Alignment.Center) {
                            Text(if (on) "🔥" else "${d.dayOfMonth}", fontSize = if (on) 16.sp else 12.sp,
                                fontWeight = if (today) FontWeight.Black else FontWeight.Normal, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
        }
        val msg = when {
            n == 0 -> tr(lang, "Every big journey starts with one day. Start today! 🌱", "हर बड़ा सफ़र एक दिन से शुरू होता है। आज से शुरू करो! 🌱")
            n < 4 -> tr(lang, "Good start! A little every day works best. 🌟", "अच्छी शुरुआत! रोज़ थोड़ा-थोड़ा पढ़ना सबसे अच्छा है। 🌟")
            else -> tr(lang, "Wow, you study often. Keep it up! 🏆", "वाह, तुम अक्सर पढ़ते हो। ऐसे ही करते रहो! 🏆")
        }
        Text(msg, style = MaterialTheme.typography.bodyMedium.fit(msg), textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth().padding(top = 4.dp))
    }
}

@Composable
private fun ChapterProgressRow(s: KidSubject, ch: KidChapter, p: Progress.ChapterProgress, lang: String, onClick: () -> Unit) {
    val f = KidProgressMath.chapter(p.stepsDone, p.stepsTotal, p.bestPracticePct)
    val title = ch.title(lang)
    TapCard(onClick, Modifier.fillMaxWidth().padding(vertical = 5.dp), color = MaterialTheme.colorScheme.surfaceContainerLow, shape = RoundedCornerShape(20.dp)) {
        Column(Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ProgressRing(f, Color(s.style.color), 44.dp, 5.dp) { Text("${ch.no}", fontWeight = FontWeight.Bold, fontSize = 14.sp) }
                Spacer(Modifier.width(12.dp))
                Text(title, style = MaterialTheme.typography.titleSmall.fit(title), fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f),
                    maxLines = 2, overflow = TextOverflow.Ellipsis)
                if (p.stars > 0) Text("⭐ ${p.stars}", fontWeight = FontWeight.Bold, color = onSoft(0xFFB37800))
            }
            Spacer(Modifier.height(8.dp))
            val learn = if (p.stepsTotal > 0) tr(lang, "Learned ${p.stepsDone} of ${p.stepsTotal} steps", "${p.stepsTotal} में से ${p.stepsDone} कदम सीखे")
                        else tr(lang, "Learn: not started", "सीखना: अभी शुरू नहीं")
            Text(learn, style = MaterialTheme.typography.bodySmall.fit(learn))
            FillBar(if (p.stepsTotal > 0) p.stepsDone.toFloat() / p.stepsTotal else 0f, Color(s.style.color), Modifier.padding(vertical = 4.dp))
            val pr = if (p.bestPracticePct >= 0) tr(lang, "Best practice score: ${p.bestPracticePct}%", "अभ्यास में सबसे अच्छा: ${p.bestPracticePct}%")
                     else tr(lang, "Practice: not tried yet", "अभ्यास: अभी नहीं किया")
            Text(pr, style = MaterialTheme.typography.bodySmall.fit(pr))
            if (p.bestPracticePct >= 0) FillBar(p.bestPracticePct / 100f, Color(0xFFFF7043), Modifier.padding(vertical = 4.dp))
            if (p.weakTopics.isNotEmpty()) {
                val w = tr(lang, "Try again: ", "फिर से देखो: ") + p.weakTopics.take(3).joinToString(" · ")
                Text(w, style = MaterialTheme.typography.bodySmall.fit(w), color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 3, overflow = TextOverflow.Ellipsis)
            }
        }
    }
}

/** Progress maths for the rings and the kind words; pure, tested in KidLogicTest. */
object KidProgressMath {
    /** How far a chapter is, 0..1: half for the Learn steps, half for the best practice score. */
    fun chapter(stepsDone: Int, stepsTotal: Int, bestPracticePct: Int): Float {
        val learn = if (stepsTotal > 0) (stepsDone.toFloat() / stepsTotal).coerceIn(0f, 1f) else 0f
        val practice = if (bestPracticePct >= 0) (bestPracticePct / 100f).coerceIn(0f, 1f) else 0f
        return (learn + practice) / 2f
    }

    /** A subject: the mean of its chapters (0 with none). */
    fun subject(chapters: List<Float>): Float = if (chapters.isEmpty()) 0f else chapters.sum() / chapters.size

    /** Encouragement for where the child is; never a scolding. */
    fun cheer(f: Float, lang: String): String = when {
        f <= 0f -> tr(lang, "Ready when you are! 🚀", "जब चाहो, शुरू करो! 🚀")
        f < 0.3f -> tr(lang, "Great start! 🌱", "बढ़िया शुरुआत! 🌱")
        f < 0.7f -> tr(lang, "You are getting there! 💪", "तुम आगे बढ़ रहे हो! 💪")
        f < 1f -> tr(lang, "Almost done! ✨", "बस थोड़ा और! ✨")
        else -> tr(lang, "All done, superstar! 🏆", "सब पूरा, शाबाश! 🏆")
    }
}
