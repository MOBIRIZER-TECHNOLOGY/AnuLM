package ai.anulm.mobile

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.DocumentScanner
import androidx.compose.material.icons.rounded.FactCheck
import androidx.compose.material.icons.rounded.RecordVoiceOver
import androidx.compose.material.icons.rounded.PhotoCamera
import androidx.compose.material.icons.automirrored.rounded.Chat
import androidx.compose.foundation.layout.offset
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * The child's home: hello with name and avatar, streak and stars, "continue where you left", one big colourful card
 * per subject of their class. The quick tools (ask, scan a page, check my copy, voice tutor) are one row near the top.
 */
@Composable
fun KidHome(vm: ChatViewModel, kid: KidViewModel, act: KidActions) {
    val lang = vm.lang
    val p = kid.profile
    val subjects = kid.classSubjects
    val ver by vm.progress.version.collectAsState()
    val stars = remember(ver) { vm.progress.totalStars() }
    val streak = remember(ver, kid.days) { maxOf(vm.progress.streakDays(), Streak.days(kid.days)) }
    val last = remember(ver, kid.nav, subjects) { kid.store.last()?.takeIf { l -> subjects.any { it.packId == l.packId } } }
    val party = rememberCelebrator()
    LaunchedEffect(kid.welcome) { if (kid.welcome) { party.fire(CelebrateKind.CONFETTI); kid.welcome = false } }

    Box(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 18.dp, end = 18.dp, bottom = 28.dp)) {
            item {
                Row(Modifier.statusBarsPadding().fillMaxWidth().padding(top = 10.dp).enter(0), verticalAlignment = Alignment.CenterVertically) {
                    TapCard({ kid.go(Route.Settings) }, shape = CircleShape, label = tr(lang, "My profile", "मेरी प्रोफ़ाइल")) { AvatarBubble(p.avatar, 58.dp, lang = lang) }
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f)) {
                        val hi = tr(lang, "Hello 👋", "नमस्ते 👋")
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(hi, style = MaterialTheme.typography.labelLarge.fit(hi), color = MaterialTheme.colorScheme.onSurfaceVariant)
                            // "फिर सुनाओ" (UI point 17) beside the greeting, so the name and class keep their width
                            Box(Modifier.size(36.dp), contentAlignment = Alignment.Center) {
                                ReplayButton(tr(lang, "Hello ${p.name}. What shall we do? Check your copy, ask, scan a page, or read aloud.",
                                    "नमस्ते ${p.name}। आज क्या करें? कॉपी जँचवाओ, कुछ पूछो, पेज स्कैन करो, या बोलकर पढ़ो।"), lang)
                            }
                        }
                        val hello = p.name.ifBlank { tr(lang, "Friend", "दोस्त") }
                        Text(hello, style = MaterialTheme.typography.headlineSmall.fit(hello), fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        val sub = tr(lang, "Class ${p.classNo} · ${if (p.board == Profile.BOARD_BIHAR) "Bihar Board" else "CBSE"}",
                            "कक्षा ${p.classNo} · ${if (p.board == Profile.BOARD_BIHAR) "बिहार बोर्ड" else "CBSE"}")
                        Text(sub, style = MaterialTheme.typography.bodyMedium.fit(sub), color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    LangToggle(lang) { vm.lang = it }
                    IconButton(onClick = { kid.go(Route.Settings) }) { Icon(Icons.Rounded.Settings, tr(lang, "Settings", "सेटिंग")) }
                }
                Spacer(Modifier.height(14.dp))
                // wraps instead of scrolling: a chip cut at the edge ("My progres") does not look like it scrolls
                @OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)
                androidx.compose.foundation.layout.FlowRow(Modifier.enter(1), horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    StatChip("🔥", tr(lang, if (streak == 1) "1 day" else "$streak days", "$streak दिन"), soft(0xFFFF6D00), onSoft(0xFFFF6D00),
                        onClick = { kid.go(Route.Progress()) })
                    StatChip("⭐", tr(lang, if (stars == 1) "1 star" else "$stars stars", "$stars सितारे"), soft(0xFFFFB627), onSoft(0xFFB37800), onClick = { kid.go(Route.Progress()) })
                    StatChip("📊", tr(lang, "My progress", "मेरी प्रगति"), soft(0xFF5E35B1), onSoft(0xFF5E35B1), onClick = { kid.go(Route.Progress()) })
                }
            }
            // The four tools a child uses most, one tap each, on the first screen (they were below every subject card,
            // two screens down). Short labels so all four fit one row in Hindi too.
            item {
                Spacer(Modifier.height(14.dp))
                // UI point 9: the copy check, the job a child opens the app for most before an exam, is the one big
                // button; the other three tools stay one tap away under it.
                HeroButton(Icons.Rounded.PhotoCamera, tr(lang, "Check my copy", "कॉपी जाँचो"),
                    tr(lang, "Photo of your written answer: each line marked", "लिखे उत्तर की फ़ोटो: हर लाइन जँचेगी"),
                    0xFF2E7D32, Modifier.enter(2)) { act.chatTool("copy") }
                Spacer(Modifier.height(10.dp))
                val tools = listOf(
                    Tool(Icons.AutoMirrored.Rounded.Chat, tr(lang, "Ask", "पूछो"), tr(lang, "Ask anything: type or speak", "कुछ भी पूछो: लिखो या बोलो"), 0xFF7C4DFF) { act.askAnything() },
                    Tool(Icons.Rounded.DocumentScanner, tr(lang, "Scan page", "पेज स्कैन"), tr(lang, "Scan a book page", "किताब का पेज स्कैन करो"), 0xFF00ACC1) { act.chatTool("scan") },
                    Tool(Icons.Rounded.RecordVoiceOver, tr(lang, "Voice", "बोलकर पढ़ो"), tr(lang, "Voice tutor: talk, listen, ask", "बोलकर पढ़ो: बोलो, सुनो, पूछो"), 0xFFFF7043) { act.chatTool("live") },
                )
                Row(Modifier.fillMaxWidth().enter(2), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    tools.forEach { t -> ToolTile(t, Modifier.weight(1f)) }
                }
            }
            // Today's lesson: one big button for the day (review, the next lesson, its questions); it takes the place
            // of "pick up where you left off", which is its first step anyway.
            if (subjects.isNotEmpty()) item {
                var plan by remember(ver, subjects, kid.nav) { mutableStateOf(TodayPlan.today(kid.store.kv, last, subjects)) }
                if (plan.steps.isNotEmpty()) {
                    SectionTitle(tr(lang, "Today's lesson", "आज का पाठ"), Modifier.enter(2))
                    TodayCard(plan, kid, lang, Modifier.enter(2)) { st ->
                        plan = TodayPlan.mark(kid.store.kv, plan, st.kind)
                        when (st.kind) {
                            TodayPlan.Kind.LEARN -> act.learn(st.packId, st.no)
                            TodayPlan.Kind.REVIEW, TodayPlan.Kind.QUIZ -> act.practice(st.packId, st.no)
                        }
                    }
                }
            } else if (last != null) item {
                val s = kid.subject(last.packId)
                val ch = s?.chapter(last.chapterNo)
                if (s != null && ch != null) {
                    SectionTitle(tr(lang, "Pick up where you left off", "जहाँ छोड़ा था, वहीं से"), Modifier.enter(2))
                    ContinueCard(s, ch, lang, Modifier.enter(2)) { act.chapter(s.packId, ch.no) }
                }
            }
            item { SpeakEnglishCard(lang, Modifier.enter(3).padding(top = 16.dp)) { kid.go(Route.English) } }
            item {
                WideCard(tr(lang, "My tasks", "मेरे काम"), tr(lang, "Today's lesson and your own to-do list", "आज का पाठ और अपनी टू-डू लिस्ट"),
                    "✅", 0xFF00A884, Modifier.enter(3).padding(top = 12.dp)) { kid.go(Route.Todo) }
            }
            item {
                SectionTitle(tr(lang, "Your subjects", "तुम्हारे विषय"), Modifier.enter(3))
                when {
                    !kid.loaded -> Box(Modifier.fillMaxWidth().height(120.dp))
                    subjects.isEmpty() -> ComingSoon(p.classNo, lang) { act.askAnything() }
                    else -> Grid(subjects) { s, m ->
                        // The bar is the whole subject (every chapter, as on the progress screen), not only the chapters begun:
                        // one finished chapter of eight is an eighth, not a full bar.
                        val sp = remember(ver, s) { vm.progress.let { pr ->
                            KidProgressMath.subject(s.chapters.map { ch -> pr.chapter(s.packId, ch.no).let { KidProgressMath.chapter(it.stepsDone, it.stepsTotal, it.bestPracticePct) } }) to
                                pr.subject(s.packId).stars } }
                        SubjectCard(s, lang, sp.first, sp.second, m.enter(4 + subjects.indexOf(s))) { kid.go(Route.Subject(s.packId)) }
                    }
                }
            }
            item { Spacer(Modifier.navigationBarsPadding()) }
        }
        StatusScrim()
        CelebrationHost(party)
    }
}

/** "बोलकर English": spoken English practice (SpeakEnglish.kt) — a wide card in its own colour, with the day's idea. */
@Composable
private fun SpeakEnglishCard(lang: String, modifier: Modifier, onClick: () -> Unit) =
    WideCard(tr(lang, "Learn English by speaking", "बोलकर English सीखो"),
        tr(lang, "Listen and say · Hindi to English · talk with the phone", "सुनो और बोलो · हिंदी से English · फ़ोन से बातचीत"),
        "🗣️", 0xFF1E88E5, modifier, onClick)

/** A wide card in its own colour: emoji tile, title, one line, play arrow. */
@Composable
private fun WideCard(t: String, sub: String, emoji: String, tone: Long, modifier: Modifier, onClick: () -> Unit) {
    TapCard(onClick, modifier.fillMaxWidth(), color = soft(tone), shape = RoundedCornerShape(24.dp), label = t) {
        Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(56.dp).clip(RoundedCornerShape(18.dp)).background(Color(tone)), contentAlignment = Alignment.Center) {
                Text(emoji, fontSize = 28.sp)
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(t, style = MaterialTheme.typography.titleMedium.fit(t), fontWeight = FontWeight.Bold, color = onSoft(tone))
                Text(sub, style = MaterialTheme.typography.bodySmall.fit(sub), color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Icon(Icons.Rounded.PlayArrow, null, tint = Color(tone), modifier = Modifier.size(30.dp))
        }
    }
}

private class Tool(val icon: androidx.compose.ui.graphics.vector.ImageVector, val title: String, val sub: String, val color: Long, val onClick: () -> Unit)

@Composable
private fun ToolTile(t: Tool, modifier: Modifier) {
    // t.sub is the full name, read out by TalkBack; the tile shows the short one.
    TapCard(t.onClick, modifier.heightIn(min = 96.dp), color = soft(t.color), shape = RoundedCornerShape(22.dp), label = t.sub) {
        Column(Modifier.fillMaxWidth().padding(vertical = 12.dp, horizontal = 4.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Box(Modifier.size(46.dp).clip(RoundedCornerShape(15.dp)).background(Color(t.color)), contentAlignment = Alignment.Center) {
                Icon(t.icon, null, tint = Color.White, modifier = Modifier.size(26.dp))
            }
            Spacer(Modifier.height(8.dp))
            Text(t.title, style = MaterialTheme.typography.labelLarge.fit(t.title), fontWeight = FontWeight.Bold, color = onSoft(t.color),
                maxLines = 2, textAlign = androidx.compose.ui.text.style.TextAlign.Center)
        }
    }
}

/** A subject: its colour, a big emoji, its name, how many chapters and a little progress bar. */
@Composable
fun SubjectCard(s: KidSubject, lang: String, fraction: Float, stars: Int, modifier: Modifier, onClick: () -> Unit) {
    val st = s.style
    TapCard(onClick, modifier.heightIn(min = 150.dp), brush = subjectBrush(st), shape = RoundedCornerShape(26.dp), label = s.title(lang)) {
        Box(Modifier.fillMaxWidth()) {
            // The subject's picture again, big and faint, running off the corner.
            SubjectIcon(st.key, Modifier.align(Alignment.BottomEnd).offset(x = 22.dp, y = 22.dp).size(100.dp), Color.White.copy(alpha = 0.13f))
            Column(Modifier.padding(16.dp)) {
                Box(Modifier.size(48.dp).clip(CircleShape).background(Color.White.copy(alpha = 0.25f)), contentAlignment = Alignment.Center) {
                    SubjectIcon(st.key, Modifier.size(30.dp))
                }
                Spacer(Modifier.height(10.dp))
                val name = s.name(lang)
                Text(name, style = MaterialTheme.typography.titleLarge.fit(name), fontWeight = FontWeight.Bold, color = Color.White, maxLines = 2)
                val n = tr(lang, "${s.chapters.size} chapters", "${s.chapters.size} अध्याय") + if (stars > 0) "  ⭐ $stars" else ""
                Text(n, style = MaterialTheme.typography.bodySmall.fit(n), color = Color.White.copy(alpha = 0.92f))
                Spacer(Modifier.height(8.dp))
                FillBar(fraction, Color.White, track = Color.White.copy(alpha = 0.3f), height = 6.dp)
            }
        }
    }
}

/** Today's lesson: the home's hero card, in the subject's own gradient: the day's steps with a tick for each one
 *  done, and one big white button for the next. */
@Composable
private fun TodayCard(plan: TodayPlan.Plan, kid: KidViewModel, lang: String, modifier: Modifier, onStep: (TodayPlan.Step) -> Unit) {
    val next = plan.next
    val s = kid.subject((next ?: plan.steps.last()).packId) ?: return
    val st = s.style
    val white = Color.White
    Box(modifier.fillMaxWidth().clip(RoundedCornerShape(28.dp)).background(subjectBrush(st))) {
        // the subject's icon, large and faint, in the corner (as on the subject cards)
        SubjectIcon(st.key, Modifier.size(150.dp).align(Alignment.TopEnd).offset(x = 36.dp, y = (-24).dp).alpha(0.16f))
        Column(Modifier.fillMaxWidth().padding(18.dp)) {
            val head = "${s.name(lang)} · " + tr(lang, "${plan.done.size} of ${plan.steps.size} done", "${plan.steps.size} में से ${plan.done.size} पूरे")
            Text(head, style = MaterialTheme.typography.labelLarge.fit(head), color = white.copy(alpha = 0.9f))
            Spacer(Modifier.height(4.dp))
            for ((i, step) in plan.steps.withIndex()) {
                val done = step.kind in plan.done
                val now = step == next
                val ch = kid.subject(step.packId)?.chapter(step.no)
                val what = when (step.kind) {
                    TodayPlan.Kind.REVIEW -> tr(lang, "Revise: questions from the last lesson", "दोहराओ: पिछले पाठ के सवाल")
                    TodayPlan.Kind.LEARN -> tr(lang, "New lesson, in short steps", "नया पाठ, छोटे-छोटे हिस्सों में")
                    TodayPlan.Kind.QUIZ -> tr(lang, "Questions on the new lesson", "नए पाठ के सवाल")
                }
                Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(36.dp).clip(CircleShape).background(if (done || now) white else white.copy(alpha = 0.25f)),
                        contentAlignment = Alignment.Center) {
                        Text(if (done) "✓" else "${i + 1}", color = if (done || now) Color(st.color) else white, fontWeight = FontWeight.Bold)
                    }
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f).alpha(if (done) 0.75f else 1f)) {
                        Text(what, style = MaterialTheme.typography.titleSmall.fit(what), color = white,
                            fontWeight = if (now) FontWeight.Bold else FontWeight.Medium)
                        ch?.let { c ->
                            val sub = tr(lang, "Ch ${c.no}: ", "अध्याय ${c.no}: ") + c.title(lang)
                            Text(sub, style = MaterialTheme.typography.bodySmall.fit(sub), color = white.copy(alpha = 0.85f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                        }
                    }
                }
            }
            Spacer(Modifier.height(12.dp))
            if (next != null) {
                val go = if (plan.done.isEmpty()) tr(lang, "Start today's lesson", "आज का पाठ शुरू करो") else tr(lang, "Next step", "अगला कदम")
                TapCard({ onStep(next) }, Modifier.fillMaxWidth(), color = white, shape = RoundedCornerShape(20.dp), label = go) {
                    Row(Modifier.fillMaxWidth().heightIn(min = 58.dp).padding(horizontal = 18.dp), verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.Center) {
                        Icon(Icons.Rounded.PlayArrow, null, tint = Color(st.color), modifier = Modifier.size(30.dp))
                        Spacer(Modifier.width(8.dp))
                        Text(go, style = MaterialTheme.typography.titleMedium.fit(go), fontWeight = FontWeight.Bold, color = Color(st.color))
                    }
                }
            } else {
                val t = tr(lang, "Today's lesson is done! 🎉 See you tomorrow.", "आज का पाठ पूरा! 🎉 कल फिर मिलेंगे।")
                Text(t, style = MaterialTheme.typography.titleMedium.fit(t), fontWeight = FontWeight.Bold, color = white)
            }
        }
    }
}

@Composable
private fun ContinueCard(s: KidSubject, ch: KidChapter, lang: String, modifier: Modifier, onClick: () -> Unit) {
    val st = s.style
    val title = ch.title(lang)
    TapCard(onClick, modifier.fillMaxWidth(), color = soft(st.color), label = tr(lang, "Continue: $title", "जारी रखो: $title")) {
        Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(54.dp).clip(RoundedCornerShape(18.dp)).background(subjectBrush(st)), contentAlignment = Alignment.Center) {
                SubjectIcon(st.key, Modifier.size(32.dp))
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                val sub = "${s.name(lang)} · ${tr(lang, "Chapter ${ch.no}", "अध्याय ${ch.no}")}"
                Text(sub, style = MaterialTheme.typography.labelLarge.fit(sub), color = onSoft(st.color))
                Text(title, style = MaterialTheme.typography.titleMedium.fit(title), fontWeight = FontWeight.Bold, maxLines = 2, overflow = TextOverflow.Ellipsis)
            }
            Box(Modifier.size(48.dp).clip(CircleShape).background(Color(st.color)), contentAlignment = Alignment.Center) {
                Icon(Icons.Rounded.PlayArrow, null, tint = Color.White, modifier = Modifier.size(30.dp))
            }
        }
    }
}

@Composable
private fun ComingSoon(cls: Int, lang: String, onAsk: () -> Unit) {
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(24.dp))
        .background(Brush.linearGradient(listOf(soft(0xFF7C4DFF), soft(0xFFFFB627)))).padding(20.dp)) {
        Text("🚧", fontSize = 40.sp)
        val t = tr(lang, "Class $cls chapters are coming soon!", "कक्षा $cls के अध्याय जल्द आ रहे हैं!")
        Text(t, style = MaterialTheme.typography.titleLarge.fit(t), fontWeight = FontWeight.Bold)
        Spacer(Modifier.height(6.dp))
        val b = tr(lang, "Till then, ask me anything from your books: by typing, speaking or with a photo.",
            "तब तक अपनी किताब से कुछ भी पूछो: लिखकर, बोलकर या फ़ोटो से।")
        Text(b, style = MaterialTheme.typography.bodyMedium.fit(b))
        Spacer(Modifier.height(12.dp))
        BigButton("💬", tr(lang, "Ask anything", "कुछ भी पूछो"), onAsk)
    }
}
