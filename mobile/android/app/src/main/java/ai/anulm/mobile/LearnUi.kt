package ai.anulm.mobile

import androidx.compose.foundation.layout.heightIn
import androidx.compose.ui.semantics.Role
import androidx.compose.foundation.selection.selectable
import android.Manifest
import android.content.ActivityNotFoundException
import android.content.ContentValues
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider

// ------------------------------------------------------------------ words on screen (Learn, Practice, sheet check)
internal object LS {
    val learn = L("Learn", "सीखो")
    val practice = L("Practice", "अभ्यास")
    val checkAnswers = L("Check my answers", "मेरे उत्तर जाँचो")
    val step = L("Step %d of %d", "चरण %d / %d")
    val listen = L("Read it to me", "पढ़कर सुनाओ")
    val yourAnswer = L("Type your answer…", "अपना उत्तर लिखो…")
    val orSay = L("Tap an answer, or type or say it", "किसी उत्तर पर टैप करो, या लिखो या बोलो")
    val say = L("Say the answer", "उत्तर बोलो")
    val listening = L("Listening… stop when done", "सुन रहा है… बोलकर रुको")
    val heard = L("I heard: ", "मैंने सुना: ")
    val next = L("Next", "आगे")
    val finish = L("See my stars", "मेरे सितारे देखो")
    val again = L("Learn again", "फिर से सीखो")
    val done = L("Done", "हो गया")
    val noSteps = L("No lessons for this chapter yet.", "इस अध्याय के पाठ अभी नहीं हैं।")
    val loading = L("Getting ready…", "तैयारी हो रही है…")
    val submit = L("Check my answers", "मेरे उत्तर जाँचो")
    val answered = L("%d of %d answered", "%d / %d के उत्तर दिए")
    val total = L("Total: %d / %d", "कुल: %d / %d")
    val rightAns = L("Right answer: ", "सही उत्तर: ")
    val marks = L("%d mark", "%d अंक")
    val marksN = L("%d marks", "%d अंक")
    val mcq = L("Choose", "चुनो")
    val blank = L("Fill in", "खाली जगह भरो")
    val short = L("Short answer", "छोटा उत्तर")
    val onPaper = L("Check my answers on paper", "कागज़ पर लिखे उत्तर जाँचो")
    val paperHow = L("Write the answers on paper, each with its number (1. 2. 3. …), then take a photo of the page.",
        "उत्तर कागज़ पर लिखो, हर उत्तर के आगे उसका नंबर (1. 2. 3. …), फिर पेज की फ़ोटो लो।")
    val takePhoto = L("Take a photo", "फ़ोटो खींचो")
    val gallery = L("From gallery", "गैलरी से")
    val example = L("Try the example sheet", "उदाहरण वाला पेज आज़माओ")
    val exampleNote = L("Example sheet: a child's answers with one or two mistakes.", "उदाहरण: एक बच्चे के उत्तर, एक-दो गलतियों के साथ।")
    val reading = L("Reading your page…", "तुम्हारा पेज पढ़ रहा है…")
    val wrote = L("Wrote: ", "लिखा: ")
    val notFound = L("No answer found for this number", "इस नंबर का उत्तर नहीं मिला")
    val backToSet = L("Back to the questions", "सवालों पर वापस")
    val pickChapter = L("Pick a chapter", "अध्याय चुनो")
    val fromPage = L("From the example page", "उदाहरण वाले पेज से")
    val fromScan = L("From my scanned page", "मेरे स्कैन किए पेज से")
    val streak = L("%d days in a row", "लगातार %d दिन")
    val streak1 = L("1 day: come back tomorrow!", "1 दिन: कल फिर आना!")
    val noStreak = L("Learn something today to start a streak", "आज कुछ सीखो और सिलसिला शुरू करो")
    val stars = L("%d stars", "%d सितारे")
    val stepsDone = L("%d/%d steps", "%d/%d चरण")
    val best = L("best %d%%", "सबसे अच्छा %d%%")
    val learnPractice = L("Learn and practise", "सीखो और अभ्यास करो")
    val learnSub = L("Step by step, with stars", "कदम-दर-कदम, सितारों के साथ")
    val practiceSub = L("Questions with marks", "अंकों वाले सवाल")
    val close = L("Close", "बंद करो")
    val pick = L("Pick one", "एक चुनो")
}

private fun fmtL(l: L, lang: String, vararg a: Any) = String.format(java.util.Locale.ROOT, l.of(lang), *a)

private val Good = Color(0xFF1E9E6A)
private val Bad = Color(0xFFC0392B)
private val Star = Color(0xFFFFB627)

// ------------------------------------------------------------------ Learn
/** Learn mode for chapter [chapterNo] of [packId]: one small bit at a time (read aloud on request), its question,
 *  the child's answer by tap, typing or voice, praise and a star or a gentle hint, and the chapter's stars at the end. */
@Composable
fun LearnScreen(vm: ChatViewModel, packId: String, chapterNo: Int, lang: String, onClose: () -> Unit, onPractice: (() -> Unit)? = null,
                onScene: (() -> Unit)? = null) {
    // leaving saves the progress so far and ends the session (so no other screen shows it again)
    val leave = { vm.closeLearn(); onClose() }
    LaunchedEffect(packId, chapterNo, lang) {
        val l = vm.lesson
        if (l == null || l.packId != packId || l.chapterNo != chapterNo || l.lang != lang) vm.startLearn(packId, chapterNo, lang, resume = true)
    }
    val l = vm.lesson?.takeIf { it.packId == packId && it.chapterNo == chapterNo }
    val party = rememberCelebrator()
    LaunchedEffect(l?.i, l?.feedback?.kind) { if (l?.feedback?.kind == Lesson.Kind.RIGHT) party.fire(CelebrateKind.STAR) }
    LaunchedEffect(l?.done) { if (l?.done == true) party.fire(CelebrateKind.PARTY, "⭐ ${l.stars} / ${l.steps.size}") }
    androidx.activity.compose.BackHandler { leave() }
    val c = MaterialTheme.colorScheme
    LangText(lang) {
    Box(Modifier.fillMaxSize().background(c.background)) {
        Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding()) {
            Header(l?.let { "${it.title} · ${it.chapter}" } ?: "", lang, leave, stars = l?.stars)
            // our own bar: Material's new one draws a dot at the far end, which read as a bug ("already done?")
            if (l != null) FillBar(l.results.size.toFloat() / l.steps.size.coerceAtLeast(1), Good,
                Modifier.padding(horizontal = 16.dp), track = c.surfaceVariant, height = 10.dp)
            when {
                l == null -> WaitOrNote(vm.voiceNote, lang)
                l.done -> LearnSummary(vm, l, lang, leave, onPractice)
                else -> LearnStep(vm, l, lang, onScene)
            }
        }
        CelebrationHost(party)
    }
    }
}

/** While a lesson or a practice set is being made: a spinner and "getting it ready"; if it could not be made, the
 *  reason, kindly, with no spinner. */
@Composable
private fun WaitOrNote(note: String?, lang: String) {
    Column(Modifier.fillMaxSize().padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(48.dp))
        Text(if (note == null) "📚" else "🙈", fontSize = 56.sp)
        Spacer(Modifier.height(16.dp))
        val t = note ?: LS.loading.of(lang)
        Text(t, style = MaterialTheme.typography.titleMedium.fit(t), textAlign = androidx.compose.ui.text.style.TextAlign.Center)
        Spacer(Modifier.height(20.dp))
        if (note == null) CircularProgressIndicator()
        else Text(if (lang == "hi") "पीछे जाकर कोई और अध्याय चुनो, या मुझसे कुछ भी पूछो।" else "Go back and pick another chapter, or ask me anything.",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center)
    }
}

@Composable
private fun Header(title: String, lang: String, onClose: () -> Unit, stars: Int? = null) {
    Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 16.dp, top = 4.dp, bottom = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        IconButton(onClick = onClose) { Icon(Icons.AutoMirrored.Rounded.ArrowBack, LS.close.of(lang)) }
        Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold, maxLines = 2,
            overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
        if (stars != null) Row(Modifier.clip(RoundedCornerShape(50)).background(Star.copy(alpha = 0.18f)).padding(horizontal = 10.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Rounded.Star, null, tint = Star, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(4.dp))
            Text("$stars", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        }
    }
}

@Composable
private fun LearnStep(vm: ChatViewModel, l: Lesson, lang: String, onScene: (() -> Unit)? = null) {
    val s = l.step ?: return
    val c = MaterialTheme.colorScheme
    val f = l.feedback
    var text by rememberSaveable(l.i) { mutableStateOf("") }
    // a hint empties the box once; turning the phone runs this again, and must not wipe what was typed after it
    var cleared by rememberSaveable(l.i) { mutableStateOf("") }
    LaunchedEffect(f?.kind, f?.given) {
        val k = "${f?.kind}|${f?.given}"
        if ((f?.kind == Lesson.Kind.RETRY || f?.kind == Lesson.Kind.PICK) && k != cleared) { text = ""; cleared = k }
    }
    val ctx = LocalContext.current
    val micPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { ok -> if (ok) vm.learnListen() else vm.voiceNote = micNote(lang) }
    val mic = {
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) vm.learnListen()
        else micPermission.launch(Manifest.permission.RECORD_AUDIO)
    }
    // A new step starts at its top; a hint or praise below the options scrolls into view (on a small screen it
    // would sit under the answer bar, unseen).
    val scroll = rememberScrollState()
    LaunchedEffect(l.i) { scroll.scrollTo(0) }
    LaunchedEffect(f?.kind, f?.given) { if (f != null) repeat(2) { kotlinx.coroutines.delay(150L + it * 250L); scroll.animateScrollTo(scroll.maxValue) } }
    Column(Modifier.fillMaxSize()) {
        Column(Modifier.weight(1f).verticalScroll(scroll).padding(horizontal = 16.dp, vertical = 12.dp).animateContentSize()) {
            Text(fmtL(LS.step, lang, l.i + 1, l.steps.size), style = MaterialTheme.typography.labelLarge, color = c.primary)
            Spacer(Modifier.height(8.dp))
            // the bit
            Surface(shape = RoundedCornerShape(24.dp), color = c.primaryContainer.copy(alpha = 0.55f), modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(18.dp)) {
                    Text(s.bit, style = MaterialTheme.typography.titleMedium.copy(fontSize = 19.sp, lineHeight = 28.sp))
                    Spacer(Modifier.height(8.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        TextButton(onClick = { vm.speakStep() }, contentPadding = PaddingValues(horizontal = 8.dp)) {
                            Icon(Icons.AutoMirrored.Rounded.VolumeUp, null, Modifier.size(20.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(LS.listen.of(lang))
                        }
                        // the chapter's moving pictures, one tap away while learning (the lesson waits here)
                        if (onScene != null) TextButton(onClick = { vm.speaker.stop(); onScene() }, contentPadding = PaddingValues(horizontal = 8.dp)) {
                            Icon(Icons.Rounded.Movie, null, Modifier.size(20.dp))
                            Spacer(Modifier.width(6.dp))
                            Text(if (lang == "hi") "चलती तस्वीर" else "See it move")
                        }
                    }
                }
            }
            Spacer(Modifier.height(16.dp))
            // the question
            Text(s.q, style = MaterialTheme.typography.titleLarge.copy(fontSize = 21.sp, lineHeight = 30.sp), fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(12.dp))
            if (s.type == "mcq") s.options.forEachIndexed { k, o ->
                val chosen = f != null && Learn.option(s.options, f.given).let { it is Learn.Pick.One && it.i == k }
                val showRight = (f?.kind == Lesson.Kind.RIGHT || f?.kind == Lesson.Kind.REVEAL) && o == s.answer
                val col = when { showRight -> Good; chosen && f?.kind != Lesson.Kind.RIGHT -> Bad; else -> c.outlineVariant }
                Surface(shape = RoundedCornerShape(18.dp), color = if (showRight) Good.copy(alpha = 0.12f) else c.surfaceContainerLowest,
                    modifier = Modifier.fillMaxWidth().padding(vertical = 5.dp).heightIn(min = 56.dp).border(2.dp, col, RoundedCornerShape(18.dp))
                        .clip(RoundedCornerShape(18.dp)).clickable(enabled = l.waiting) { vm.learnAnswer(o) }) {
                    Row(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(30.dp).clip(CircleShape).background(c.secondaryContainer), contentAlignment = Alignment.Center) {
                            Text(if (lang == "hi") "कखगघ"[k].toString() else "ABCD"[k].toString(), fontWeight = FontWeight.Bold)
                        }
                        Spacer(Modifier.width(12.dp))
                        Text(o, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                        if (showRight) Icon(Icons.Rounded.CheckCircle, null, tint = Good)
                        else if (chosen && f?.kind != Lesson.Kind.RIGHT) Icon(Icons.Rounded.Cancel, null, tint = Bad)
                    }
                }
            }
            vm.learnHeard?.let { Spacer(Modifier.height(8.dp)); Text(LS.heard.of(lang) + "\"$it\"", style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant) }
            if (f != null) {
                Spacer(Modifier.height(12.dp))
                val (bg, fg) = when (f.kind) {
                    Lesson.Kind.RIGHT -> Good.copy(alpha = 0.14f) to Good
                    Lesson.Kind.RETRY, Lesson.Kind.PICK -> Star.copy(alpha = 0.2f) to c.onSurface
                    Lesson.Kind.REVEAL -> c.surfaceVariant to c.onSurface
                }
                Surface(shape = RoundedCornerShape(20.dp), color = bg, modifier = Modifier.fillMaxWidth()) {
                    Row(Modifier.padding(16.dp), verticalAlignment = Alignment.Top) {
                        Text(when (f.kind) { Lesson.Kind.RIGHT -> "🌟"; Lesson.Kind.RETRY -> "💡"; Lesson.Kind.PICK -> "👆"; Lesson.Kind.REVEAL -> "📘" },
                            fontSize = 26.sp)
                        Spacer(Modifier.width(12.dp))
                        Text(f.text, style = MaterialTheme.typography.titleMedium, color = fg, modifier = Modifier.weight(1f))
                    }
                }
            }
        }
        // the answer bar: type or say (an mcq can be tapped above)
        Surface(color = c.surfaceContainerLow) {
            Column(Modifier.fillMaxWidth().padding(12.dp)) {
                vm.voiceNote?.let { NoteBar(it, onClose = { vm.voiceNote = null }) }
                if (l.waiting) {
                    if (s.type == "mcq") Text(LS.orSay.of(lang), style = Caption, color = c.onSurfaceVariant, modifier = Modifier.padding(start = 8.dp, bottom = 6.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (vm.listening || vm.hearing) Text(if (vm.hearing) "…" else LS.listening.of(lang), style = MaterialTheme.typography.bodyLarge,
                            modifier = Modifier.weight(1f).padding(start = 12.dp))
                        else TextField(value = text, onValueChange = { text = it }, placeholder = { Text(LS.yourAnswer.of(lang)) },
                            singleLine = true, modifier = Modifier.weight(1f), shape = RoundedCornerShape(26.dp),
                            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                            keyboardActions = KeyboardActions(onSend = { if (text.isNotBlank()) vm.learnAnswer(text) }),
                            colors = TextFieldDefaults.colors(focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent))
                        Spacer(Modifier.width(8.dp))
                        when {
                            vm.listening -> FilledIconButton(onClick = { vm.stopListening() }, modifier = Modifier.size(52.dp),
                                colors = IconButtonDefaults.filledIconButtonColors(containerColor = c.error)) { Icon(Icons.Rounded.Stop, null) }
                            text.isBlank() -> FilledIconButton(onClick = mic, enabled = !vm.busy && vm.assistant?.engine?.multimodal == true,
                                modifier = Modifier.size(52.dp)) { Icon(Icons.Rounded.Mic, LS.say.of(lang)) }
                            else -> FilledIconButton(onClick = { vm.learnAnswer(text) }, modifier = Modifier.size(52.dp)) { Icon(Icons.AutoMirrored.Rounded.Send, null) }
                        }
                    }
                } else Button(onClick = { vm.learnNext() }, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(28.dp)) {
                    Text(if (l.i + 1 >= l.steps.size) LS.finish.of(lang) else LS.next.of(lang), style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.width(8.dp))
                    Icon(Icons.AutoMirrored.Rounded.ArrowForward, null)
                }
            }
        }
    }
}

@Composable
private fun LearnSummary(vm: ChatViewModel, l: Lesson, lang: String, onClose: () -> Unit, onPractice: (() -> Unit)?) {
    val c = MaterialTheme.colorScheme
    val hi = lang == "hi"
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(12.dp))
        Row { repeat(minOf(l.steps.size, 6)) { k ->
            Icon(Icons.Rounded.Star, null, tint = if (k < l.stars * minOf(l.steps.size, 6) / l.steps.size.coerceAtLeast(1)) Star else c.surfaceVariant,
                modifier = Modifier.size(40.dp)) } }
        Spacer(Modifier.height(12.dp))
        Text(if (hi) "अध्याय पूरा!" else "Chapter done!", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
        Text(if (hi) "⭐ ${l.stars} / ${l.steps.size} सितारे" else "⭐ ${l.stars} of ${l.steps.size} stars", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(16.dp))
        val again = l.revisit
        Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerLowest, modifier = Modifier.fillMaxWidth().border(1.dp, c.outlineVariant, RoundedCornerShape(20.dp))) {
            Column(Modifier.padding(16.dp)) {
                if (again.isEmpty()) Text(if (hi) "सब पहली बार में सही। शाबाश! 🎉" else "All right the first time. Well done! 🎉", style = MaterialTheme.typography.titleMedium)
                else {
                    Text(if (hi) "इन्हें फिर से देखो:" else "Look at these again:", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                    for (s in again) { Spacer(Modifier.height(8.dp)); Text("• ${s.q}", style = MaterialTheme.typography.bodyLarge)
                        Text("   " + LS.rightAns.of(lang) + s.answer, style = MaterialTheme.typography.bodyMedium, color = Good) }
                }
            }
        }
        Spacer(Modifier.height(20.dp))
        if (onPractice != null) { Button(onClick = onPractice, modifier = Modifier.fillMaxWidth().height(52.dp)) { Text(LS.practice.of(lang)) }; Spacer(Modifier.height(8.dp)) }
        OutlinedButton(onClick = { vm.startLearn(l.packId, l.chapterNo, l.lang) }, modifier = Modifier.fillMaxWidth().height(52.dp)) { Text(LS.again.of(lang)) }
        Spacer(Modifier.height(8.dp))
        TextButton(onClick = onClose, modifier = Modifier.fillMaxWidth()) { Text(LS.done.of(lang)) }
    }
}

// ------------------------------------------------------------------ Practice
/** Practice: about 8-10 questions on chapter [chapterNo] of [packId] (null: from the scanned page, or the demo's
 *  example page), answered in the app, then marked with the right answers; then the paper answer-sheet check. */
@Composable
fun PracticeScreen(vm: ChatViewModel, packId: String, chapterNo: Int?, lang: String, onClose: () -> Unit) {
    LaunchedEffect(packId, chapterNo, lang) {
        val s = vm.practiceSet
        if (s == null || s.packId != packId || s.chapterNo != chapterNo || s.lang != lang) when {
            chapterNo != null -> vm.startPractice(packId, chapterNo, lang)
            vm.pageRaw.isNotEmpty() -> vm.startPracticeFromPage(packId, lang)
            else -> vm.practiceDemoPage(packId, lang)
        }
    }
    PracticeShell(vm, lang) { vm.closePractice(); onClose() }
}

@Composable
private fun PracticeShell(vm: ChatViewModel, lang: String, onClose: () -> Unit) {
    val s = vm.practiceSet
    val party = rememberCelebrator()
    LaunchedEffect(s?.marked != null) { s?.marked?.let { m -> val (a, b) = Practice.total(m); if (b > 0 && a * 100 / b >= 60) party.fire(CelebrateKind.CONFETTI) } }
    androidx.activity.compose.BackHandler { if (s?.sheetMode == true) vm.closeSheet() else onClose() }
    val c = MaterialTheme.colorScheme
    LangText(lang) {
    Box(Modifier.fillMaxSize().background(c.background)) {
        Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding()) {
            Header(s?.title ?: LS.practice.of(lang), lang, onClose = { if (s?.sheetMode == true) vm.closeSheet() else onClose() })
            when {
                s == null -> WaitOrNote(vm.voiceNote, lang)
                s.sheetMode -> SheetCheckBody(vm, s, lang)
                else -> PracticeBody(vm, s, lang)
            }
        }
        CelebrationHost(party)
    }
    }
}

/** The answer-sheet check on its own: the set on screen, or the demo's answer-sheet set of [packId]. */
@Composable
fun SheetCheckScreen(vm: ChatViewModel, packId: String, lang: String, onClose: () -> Unit) {
    LaunchedEffect(packId, lang) { if (vm.practiceSet?.sheetMode != true) vm.openSheet(packId, lang) }
    PracticeShell(vm, lang) { vm.closePractice(); onClose() }
}

@Composable
private fun PracticeBody(vm: ChatViewModel, s: ChatViewModel.PracticeState, lang: String) {
    val c = MaterialTheme.colorScheme
    val marked = s.marked
    // Once marked, the score card (first in the list) comes into view: the child may have scrolled to the end.
    val list = androidx.compose.foundation.lazy.rememberLazyListState()
    LaunchedEffect(marked != null) { if (marked != null) list.animateScrollToItem(0) }
    Column(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.weight(1f), state = list, contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (marked != null) item { TotalCard(marked, lang) }
            items(s.qs, key = { it.no }) { q ->
                val m = marked?.getOrNull(q.no - 1)
                QuestionCard(q, lang, m, s.answers[q.no].orEmpty(), enabled = marked == null) { vm.practiceAnswer(q.no, it) }
            }
        }
        Surface(color = c.surfaceContainerLow) {
            Column(Modifier.fillMaxWidth().padding(12.dp)) {
                if (marked == null) {
                    Text(fmtL(LS.answered, lang, s.answers.count { it.value.isNotBlank() }, s.qs.size), style = Caption, color = c.onSurfaceVariant,
                        modifier = Modifier.padding(start = 8.dp, bottom = 6.dp))
                    // nothing answered yet: nothing to mark (a page of "wrong" would only discourage)
                    Button(onClick = { vm.submitPractice() }, enabled = s.answers.any { it.value.isNotBlank() },
                        modifier = Modifier.fillMaxWidth().height(54.dp), shape = RoundedCornerShape(27.dp)) {
                        Icon(Icons.Rounded.FactCheck, null); Spacer(Modifier.width(8.dp)); Text(LS.submit.of(lang), style = MaterialTheme.typography.titleMedium)
                    }
                }
                OutlinedButton(onClick = { vm.openSheet(s.packId, s.lang) }, modifier = Modifier.fillMaxWidth().padding(top = 6.dp).height(50.dp), shape = RoundedCornerShape(25.dp)) {
                    Icon(Icons.Rounded.DocumentScanner, null); Spacer(Modifier.width(8.dp)); Text(LS.onPaper.of(lang))
                }
            }
        }
    }
}

@Composable
private fun TotalCard(m: List<Practice.Marked>, lang: String) {
    val (sc, of) = Practice.total(m)
    val st = Practice.stars(sc, of)
    Surface(shape = RoundedCornerShape(24.dp), color = MaterialTheme.colorScheme.primaryContainer, modifier = Modifier.fillMaxWidth()) {
        Row(Modifier.padding(18.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(fmtL(LS.total, lang, sc, of), style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                // questions left empty are "not tried yet", not "wrong"
                val ok = m.count { it.ok }; val skip = m.count { !it.ok && it.given.isBlank() }; val fix = m.size - ok - skip
                Text(if (lang == "hi") listOfNotNull("$ok सही", if (fix > 0) "$fix सुधारने हैं" else null, if (skip > 0) "$skip अभी बाकी" else null).joinToString(", ")
                     else listOfNotNull("$ok right", if (fix > 0) "$fix to fix" else null, if (skip > 0) "$skip not tried yet" else null).joinToString(", "),
                    style = MaterialTheme.typography.bodyLarge)
            }
            Row { repeat(3) { k -> Icon(Icons.Rounded.Star, null, tint = if (k < st) Star else MaterialTheme.colorScheme.surfaceVariant, modifier = Modifier.size(32.dp)) } }
        }
    }
}

@Composable
private fun QuestionCard(q: Practice.Q, lang: String, m: Practice.Marked?, value: String, enabled: Boolean, onAnswer: (String) -> Unit) {
    val c = MaterialTheme.colorScheme
    val border = when { m == null -> c.outlineVariant; m.ok -> Good; m.score > 0 -> Star; else -> Bad }
    Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerLowest,
        modifier = Modifier.fillMaxWidth().border(if (m == null) 1.dp else 2.dp, border, RoundedCornerShape(20.dp))) {
        Column(Modifier.padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(30.dp).clip(CircleShape).background(c.primary), contentAlignment = Alignment.Center) {
                    Text("${q.no}", color = c.onPrimary, fontWeight = FontWeight.Bold) }
                Spacer(Modifier.width(10.dp))
                Text(when (q.kind) { "mcq" -> LS.mcq; "blank" -> LS.blank; else -> LS.short }.of(lang), style = MaterialTheme.typography.labelLarge,
                    color = c.primary, modifier = Modifier.weight(1f))
                Text(if (m != null) "${m.score}/${q.marks}" else fmtL(if (q.marks == 1) LS.marks else LS.marksN, lang, q.marks),
                    style = MaterialTheme.typography.labelLarge, color = if (m == null) c.onSurfaceVariant else border, fontWeight = FontWeight.Bold)
                if (m != null) { Spacer(Modifier.width(6.dp)); Icon(if (m.ok) Icons.Rounded.CheckCircle else Icons.Rounded.Cancel, null, tint = border) }
            }
            Spacer(Modifier.height(8.dp))
            Text(q.q, style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(8.dp))
            // Each option a big card with a letter (A B C / क ख ग): easy to hit, easy to see which is chosen; once
            // marked, the right one turns green and a wrong choice red.
            if (q.kind == "mcq") q.options.forEachIndexed { k, o ->
                val sel = value == o
                val right = m != null && o == q.answer
                val wrong = m != null && sel && !right
                val tint = when { right -> Good; wrong -> Bad; sel -> c.primary; else -> c.outlineVariant }
                val letter = (if (lang == "hi") listOf("क", "ख", "ग", "घ", "ङ") else listOf("A", "B", "C", "D", "E")).getOrElse(k) { "${k + 1}" }
                Row(Modifier.fillMaxWidth().padding(vertical = 5.dp).heightIn(min = 56.dp).clip(RoundedCornerShape(16.dp))
                    .background(when { right -> Good.copy(alpha = 0.14f); wrong -> Bad.copy(alpha = 0.10f); sel -> c.primaryContainer; else -> c.surfaceContainerLow })
                    .border(if (sel || right) 2.dp else 1.dp, tint, RoundedCornerShape(16.dp))
                    .selectable(sel, enabled = enabled, role = Role.RadioButton) { onAnswer(o) }
                    .padding(horizontal = 12.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(34.dp).clip(CircleShape).background(if (sel || right || wrong) tint else c.surfaceContainerHigh),
                        contentAlignment = Alignment.Center) {
                        Text(letter, fontWeight = FontWeight.Bold, color = if (sel || right || wrong) Color.White else c.onSurfaceVariant)
                    }
                    Spacer(Modifier.width(12.dp))
                    Text(o, style = MaterialTheme.typography.bodyLarge, fontWeight = if (sel) FontWeight.SemiBold else FontWeight.Normal, modifier = Modifier.weight(1f))
                    if (right) Icon(Icons.Rounded.CheckCircle, null, tint = Good)
                    if (wrong) Icon(Icons.Rounded.Cancel, null, tint = Bad)
                }
            } else OutlinedTextField(value = value, onValueChange = onAnswer, enabled = enabled, modifier = Modifier.fillMaxWidth(),
                placeholder = { Text(LS.yourAnswer.of(lang)) }, singleLine = q.kind != "short", shape = RoundedCornerShape(14.dp))
            if (m != null && !m.ok) {
                Spacer(Modifier.height(6.dp))
                Text(m.note.ifEmpty { LS.rightAns.of(lang) + q.answer }, style = MaterialTheme.typography.bodyMedium, color = c.onSurface)
            }
        }
    }
}

// ------------------------------------------------------------------ answer sheet on paper
@Composable
private fun SheetCheckBody(vm: ChatViewModel, s: ChatViewModel.PracticeState, lang: String) {
    val c = MaterialTheme.colorScheme
    val takePhoto = rememberPhotoTaker(lang, onNote = { vm.voiceNote = it }) { u, del -> vm.checkSheet(u, deleteAfter = del) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { u: Uri? -> if (u != null) vm.checkSheet(u) }
    val hasExample = vm.pack(s.packId)?.demo?.optJSONObject("answer_sheet")?.has(s.lang) == true
    val sheet = s.sheet
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            // Three short steps with pictures, not one long sentence (children read the steps, not a paragraph).
            if (sheet == null) Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerLow, modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    for ((k, step) in listOf(
                        Icons.Rounded.Edit to (if (lang == "hi") "कागज़ पर उत्तर लिखो, हर उत्तर के आगे उसका नंबर (1. 2. 3. …)" else "Write your answers on paper, each with its number (1. 2. 3. …)"),
                        Icons.Rounded.PhotoCamera to (if (lang == "hi") "पूरे पेज की साफ़ फ़ोटो लो" else "Take a clear photo of the whole page"),
                        Icons.Rounded.FactCheck to (if (lang == "hi") "मैं हर उत्तर जाँचकर नंबर दूँगा" else "I check each answer and give marks"),
                    ).withIndex()) Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(36.dp).clip(CircleShape).background(c.primaryContainer), contentAlignment = Alignment.Center) {
                            Icon(step.first, null, tint = c.onPrimaryContainer, modifier = Modifier.size(20.dp)) }
                        Spacer(Modifier.width(12.dp))
                        Text("${k + 1}. ${step.second}", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                    }
                }
            } else Text(LS.paperHow.of(lang), style = MaterialTheme.typography.bodyLarge)
            Spacer(Modifier.height(12.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = takePhoto, enabled = !vm.busy, modifier = Modifier.weight(1f).height(52.dp)) {
                    Icon(Icons.Rounded.PhotoCamera, null); Spacer(Modifier.width(6.dp)); Text(LS.takePhoto.of(lang), maxLines = 1) }
                OutlinedButton(onClick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }, enabled = !vm.busy,
                    modifier = Modifier.weight(1f).height(52.dp)) { Icon(Icons.Rounded.PhotoLibrary, null); Spacer(Modifier.width(6.dp)); Text(LS.gallery.of(lang), maxLines = 1) }
            }
            if (hasExample) FilledTonalButton(onClick = { vm.demoSheet(s.packId, s.lang) }, enabled = !vm.busy,
                modifier = Modifier.fillMaxWidth().padding(top = 8.dp).height(50.dp)) { Icon(Icons.Rounded.Description, null); Spacer(Modifier.width(6.dp)); Text(LS.example.of(lang)) }
            vm.voiceNote?.let { Surface(shape = RoundedCornerShape(14.dp), color = c.errorContainer, modifier = Modifier.fillMaxWidth().padding(top = 8.dp)) {
                Text(it, style = MaterialTheme.typography.bodyMedium, color = c.onErrorContainer, modifier = Modifier.padding(12.dp)) } }
            if (vm.busy) Surface(shape = RoundedCornerShape(14.dp), color = c.secondaryContainer, modifier = Modifier.fillMaxWidth().padding(top = 10.dp)) {
                Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 3.dp); Spacer(Modifier.width(12.dp))
                    Text(LS.reading.of(lang), style = MaterialTheme.typography.bodyLarge, color = c.onSecondaryContainer) } }
            if (sheet == null) Text((if (lang == "hi") "ये सवाल हल करो" else "Solve these") + " (${s.qs.size})",
                style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 14.dp))
        }
        if (sheet == null) items(s.qs, key = { it.no }) { q ->
            Surface(shape = RoundedCornerShape(18.dp), color = c.surfaceContainerLow, modifier = Modifier.fillMaxWidth()) {
                Row(Modifier.padding(14.dp)) {
                    Box(Modifier.size(30.dp).clip(CircleShape).background(c.primary), contentAlignment = Alignment.Center) {
                        Text("${q.no}", color = c.onPrimary, fontWeight = FontWeight.Bold) }
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f)) {
                        Text(q.q, style = MaterialTheme.typography.bodyLarge)
                        if (q.kind == "mcq") Text(q.options.joinToString("   ·   "), style = MaterialTheme.typography.bodyMedium,
                            color = c.primary, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 6.dp))
                    }
                }
            }
        } else {
            item {
                if (s.sheetExample) Text(LS.exampleNote.of(lang), style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant)
                s.sheetImage?.let { b -> val img = remember(b) { b.asImageBitmap() }
                    Image(img, null, contentScale = ContentScale.FillWidth, modifier = Modifier.fillMaxWidth().heightIn(max = 260.dp).clip(RoundedCornerShape(16.dp))) }
                Spacer(Modifier.height(8.dp))
                TotalCard(sheet, lang)
            }
            items(sheet, key = { "s" + it.q.no }) { m -> SheetRow(m, lang) }
            item { TextButton(onClick = { vm.closeSheet() }) { Text(LS.backToSet.of(lang)) } }
        }
    }
}

@Composable
private fun SheetRow(m: Practice.Marked, lang: String) {
    val c = MaterialTheme.colorScheme
    val col = if (m.ok) Good else if (m.score > 0) Star else Bad
    Surface(shape = RoundedCornerShape(18.dp), color = c.surfaceContainerLowest, modifier = Modifier.fillMaxWidth().border(2.dp, col, RoundedCornerShape(18.dp))) {
        Column(Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(if (m.ok) "✓" else "✗", color = col, fontSize = 24.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.width(10.dp))
                Text("${m.q.no}. ${m.q.q}", style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f), maxLines = 3, overflow = TextOverflow.Ellipsis)
                Text("${m.score}/${m.q.marks}", color = col, fontWeight = FontWeight.Bold, style = MaterialTheme.typography.titleMedium)
            }
            Text(if (m.given.isBlank()) LS.notFound.of(lang) else LS.wrote.of(lang) + m.given.replace("\n", " / "),
                style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
            if (!m.ok && m.note.isNotEmpty()) Text(m.note, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(top = 4.dp))
        }
    }
}

/** A photo from the camera app (no camera permission needed: the camera app takes it); on Android 10+ into a
 *  MediaStore item that is deleted after reading (as the chat's input bar does). */
@Composable
fun rememberPhotoTaker(lang: String, onNote: (String) -> Unit = {}, onPhoto: (Uri, Boolean) -> Unit): () -> Unit {
    val ctx = LocalContext.current
    var shot by rememberSaveable { mutableStateOf<Uri?>(null) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        shot?.let { u ->
            if (ok) onPhoto(u, u.authority == MediaStore.AUTHORITY)
            else if (u.authority == MediaStore.AUTHORITY) runCatching { ctx.contentResolver.delete(u, null, null) }
        }
        shot = null
    }
    return {
        val u = if (Build.VERSION.SDK_INT >= 29) runCatching {
            ctx.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "anulm_${System.currentTimeMillis()}.jpg")
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/AnuLM")
            })
        }.getOrNull() else null
        val target = u ?: FileProvider.getUriForFile(ctx, "${ctx.packageName}.files",
            java.io.File(java.io.File(ctx.cacheDir, "camera").apply { mkdirs() }, "photo.jpg"))
        shot = target
        try { camera.launch(target) } catch (_: ActivityNotFoundException) { onNote(if (lang == "hi") "कैमरा ऐप नहीं मिला" else "No camera app found") }
    }
}

// ------------------------------------------------------------------ pickers and progress
/** One line of a chapter's progress: "⭐ 5 · 4/4 steps · best 80%". */
@Composable
fun ChapterProgressLine(vm: ChatViewModel, packId: String, chapterNo: Int, lang: String) {
    vm.progress.version.collectAsState().value
    val p = vm.progress.chapter(packId, chapterNo)
    if (p.stepsDone == 0 && p.bestPracticePct < 0) return
    val parts = listOfNotNull("⭐ ${p.stars}", if (p.stepsTotal > 0) fmtL(LS.stepsDone, lang, p.stepsDone, p.stepsTotal) else null,
        if (p.bestPracticePct >= 0) fmtL(LS.best, lang, p.bestPracticePct) else null)
    Text(parts.joinToString(" · "), style = Caption, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

/** Streak and stars, one calm line for the study home and the pickers. */
@Composable
fun StreakLine(vm: ChatViewModel, lang: String) {
    vm.progress.version.collectAsState().value
    val d = vm.progress.streakDays(); val st = vm.progress.totalStars()
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(if (d > 0) "🔥" else "🌱", fontSize = 20.sp)
        Spacer(Modifier.width(8.dp))
        Text(when { d > 1 -> fmtL(LS.streak, lang, d); d == 1 -> LS.streak1.of(lang); else -> LS.noStreak.of(lang) },
            style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
        if (st > 0) { Icon(Icons.Rounded.Star, null, tint = Star, modifier = Modifier.size(18.dp)); Spacer(Modifier.width(4.dp))
            Text(if (st == 1 && lang != "hi") "1 star" else fmtL(LS.stars, lang, st), style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold) }
    }
}

/** Pick a subject and chapter for Learn ([practice] false) or Practice; [packIds] limits the subjects (a demo's own). */
@Composable
fun ChapterPicker(vm: ChatViewModel, lang: String, practice: Boolean, packIds: List<String>?, onPick: (String, Int?) -> Unit, onClose: () -> Unit) {
    val packs = vm.allPacks.filter { packIds == null || it.id in packIds }
    var open by remember { mutableStateOf(packs.singleOrNull()?.id) }
    val c = MaterialTheme.colorScheme
    AlertDialog(onDismissRequest = onClose,
        title = { Text((if (practice) LS.practice else LS.learn).of(lang) + " · " + LS.pickChapter.of(lang)) },
        text = { Column(Modifier.verticalScroll(rememberScrollState())) {
            StreakLine(vm, lang)
            Spacer(Modifier.height(10.dp))
            for (p in packs) {
                Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).clickable { open = if (open == p.id) null else p.id }
                    .padding(vertical = 10.dp, horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(p.titleIn(lang), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                    vm.progress.version.collectAsState().value
                    val sp = vm.progress.subject(p.id)
                    if (sp.stars > 0) Text("⭐ ${sp.stars}", style = Caption)
                    Icon(if (open == p.id) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, null)
                }
                if (open == p.id) {
                    if (practice && p.demo != null) PickRow("📄 " + LS.fromPage.of(lang), null) { onPick(p.id, null) }
                    if (practice && vm.pageRaw.isNotEmpty() && p.demo == null) PickRow("📷 " + LS.fromScan.of(lang), null) { onPick(p.id, null) }
                    for (ch in vm.chapters(p.id)) PickRow("${ch.no}. ${ch.title(lang)}", { ChapterProgressLine(vm, p.id, ch.no, lang) }) { onPick(p.id, ch.no) }
                }
                HorizontalDivider(color = c.outlineVariant.copy(alpha = 0.5f))
            }
        } },
        confirmButton = { TextButton(onClick = onClose) { Text(LS.close.of(lang)) } })
}

@Composable
private fun PickRow(text: String, sub: (@Composable () -> Unit)?, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).clip(RoundedCornerShape(12.dp)).clickable(onClick = onClick).padding(start = 12.dp, end = 4.dp, top = 8.dp, bottom = 8.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) { Text(text, style = MaterialTheme.typography.bodyLarge); sub?.invoke() }
        Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.primary)
    }
}
