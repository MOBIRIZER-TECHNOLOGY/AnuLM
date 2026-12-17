package ai.anulm.mobile

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.EventNote
import androidx.compose.material.icons.rounded.Lightbulb
import androidx.compose.material.icons.rounded.Psychology
import androidx.compose.material.icons.rounded.QuestionAnswer
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

/**
 * "What I remember / मुझे क्या याद है" (Settings → this): everything the app's memory holds (StudyMemory), on this
 * phone only. The facts the child asked it to keep ("याद रखना कि …") and the study diary (one line per chapter and
 * day of Learn or practice), newest first. A bin on each line deletes it (with "undo"); "Delete everything" asks
 * first, then deletes the facts and the diary. Stars and progress are not memory and stay.
 */
@Composable
fun MemoryScreen(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    val hi = lang == "hi"
    val version = vm.memoryVersion
    val (facts, diary) = remember(version, lang) { runCatching { vm.memory.entries(hi) }.getOrDefault(emptyList<StudyMemory.Entry>() to emptyList()) }
    // The study diary and past questions apart: 88 chat lines buried the study lines on the OPPO (17 Dec).
    val study = diary.filter { !it.chat }
    val asked = diary.filter { it.chat }
    var allAsked by remember { mutableStateOf(false) }
    var askAll by remember { mutableStateOf(false) }
    // "undo" is for this visit only
    androidx.compose.runtime.DisposableEffect(Unit) { onDispose { vm.dropUndo() } }

    Column(Modifier.fillMaxSize()) {
        KidTopBar(tr(lang, "What I remember", "मुझे क्या याद है"), lang, onBack = { kid.back() }, icon = Icons.Rounded.Psychology)
        LazyColumn(Modifier.weight(1f).fillMaxWidth().padding(horizontal = 18.dp)) {
            item {
                Text(tr(lang, "Only on this phone. Nothing is sent anywhere.", "सिर्फ़ इसी फ़ोन में। कहीं नहीं भेजा जाता।"),
                    style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            vm.memoryUndo.firstOrNull()?.let { gone ->
                item {
                    Surface(color = MaterialTheme.colorScheme.inverseSurface, shape = RoundedCornerShape(14.dp), modifier = Modifier.fillMaxWidth().padding(top = 10.dp)) {
                        Row(Modifier.padding(start = 14.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                            val what = if (gone.kind == ai.anulm.sdk.memory.MemoryStore.Kind.FACT) gone.text else tr(lang, "a diary line", "डायरी की एक लाइन")
                            Text(tr(lang, "Deleted: ", "मिटा दिया: ") + what, color = MaterialTheme.colorScheme.inverseOnSurface, maxLines = 2,
                                overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis, modifier = Modifier.weight(1f).padding(vertical = 10.dp))
                            TextButton(onClick = { vm.undoForget() }) { Text(tr(lang, "Undo", "वापस लाओ"), color = MaterialTheme.colorScheme.inversePrimary, fontWeight = FontWeight.Bold) }
                        }
                    }
                }
            }
            item { SectionTitle(tr(lang, "Things you told me", "तुमने जो बताया") + if (facts.isNotEmpty()) " (${facts.size})" else "") }
            if (facts.isEmpty()) item {
                Hint(tr(lang, "Nothing yet. In the chat, say: “remember that my exam is on 20 March”.",
                    "अभी कुछ नहीं। चैट में बोलो: “याद रखना कि मेरी परीक्षा 20 मार्च को है”।"))
            }
            items(facts, key = { "f${it.id}" }) { e -> MemoryRow(e, Icons.Rounded.Lightbulb, 0xFFFFA000, lang) { vm.forgetMemory(e.id) } }
            item { SectionTitle(tr(lang, "Study diary", "पढ़ाई की डायरी") + if (study.isNotEmpty()) " (${study.size})" else "") }
            if (study.isEmpty()) item {
                Hint(tr(lang, "Nothing yet. Each Learn or practice session adds a line here.", "अभी कुछ नहीं। हर पढ़ाई या अभ्यास की एक लाइन यहाँ आएगी।"))
            }
            items(study, key = { "d${it.id}" }) { e -> MemoryRow(e, Icons.Rounded.EventNote, 0xFF1E88E5, lang) { vm.forgetMemory(e.id) } }
            if (asked.isNotEmpty()) {
                item { SectionTitle(tr(lang, "Questions you asked", "तुम्हारे पूछे सवाल") + " (${asked.size})") }
                items(if (allAsked) asked else asked.take(5), key = { "q${it.id}" }) { e ->
                    MemoryRow(e, Icons.Rounded.QuestionAnswer, 0xFF8E24AA, lang) { vm.forgetMemories(e.ids) } }
                if (asked.size > 5) item {
                    TextButton(onClick = { allAsked = !allAsked }, modifier = Modifier.fillMaxWidth()) {
                        Text(if (allAsked) tr(lang, "Show fewer", "कम दिखाओ") else tr(lang, "Show all ${asked.size}", "सभी ${asked.size} दिखाओ"),
                            fontWeight = FontWeight.Bold)
                    }
                }
            }
            item { Spacer(Modifier.height(16.dp)) }
        }
        if (facts.isNotEmpty() || diary.isNotEmpty()) Box(Modifier.padding(horizontal = 18.dp, vertical = 10.dp).navigationBarsPadding()) {
            BigButton("🗑️", tr(lang, "Delete everything", "सब कुछ मिटाओ"), { askAll = true }, bg = soft(0xFFE53935), fg = onSoft(0xFFE53935),
                sub = tr(lang, "Stars and progress stay.", "सितारे और प्रगति बने रहेंगे।"))
        }
    }
    if (askAll) AlertDialog(onDismissRequest = { askAll = false },
        title = { Text(tr(lang, "Delete everything?", "सब कुछ मिटा दें?")) },
        text = { Text(tr(lang, "${facts.size} things you told me and ${diary.size} diary lines will be deleted from this phone. This can't be undone. Stars and progress stay.",
            "तुम्हारी बताई ${facts.size} बातें और डायरी की ${diary.size} लाइनें इस फ़ोन से मिट जाएँगी। यह वापस नहीं आएगा। सितारे और प्रगति बने रहेंगे।")) },
        confirmButton = { TextButton(onClick = { askAll = false; vm.forgetAllMemory() }) {
            Text(tr(lang, "Delete", "मिटाओ"), color = MaterialTheme.colorScheme.error, fontWeight = FontWeight.Bold) } },
        dismissButton = { TextButton(onClick = { askAll = false }) { Text(tr(lang, "Keep", "रहने दो")) } })
}

@Composable
private fun MemoryRow(e: StudyMemory.Entry, icon: ImageVector, tint: Long, lang: String, onDelete: () -> Unit) {
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, shape = RoundedCornerShape(18.dp), modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp)) {
        Row(Modifier.heightIn(min = 60.dp).padding(start = 12.dp, end = 2.dp, top = 8.dp, bottom = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(36.dp).clip(RoundedCornerShape(12.dp)).background(soft(tint)), contentAlignment = Alignment.Center) {
                Icon(icon, null, tint = onSoft(tint), modifier = Modifier.size(22.dp))
            }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(e.text, style = MaterialTheme.typography.bodyLarge.fit(e.text), color = MaterialTheme.colorScheme.onSurface)
                val asked = if (e.times > 1) " · " + tr(lang, "asked ${e.times} times", "${e.times} बार पूछा") else ""
                Text(e.date + asked, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            IconButton(onClick = onDelete, Modifier.semantics { contentDescription = tr(lang, "Delete: ", "मिटाओ: ") + e.text }) {
                Icon(Icons.Rounded.DeleteOutline, null, tint = MaterialTheme.colorScheme.error)
            }
        }
    }
}

@Composable
private fun Hint(text: String) {
    Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(bottom = 8.dp))
}
