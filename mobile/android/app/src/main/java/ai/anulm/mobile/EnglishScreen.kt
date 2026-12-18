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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * "English सीखो": the spoken-English section for Hindi speakers (SpeakEnglish.kt). Three ways to practise, all by
 * voice and offline: listen and repeat, say a Hindi sentence in English, and role-play conversations where the app
 * speaks and the microphone opens by itself. Each opens the chat screen, where the voice turns happen.
 */
@Composable
fun EnglishScreen(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    val blue = 0xFF1E88E5
    fun open(go: () -> Unit) { if (!vm.busy) { vm.closeDemo(); vm.closeScope(); vm.clear() }; kid.go(Route.Chat); go() }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 28.dp)) {
        item {
            Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(bottomStart = 32.dp, bottomEnd = 32.dp))
                .background(Brush.linearGradient(listOf(Color(0xFF1565C0), Color(0xFF26A69A))))) {
                Column(Modifier.statusBarsPadding().padding(start = 8.dp, end = 20.dp, bottom = 24.dp)) {
                    IconButton(onClick = { kid.back() }) { Icon(Icons.AutoMirrored.Rounded.ArrowBack, tr(lang, "Back", "पीछे"), tint = Color.White) }
                    Row(Modifier.padding(start = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text("🗣️", fontSize = 44.sp)
                        Spacer(Modifier.width(14.dp))
                        Column {
                            Text(tr(lang, "Learn English", "English सीखो"), style = MaterialTheme.typography.headlineMedium,
                                fontWeight = FontWeight.Bold, color = Color.White)
                            Text(tr(lang, "By speaking · free · works offline", "बोलकर · मुफ़्त · बिना इंटरनेट"),
                                style = MaterialTheme.typography.bodyMedium, color = Color.White.copy(alpha = 0.9f))
                        }
                    }
                    Spacer(Modifier.height(14.dp))
                    val done = vm.speakDone
                    val line = tr(lang, "$done sentences said right so far", "अब तक $done वाक्य सही बोले") + if (done > 0) " ⭐" else ""
                    Text(line, Modifier.padding(start = 12.dp).clip(RoundedCornerShape(50)).background(Color.White.copy(alpha = 0.2f))
                        .padding(horizontal = 14.dp, vertical = 6.dp), color = Color.White, fontWeight = FontWeight.SemiBold)
                }
            }
        }
        item { SectionTitle(tr(lang, "Practise", "अभ्यास करो"), Modifier.padding(horizontal = 18.dp)) }
        item {
            Column(Modifier.padding(horizontal = 18.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Mode("🔊", tr(lang, "Listen and say", "सुनो और बोलो"), tr(lang, "Hear a sentence, say it after the phone", "फ़ोन से वाक्य सुनो, फिर वैसे ही बोलो"), blue) {
                    open { vm.speakPractice("repeat") } }
                Mode("🔁", tr(lang, "Hindi to English", "हिंदी से English"), tr(lang, "See it in Hindi, say it in English", "हिंदी में पढ़ो, English में बोलो"), 0xFF7C4DFF) {
                    open { vm.speakPractice("translate") } }
                Mode("💬", tr(lang, "Talk (free-style)", "बातचीत (फ़्री-स्टाइल)"), tr(lang, "The phone talks to you; answer in your own words", "फ़ोन तुमसे बात करेगा, अपने शब्दों में जवाब दो"), 0xFF00A884) {
                    open { vm.startTalk() } }
            }
        }
        item { SectionTitle(tr(lang, "Conversations", "बातचीत चुनो"), Modifier.padding(horizontal = 18.dp)) }
        item {
            Column(Modifier.padding(horizontal = 18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                for (row in vm.talkScenes.chunked(2)) Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    for (sc in row) TapCard({ open { vm.startTalk(sc.id) } }, Modifier.weight(1f), color = soft(0xFF00A884),
                        shape = RoundedCornerShape(20.dp), label = sc.titleHi) {
                        Column(Modifier.fillMaxWidth().heightIn(min = 96.dp).padding(14.dp)) {
                            Text(sc.emoji, fontSize = 28.sp)
                            Spacer(Modifier.height(6.dp))
                            Text(sc.titleHi, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                            Text(sc.title, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                    if (row.size == 1) Spacer(Modifier.weight(1f))
                }
            }
        }
        item {
            val how = tr(lang, "How it works: tap a practice; the phone speaks, then the microphone opens by itself. Speak, and you get tips in Hindi. Nothing leaves the phone.",
                "कैसे चलता है: कोई अभ्यास दबाओ। फ़ोन बोलेगा, फिर माइक अपने-आप खुलेगा। तुम बोलो, सुझाव हिंदी में मिलेंगे। कुछ भी फ़ोन से बाहर नहीं जाता।")
            Text(how, Modifier.padding(horizontal = 22.dp, vertical = 18.dp), style = Caption, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        item { Spacer(Modifier.navigationBarsPadding()) }
    }
}

@Composable
private fun Mode(emoji: String, title: String, sub: String, tone: Long, onClick: () -> Unit) {
    TapCard(onClick, Modifier.fillMaxWidth(), color = soft(tone), shape = RoundedCornerShape(22.dp), label = title) {
        Row(Modifier.fillMaxWidth().heightIn(min = 76.dp).padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(52.dp).clip(RoundedCornerShape(16.dp)).background(Color(tone)), contentAlignment = Alignment.Center) {
                Text(emoji, fontSize = 26.sp)
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(title, style = MaterialTheme.typography.titleMedium.fit(title), fontWeight = FontWeight.Bold, color = onSoft(tone))
                Text(sub, style = MaterialTheme.typography.bodySmall.fit(sub), color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Icon(Icons.Rounded.PlayArrow, null, tint = Color(tone), modifier = Modifier.size(30.dp))
        }
    }
}
