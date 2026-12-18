package ai.anulm.mobile

import androidx.compose.material.icons.rounded.Settings
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.unit.dp

/** The child's settings: name, avatar, board, class and language; changes save at once. Also: the welcome again,
 *  and the full assistant chat. Everything stays on this phone. */
@Composable
fun SettingsScreen(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    val p = kid.profile
    var name by remember { mutableStateOf(p.name) }
    val focus = LocalFocusManager.current
    fun save(np: Profile) = kid.save(np)

    Column(Modifier.fillMaxSize()) {
        KidTopBar(tr(lang, "Settings", "सेटिंग"), lang, onBack = { save(kid.profile.copy(name = name)); kid.back() }, icon = androidx.compose.material.icons.Icons.Rounded.Settings)
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 18.dp)) {
            Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                AvatarBubble(p.avatar, 72.dp, lang = lang)
                Spacer(Modifier.width(14.dp))
                OutlinedTextField(name, { name = it.take(Profile.NAME_MAX + 5); save(kid.profile.copy(name = name)) }, Modifier.weight(1f),
                    label = { Text(tr(lang, "Name", "नाम")) }, singleLine = true, shape = RoundedCornerShape(16.dp),
                    textStyle = MaterialTheme.typography.titleMedium.fit(name + "अ"),
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Words, imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { focus.clearFocus(); save(kid.profile.copy(name = name)) }))
            }
            SectionTitle(tr(lang, "My buddy", "मेरा साथी"))
            AvatarPicker(p.avatar, lang) { save(kid.profile.copy(avatar = it, name = name)) }

            SectionTitle(tr(lang, "Language", "भाषा"))
            Choice(listOf("hi" to "हिंदी", "en" to "English"), lang) { vm.lang = it }

            SectionTitle(tr(lang, "Look", "रंग-रूप"))
            Choice(listOf(Profile.LOOK_BRIGHT to tr(lang, "☀️ Bright", "☀️ उजला"), Profile.LOOK_DARK to tr(lang, "🌙 Dark", "🌙 गहरा"),
                Profile.LOOK_PHONE to tr(lang, "📱 Phone", "📱 फ़ोन जैसा")), p.look) { save(kid.profile.copy(look = it, name = name)) }

            SectionTitle(tr(lang, "Read answers aloud", "जवाब बोलकर सुनाओ"))
            Choice(listOf("on" to tr(lang, "🔊 Always", "🔊 हमेशा"), "off" to tr(lang, "Only when I speak", "जब मैं बोलूँ")),
                if (p.readAloud) "on" else "off") { save(kid.profile.copy(readAloud = it == "on", name = name)) }

            SectionTitle(tr(lang, "Voice speed", "आवाज़ की रफ़्तार"))
            Choice(listOf(Profile.SPEED_SLOW to tr(lang, "🐢 Slow", "🐢 धीमी"), Profile.SPEED_NORMAL to tr(lang, "Normal", "सामान्य"),
                Profile.SPEED_FAST to tr(lang, "🐇 Fast", "🐇 तेज़")), p.speed()) { sp ->
                save(kid.profile.copy(voiceSpeed = sp, name = name))
                // a sample at the new speed, so the child hears the difference at once
                vm.speaker.rate = kid.profile.copy(voiceSpeed = sp).speechRate()
                vm.speaker.speak(SCREEN_SPEECH, tr(lang, "I will read like this.", "मैं ऐसे पढ़कर सुनाऊँगा।"), lang)
            }

            SectionTitle(tr(lang, "Board", "बोर्ड"))
            Choice(listOf(Profile.BOARD_CBSE to "CBSE", Profile.BOARD_BIHAR to tr(lang, "Bihar Board", "बिहार बोर्ड")), p.board) { save(kid.profile.copy(board = it, name = name)) }

            SectionTitle(tr(lang, "Class", "कक्षा"))
            val ready = KidCatalog.classesWithPacks(kid.subjects)
            Choice(Profile.CLASSES.map { it.toString() to (if (it in ready) "$it" else "$it ⏳") }, p.classNo.toString()) {
                save(kid.profile.copy(classNo = it.toInt(), name = name))
            }
            val soon = tr(lang, "⏳ = chapters coming soon; you can still ask anything.", "⏳ = अध्याय जल्द आएँगे; तब भी कुछ भी पूछ सकते हो।")
            Text(soon, style = MaterialTheme.typography.bodySmall.fit(soon), color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp))

            SectionTitle(tr(lang, "More", "और"))
            BigButton("🧠", tr(lang, "What I remember", "मुझे क्या याद है"), { save(kid.profile.copy(name = name)); kid.go(Route.Memory) },
                bg = soft(0xFF7E57C2), fg = onSoft(0xFF7E57C2),
                sub = tr(lang, "See and delete what you told me and your study diary.", "तुम्हारी बताई बातें और पढ़ाई की डायरी देखो और मिटाओ।"))
            Spacer(Modifier.height(10.dp))
            BigButton("👋", tr(lang, "Show the welcome again", "स्वागत फिर से दिखाओ"), { save(kid.profile.copy(name = name)); kid.redoOnboarding() },
                bg = MaterialTheme.colorScheme.surfaceContainerHigh, fg = MaterialTheme.colorScheme.onSurface,
                sub = tr(lang, "Nothing is deleted: stars and progress stay.", "कुछ नहीं मिटता: सितारे और प्रगति बने रहते हैं।"))
            Spacer(Modifier.height(10.dp))
            BigButton("🔒", tr(lang, "Everything stays on this phone", "सब कुछ इसी फ़ोन पर रहता है"), {}, bg = soft(0xFF43A047), fg = onSoft(0xFF43A047),
                sub = tr(lang, "Your name, buddy, questions and progress are never sent anywhere.", "तुम्हारा नाम, साथी, सवाल और प्रगति कहीं नहीं भेजे जाते।"))
            Spacer(Modifier.height(24.dp))
            Spacer(Modifier.navigationBarsPadding())
        }
    }
}

/** A row of big pills, one chosen. */
@Composable
private fun Choice(options: List<Pair<String, String>>, chosen: String, onPick: (String) -> Unit) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for ((key, label) in options) {
            val on = key == chosen
            TapCard({ onPick(key) }, Modifier.weight(1f), color = if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainerLow,
                shape = RoundedCornerShape(18.dp), label = label) {
                Box(Modifier.fillMaxWidth().heightIn(min = 52.dp).semantics { selected = on }
                    .then(if (!on) Modifier.border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(18.dp)) else Modifier),
                    contentAlignment = Alignment.Center) {
                    Text(label, style = MaterialTheme.typography.titleMedium.fit(label), fontWeight = FontWeight.Bold,
                        color = if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface, maxLines = 1)
                }
            }
        }
    }
}
