package ai.anulm.mobile

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch

// ------------------------------------------------------------------ the pages (pure Kotlin)
/** An example on a page: tapping it sends the question ([send]) or puts the command in the input
 *  box to look at first. [label] names the example's language on the "ask anything" page. */
internal data class TutorialExample(val text: L, val send: Boolean, val label: L? = null)

/** One page: a title, two or three short lines, and the examples under them. */
internal data class TutorialPage(val key: String, val title: L, val lines: List<L>, val examples: List<TutorialExample> = emptyList())

/**
 * The tutorial's words and rules, with no Compose in them so TutorialTest checks them on the JVM.
 * Every fact here is the app's own (mobile/README.md, eval/OMNI_TOOLS.md, eval/DEEP_TEST_2026-12-14.md):
 * internet only for the one-time model download, three languages, the phone tools, the "can't do this offline" card.
 */
internal object Tutorial {
    /** SharedPreferences "ui" (the same file as the language): set once the tutorial was closed. */
    const val PREF_SEEN = "tutorial_seen"
    /** The intent extra: `adb shell am start -n ai.anulm.mobile/.MainActivity --es open tutorial`. */
    const val EXTRA_OPEN = "open"
    const val EXTRA_TUTORIAL = "tutorial"

    /** Whether the tutorial opens with the app: the first time ([seen] not yet set), or whenever the
     *  intent asks for it. A developer run (bench, script, asr…) never gets it in the way. */
    fun showOnStart(seen: Boolean, open: String?, devRun: Boolean = false): Boolean =
        open == EXTRA_TUTORIAL || (!seen && !devRun)

    val PAGES: List<TutorialPage> = listOf(
        TutorialPage("welcome", L("Welcome to AnuLM", "AnuLM में आपका स्वागत है"), listOf(
            L("AnuLM runs entirely on this phone. The internet is used only once, to download the model.",
              "AnuLM पूरी तरह इसी फ़ोन पर चलता है। इंटरनेट सिर्फ़ एक बार, मॉडल डाउनलोड करने के लिए लगता है।"),
            L("Nothing you type, say or photograph leaves the device.",
              "आप जो लिखते, बोलते या फ़ोटो में दिखाते हैं, वह फ़ोन से बाहर नहीं जाता।"),
            L("Swipe left to see what it can do.",
              "यह क्या-क्या कर सकता है, देखने के लिए बाईं ओर स्वाइप करें।"))),
        TutorialPage("ask", L("Ask anything", "कुछ भी पूछें"), listOf(
            L("Chat in Hindi, English or Hinglish.", "हिंदी, English या Hinglish में बात करें।"),
            L("Money safety, health, farming and government services come from a checked knowledge pack; the rest from the model on the phone.",
              "पैसे की सुरक्षा, सेहत, खेती और सरकारी सेवाओं के जवाब जाँचे हुए ज्ञान पैक से आते हैं; बाकी फ़ोन पर चल रहे मॉडल से।"),
            L("Tap an example to ask it now:", "किसी उदाहरण पर टैप करें, सवाल अभी पूछा जाएगा:")),
            listOf(
                TutorialExample(L("घर पर ओआरएस कैसे बनाएँ?", "घर पर ओआरएस कैसे बनाएँ?"), send = true, label = L("Hindi", "हिंदी")),
                TutorialExample(L("How does UPI work?", "How does UPI work?"), send = true, label = L("English", "अंग्रेज़ी")),
                TutorialExample(L("Aadhaar card kya hai?", "Aadhaar card kya hai?"), send = true, label = L("Hinglish", "हिंग्लिश")))),
        TutorialPage("tools", L("Get things done", "फ़ोन के काम करवाएँ"), listOf(
            L("Give a command and the model writes the phone action itself: alarms, timers, reminders, notes and lists, calculator, torch, volume, time and date.",
              "आदेश दें, और मॉडल खुद फ़ोन का काम लिखता है: अलार्म, टाइमर, याद दिलाना, नोट और लिस्ट, कैलकुलेटर, टॉर्च, आवाज़, समय और तारीख।"),
            L("Calls, messages and email open the phone's own app, filled in, for you to send.",
              "कॉल, मैसेज और ईमेल के लिए फ़ोन का अपना ऐप खुलता है, सब भरा हुआ; भेजते आप ही हैं।"),
            L("Tap a command to put it in the box:", "किसी आदेश पर टैप करें, वह लिखने की जगह आ जाएगा:")),
            listOf(
                TutorialExample(L("Set an alarm for 6 tomorrow morning", "कल सुबह 6 बजे का अलार्म लगाओ"), send = false),
                TutorialExample(L("Set a timer for 10 minutes and remind me to call Ravi", "10 मिनट का टाइमर लगाओ और रवि को कॉल करने की याद दिलाना"), send = false),
                TutorialExample(L("What is 18 percent of 2400?", "2400 का 18 प्रतिशत कितना है?"), send = false),
                TutorialExample(L("Turn on the torch", "टॉर्च चालू करो"), send = false),
                TutorialExample(L("Write a note: buy milk tomorrow", "नोट लिखो: कल दूध लाना है"), send = false))),
        TutorialPage("voice", L("Voice and photos", "आवाज़ और फ़ोटो"), listOf(
            L("Tap the microphone and speak in Hindi or English. Listening stops by itself when you pause, and the words land in the box for you to check before sending.",
              "माइक दबाकर हिंदी या English में बोलें। रुकते ही सुनना बंद हो जाता है, और आपकी बात लिखने की जगह आ जाती है, ताकि भेजने से पहले आप जाँच लें।"),
            L("A spoken question gets a spoken answer; the speaker button on any answer reads it aloud.",
              "बोलकर पूछे सवाल का जवाब बोलकर भी मिलता है; किसी भी जवाब पर स्पीकर बटन उसे पढ़कर सुनाता है।"),
            L("The photo button takes a picture or picks one from the gallery. AnuLM describes it, reads the text in it and answers questions about it (experimental).",
              "फ़ोटो बटन से फ़ोटो खींचें या गैलरी से चुनें। AnuLM उसे बताता है, उसमें लिखा पढ़ता है और उसके बारे में सवालों के जवाब देता है (अभी प्रयोग है)।"))),
        TutorialPage("limits", L("What it cannot do", "यह क्या नहीं कर सकता"), listOf(
            L("Anything that needs the internet: weather, news, ordering food, booking tickets or taxis, stock prices, your email inbox, social apps, music and video streaming.",
              "जिसके लिए इंटरनेट चाहिए: मौसम, खबरें, खाना ऑर्डर करना, टिकट या टैक्सी बुक करना, शेयर भाव, आपका ईमेल इनबॉक्स, सोशल ऐप, गाने या वीडियो स्ट्रीमिंग।"),
            L("AnuLM says so plainly: the card reads \"Can't do this offline\" and names what was asked.",
              "AnuLM साफ़ बता देता है: कार्ड पर लिखा आता है \"यह ऑफ़लाइन नहीं हो सकता\", साथ में उस चीज़ का नाम जो माँगी गई थी।"),
            L("Answers outside the knowledge pack come from a small model and can be wrong: the badge on each card says how far to trust it.",
              "ज्ञान पैक से बाहर के जवाब एक छोटे मॉडल से आते हैं और गलत हो सकते हैं: हर कार्ड का बैज बताता है कि उस पर कितना भरोसा करें।"))),
        TutorialPage("privacy", L("Privacy and tips", "निजता और सुझाव"), listOf(
            L("Nothing is ever sent anywhere: past chats, notes and your agent rules stay on this phone. The internet is used only for the one-time model download.",
              "कुछ भी कहीं भेजा नहीं जाता: पुरानी चैट, नोट और एजेंट के नियम इसी फ़ोन पर रहते हैं। इंटरनेट सिर्फ़ एक बार मॉडल डाउनलोड के लिए लगता है।"),
            L("Speak naturally. One request can hold several things: \"set a timer for 10 minutes and remind me to call Ravi\".",
              "अपनी बोली में बोलें। एक ही बात में कई काम कह सकते हैं: \"10 मिनट का टाइमर लगाओ और रवि को कॉल करने की याद दिलाना\"।"),
            L("In Agent settings (⋮ menu) each tool can be set to Allow, Ask or Off. This tutorial is in the same menu.",
              "एजेंट सेटिंग्स (⋮ मेन्यू) में हर काम के लिए चुनें: करने दें, पूछें या बंद। यह ट्यूटोरियल भी उसी मेन्यू में है।"))),
    )

    val title = L("Tutorial", "ट्यूटोरियल")
    val skip = L("Skip", "छोड़ें")
    val next = L("Next", "आगे")
    val back = L("Back", "पीछे")
    val done = L("Done", "हो गया")
    /** "Page %d of %d", for TalkBack. */
    val pageOf = L("Page %d of %d", "पेज %d / %d")

    /** Every word on screen in [lang], in page order: the test checks both languages line up. */
    fun strings(lang: String): List<String> = PAGES.flatMap { p ->
        listOf(p.title.of(lang)) + p.lines.map { it.of(lang) } +
            p.examples.flatMap { e -> listOfNotNull(e.text.of(lang), e.label?.of(lang)) }
    } + listOf(title, skip, next, back, done, pageOf).map { it.of(lang) }
}

// ------------------------------------------------------------------ the screen
private val DEVANAGARI = Regex("[\\u0900-\\u097F]")

/**
 * The tutorial over the chat: a pager of [Tutorial.PAGES] with dots, Back / Next, Skip and Done.
 * [onAsk] sends a sample question; [onDraft] puts a sample command in the input box. Both close
 * the tutorial. Drawn in the app's own theme, so Hindi gets its Devanagari type and dark mode holds.
 */
@Composable
fun TutorialScreen(lang: String, onLang: (String) -> Unit, onAsk: (String) -> Unit, onDraft: (String) -> Unit, onClose: () -> Unit) {
    val c = MaterialTheme.colorScheme
    val pages = Tutorial.PAGES
    val pager = rememberPagerState { pages.size }
    val scope = rememberCoroutineScope()
    val last = pager.currentPage == pages.lastIndex
    BackHandler { if (pager.currentPage > 0) scope.launch { pager.animateScrollToPage(pager.currentPage - 1) } else onClose() }
    // A Surface blocks taps from reaching the chat behind it.
    Surface(Modifier.fillMaxSize(), color = c.background) {
        Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding()) {
            Row(Modifier.fillMaxWidth().padding(start = 20.dp, end = 8.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(Tutorial.title.of(lang), style = MaterialTheme.typography.titleMedium, color = c.onSurfaceVariant, modifier = Modifier.weight(1f))
                LangToggle(lang, onLang)
                Spacer(Modifier.width(4.dp))
                if (!last) TextButton(onClick = onClose) { Text(Tutorial.skip.of(lang)) }
            }
            HorizontalPager(pager, Modifier.weight(1f).fillMaxWidth(), verticalAlignment = Alignment.Top) { i ->
                TutorialPageView(pages[i], i, lang, onAsk, onDraft)
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                    if (pager.currentPage > 0) TextButton(onClick = { scope.launch { pager.animateScrollToPage(pager.currentPage - 1) } }) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(Tutorial.back.of(lang))
                    }
                }
                Dots(pages.size, pager.currentPage)
                Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
                    Button(onClick = { if (last) onClose() else scope.launch { pager.animateScrollToPage(pager.currentPage + 1) } }) {
                        Text((if (last) Tutorial.done else Tutorial.next).of(lang))
                        if (!last) { Spacer(Modifier.width(6.dp)); Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(18.dp)) }
                    }
                }
            }
        }
    }
}

@Composable
private fun Dots(n: Int, at: Int) {
    val c = MaterialTheme.colorScheme
    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
        for (i in 0 until n) Box(Modifier.size(width = if (i == at) 20.dp else 8.dp, height = 8.dp).clip(CircleShape)
            .background(if (i == at) c.primary else c.outlineVariant))
    }
}

@Composable
private fun TutorialPageView(p: TutorialPage, index: Int, lang: String, onAsk: (String) -> Unit, onDraft: (String) -> Unit) {
    val c = MaterialTheme.colorScheme
    val pageLabel = Tutorial.pageOf.of(lang).format(index + 1, Tutorial.PAGES.size)
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 8.dp)
        .semantics { contentDescription = pageLabel }, horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(8.dp))
        Illustration(p.key)
        Spacer(Modifier.height(24.dp))
        Column(Modifier.widthIn(max = 480.dp)) {
            Text(p.title.of(lang), style = MaterialTheme.typography.headlineMedium, textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth())
            Spacer(Modifier.height(12.dp))
            for (line in p.lines) {
                Text(line.of(lang), style = MaterialTheme.typography.bodyLarge, color = c.onSurfaceVariant,
                    textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp))
            }
            if (p.examples.isNotEmpty()) {
                Spacer(Modifier.height(12.dp))
                for (e in p.examples) {
                    val text = e.text.of(lang)
                    Surface(shape = RoundedCornerShape(16.dp), color = c.surfaceContainerLowest,
                        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp).border(1.dp, c.outlineVariant, RoundedCornerShape(16.dp))
                            .clip(RoundedCornerShape(16.dp)).clickable { if (e.send) onAsk(text) else onDraft(text) }) {
                        Row(Modifier.heightIn(min = 48.dp).padding(horizontal = 14.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                e.label?.let { Text(it.of(lang), style = Caption, color = c.secondary, fontWeight = FontWeight.SemiBold) }
                                // A Hindi question on the English screen (and the reverse) keeps its own type.
                                val textLang = if (DEVANAGARI.containsMatchIn(text)) "hi" else "en"
                                LangText(textLang) { Text(text, style = MaterialTheme.typography.bodyMedium) }
                            }
                            Icon(if (e.send) Icons.AutoMirrored.Rounded.ArrowForward else Icons.Rounded.EditNote, null,
                                Modifier.size(18.dp), tint = c.primary)
                        }
                    }
                }
            }
        }
        Spacer(Modifier.height(16.dp))
    }
}

/** A picture for each page, from Material icons and plain shapes: no image assets. */
@Composable
private fun Illustration(key: String) {
    val c = MaterialTheme.colorScheme
    val ex = LocalExtra.current
    Box(Modifier.size(150.dp), contentAlignment = Alignment.Center) {
        Box(Modifier.size(150.dp).clip(CircleShape).background(c.surfaceContainerHigh))
        when (key) {
            "welcome" -> {
                Box(Modifier.size(76.dp).clip(RoundedCornerShape(24.dp))
                    .background(Brush.linearGradient(listOf(Color(0xFF26337A), Color(0xFFD9730D)))), contentAlignment = Alignment.Center) {
                    Text("अ", color = Color.White, fontSize = 38.sp, fontWeight = FontWeight.Bold)
                }
                Badge(Icons.Rounded.WifiOff, c.tertiaryContainer, c.onTertiaryContainer, Modifier.align(Alignment.BottomEnd).padding(18.dp))
            }
            "ask" -> Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Bubble("नमस्ते", c.primary, c.onPrimary, Modifier.padding(end = 40.dp), hi = true)
                Bubble("Hello", c.surfaceContainerLowest, c.onSurface, Modifier.padding(start = 40.dp))
                Bubble("Namaste", c.secondaryContainer, c.onSecondaryContainer, Modifier.padding(end = 24.dp))
            }
            "tools" -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Tile(Icons.Rounded.Alarm); Tile(Icons.Rounded.Timer) }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Tile(Icons.Rounded.FlashlightOn); Tile(Icons.Rounded.Calculate) }
            }
            "voice" -> Row(verticalAlignment = Alignment.CenterVertically) {
                Disc(Icons.Rounded.Mic, c.primary, c.onPrimary, 64)
                Spacer(Modifier.width(10.dp))
                Disc(Icons.Rounded.PhotoCamera, c.secondary, c.onSecondary, 52)
            }
            "limits" -> {
                Disc(Icons.Rounded.CloudOff, ex.caution, ex.onCaution, 80)
                Badge(Icons.AutoMirrored.Rounded.VolumeUp, c.surfaceContainerLowest, c.onSurfaceVariant, Modifier.align(Alignment.BottomEnd).padding(18.dp))
            }
            else -> {
                Disc(Icons.Rounded.Lock, c.tertiaryContainer, c.onTertiaryContainer, 80)
                Badge(Icons.Rounded.VerifiedUser, c.primary, c.onPrimary, Modifier.align(Alignment.BottomEnd).padding(18.dp))
            }
        }
    }
}

@Composable
private fun Disc(icon: ImageVector, bg: Color, fg: Color, size: Int) {
    Box(Modifier.size(size.dp).clip(CircleShape).background(bg), contentAlignment = Alignment.Center) {
        Icon(icon, null, Modifier.size((size * 0.52).dp), tint = fg)
    }
}

@Composable
private fun Badge(icon: ImageVector, bg: Color, fg: Color, modifier: Modifier) {
    Box(modifier.size(34.dp).clip(CircleShape).background(bg).border(2.dp, MaterialTheme.colorScheme.surfaceContainerHigh, CircleShape),
        contentAlignment = Alignment.Center) { Icon(icon, null, Modifier.size(18.dp), tint = fg) }
}

@Composable
private fun Tile(icon: ImageVector) {
    val c = MaterialTheme.colorScheme
    Box(Modifier.size(44.dp).clip(RoundedCornerShape(12.dp)).background(c.secondaryContainer), contentAlignment = Alignment.Center) {
        Icon(icon, null, Modifier.size(24.dp), tint = c.onSecondaryContainer)
    }
}

@Composable
private fun Bubble(text: String, bg: Color, fg: Color, modifier: Modifier, hi: Boolean = false) {
    Surface(shape = RoundedCornerShape(14.dp), color = bg, modifier = modifier) {
        LangText(if (hi) "hi" else "en") {
            Text(text, color = fg, style = MaterialTheme.typography.labelMedium, modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp))
        }
    }
}
