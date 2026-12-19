package ai.anulm.mobile

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.content.ContentValues
import android.os.Build
import android.provider.MediaStore
import android.content.ActivityNotFoundException
import android.view.HapticFeedbackConstants
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.AnnotatedString
import androidx.core.content.FileProvider
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.core.content.ContextCompat
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.horizontalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.automirrored.rounded.MenuBook
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.automirrored.rounded.ListAlt
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics

// ------------------------------------------------------------------ words on screen
internal data class L(val en: String, val hi: String) { fun of(lang: String) = if (lang == "hi") hi else en }

private object S {
    val tagline = L("Offline · India-first", "ऑफ़लाइन · भारत के लिए")
    val hello = L("Namaste", "नमस्ते")
    val intro = L(
        "Ask about money safety, health, farming and government services. Everything runs on this phone: no internet, and nothing you type leaves the device.",
        "पैसे की सुरक्षा, स्वास्थ्य, खेती और सरकारी सेवाओं के बारे में पूछें। सब कुछ इसी फ़ोन पर चलता है: इंटरनेट नहीं चाहिए, और आपकी कोई बात फ़ोन से बाहर नहीं जाती।")
    val offline = L("100% offline", "पूरी तरह ऑफ़लाइन")
    val bilingual = L("English + हिंदी", "हिंदी + English")
    val checked = L("Checked answers", "जाँचे हुए उत्तर")
    val tryAsking = L("Try asking", "पूछकर देखें")
    val hint = L("Ask, or \"alarm at 6\"…", "पूछें, या \"6 baje alarm\"…")
    val verified = L("Checked answer", "जाँचा हुआ उत्तर")
    val fromPack = L("From the knowledge pack", "ज्ञान पैक से")
    val fullAssistant = L("Full assistant (phone actions)", "पूरा सहायक (फ़ोन के काम)")
    val studyOnly = L("Study mode", "पढ़ाई मोड")
    val demos = L("Class 6 demos", "कक्षा 6 डेमो")
    val demosSub = L("One demo per subject: book answers, a page scan, a copy check and the voice tutor, in Hindi and English. Our own short notes, offline.",
        "हर विषय का एक डेमो: किताब से जवाब, पेज स्कैन, कॉपी जाँच और आवाज़ वाला ट्यूटर, हिंदी और अंग्रेज़ी में। हमारे अपने छोटे नोट्स, ऑफ़लाइन।")
    val demo = L("demo", "डेमो")
    val closeDemo = L("Close the demo", "डेमो बंद करें")
    val demoVoice = L("Voice tutor", "आवाज़ से पूछें")
    val close = L("Close", "बंद करें")
    val studyHint = L("Ask a question…", "सवाल पूछो…")
    val studyHello = L("Let's study", "चलो पढ़ाई करें")
    val studyIntro = L("Ask by voice, in Hindi or English. Answers come from the book pack on this phone; when it is not sure, it says so.",
        "हिंदी या English में बोलकर पूछो। जवाब इसी फ़ोन पर रखी किताब (पैक) से आते हैं; पक्का न हो तो यह साफ़ बता देता है।")
    val talkTutor = L("Talk to your tutor", "ट्यूटर से बात करो")
    val talkTutorSub = L("Hands-free: ask, listen, interrupt any time", "बिना बटन: पूछो, सुनो, बीच में भी टोक सकते हो")
    val chapters = L("Chapters", "अध्याय")
    val explain = L("explain simply", "आसान भाषा में समझाइए")
    val betterSearch = L("Better book search", "किताब में बेहतर खोज")
    val betterSearchHint = L("Finds the right page even when the words differ. 193 MB download, Wi-Fi is best. Uses Google's EmbeddingGemma (Gemma Terms of Use).",
        "शब्द अलग हों तब भी सही हिस्सा ढूँढता है। 193 MB download, Wi-Fi अच्छा रहेगा। Google का EmbeddingGemma (Gemma Terms of Use)।")
    val downloading = L("Downloading", "Download हो रहा है")
    val noPack = L("No book pack yet: questions are answered by the model alone, and marked as not sure.",
        "अभी कोई किताब पैक नहीं है: जवाब सिर्फ़ मॉडल देगा, और उन पर \"पक्का नहीं\" लिखा होगा।")
    val modelGuess = L("Not sure · model's guess", "पक्का नहीं · मॉडल का अनुमान")
    val photoGuess = L("Photo · experimental", "फ़ोटो · प्रयोग")
    val answer = L("Answer", "उत्तर")
    val source = L("Source", "स्रोत")
    val unchecked = L("Not found in the book pack: this is the model's own guess and may be wrong. Check it in your book.",
        "किताब (पैक) में पक्का नहीं मिला: यह मॉडल का अपना अनुमान है, गलत हो सकता है। अपनी किताब से जाँच लें।")
    val thinking = L("Thinking on this phone…", "इसी फ़ोन पर सोच रहा है…")
    val call = L("Call", "कॉल")
    val stopped = L("Stopped", "रोका गया")
    val calc = L("Calculated exactly", "सटीक गणना")
    val listening = L("Listening… stops when you pause", "सुन रहा है… रुकते ही बंद हो जाएगा")
    val hearing = L("Writing down what you said…", "आपकी बात लिख रहा है…")
    val live = L("Talk hands-free", "बिना बटन बात करें")
    val scanPage = L("Scan a book page", "किताब का पेज स्कैन करें")
    val checkCopy = L("Check my copy", "कॉपी जाँचें")
    val practiceQ = L("Practice question", "अभ्यास प्रश्न")
    val readAloud = L("Read aloud practice", "पढ़कर सुनाइए")
    val pageSet = L("Questions use your page", "सवाल आपके पेज से")
    val clearPage = L("Stop using the page", "पेज हटाएँ")
    val endLive = L("End hands-free talk", "बात खत्म करें")
    val liveListening = L("I'm listening — go ahead", "मैं सुन रहा हूँ — बोलो")
    val liveHearing = L("Got it, one moment…", "सुन लिया, एक पल…")
    val liveThinking = L("Thinking…", "सोच रहा हूँ…")
    val liveSpeaking = L("Answering — talk any time", "बता रहा हूँ — बीच में बोल सकते हो")
    val photoNote = L("Reading photos is experimental: the model often gets them wrong.",
        "फ़ोटो पढ़ना अभी प्रयोग है: मॉडल अक्सर गलत समझता है।")
    val photoQ = L("Describe this photo", "इस फ़ोटो के बारे में बताएँ")
    val newChat = L("New chat", "नई चैट")
    val more = L("More", "और विकल्प")
    val about = L("About AnuLM", "AnuLM के बारे में")
    val history = L("Past chats", "पुरानी चैट")
    val noHistory = L("No saved chats yet. Chats are kept only on this phone.", "अभी कोई चैट सेव नहीं है। चैट सिर्फ़ इसी फ़ोन पर रहती हैं।")
    val deleteAll = L("Delete all chats", "सारी चैट मिटाएँ")
    val deleteAllQ = L("Delete every saved chat from this phone? This cannot be undone.", "इस फ़ोन से सारी सेव की हुई चैट मिटा दें? यह वापस नहीं होगा।")
    val delete = L("Delete", "मिटाएँ")
    val cancel = L("Cancel", "रद्द करें")
    val chooseModel = L("Choose model file", "मॉडल फ़ाइल चुनें")
    val photo = L("Add a photo", "फ़ोटो जोड़ें")
    val speak = L("Speak", "बोलें")
    val send = L("Send", "भेजें")
    val stop = L("Stop", "रोकें")
    val stopListening = L("Stop listening", "सुनना बंद करें")
    val copy = L("Copy", "कॉपी करें")
    val share = L("Share", "शेयर करें")
    val done = L("Done", "हो गया")
    val failed = L("Failed", "नहीं हुआ")
    val planTitle = L("I will do these %d things:", "मैं ये %d काम करूँगा:")
    val doAll = L("Do all", "सब करें")
    val leaveOut = L("Leave out", "छोड़ें")
    val putBack = L("Put back", "वापस जोड़ें")
    val cancelled = L("Cancelled", "रद्द किया")
    val expired = L("Not done (from an earlier session)", "नहीं हुआ (पिछली बार का)")
    val handoffHint = L("Each app step opens its own screen: you finish it there.", "हर ऐप वाला काम अपनी स्क्रीन पर खुलेगा: उसे आप वहीं पूरा करेंगे।")
    val agentSettings = L("Agent settings", "एजेंट सेटिंग्स")
    val agentIntro = L("Choose what AnuLM may do on this phone.", "चुनें कि AnuLM इस फ़ोन पर क्या कर सकता है।")
    val dataOnPhone = L("Rules and data stay on this phone", "नियम और डेटा फ़ोन पर ही")
    val tplAssistant = L("Assistant", "सहायक")
    val tplAssistantSub = L("Answers and phone tasks", "जवाब भी, फ़ोन के काम भी")
    val tplTutor = L("Tutor", "ट्यूटर")
    val tplTutorSub = L("Answers only", "सिर्फ़ जवाब")
    val allow = L("Allow", "करने दें")
    val askFirst = L("Ask", "पूछें")
    val off = L("Off", "बंद")
    val modesHelp = L("Allow: done at once (calls and messages still open for you to send). Ask: the plan is shown first. Off: never.",
        "करने दें: तुरंत (कॉल और मैसेज फिर भी आपके भेजने के लिए खुलते हैं)। पूछें: पहले प्लान दिखेगा। बंद: कभी नहीं।")
    val maxSteps = L("Most steps in one request", "एक बार में ज़्यादा से ज़्यादा काम")
    val fewer = L("Fewer", "कम करें")
    val moreSteps = L("More", "बढ़ाएँ")
    val alwaysAllow = L("Always allow", "हमेशा करने दें")
    val doIt = L("Do it", "करें")
    val planOne = L("I will do this:", "मैं यह करूँगा:")
    val toolOff = L("Turned off in agent settings", "एजेंट सेटिंग्स में बंद है")
    val overLimit = L("More steps than agent settings allow", "एजेंट सेटिंग्स की सीमा से ज़्यादा काम")
    val answerAgain = L("Answer again", "फिर से जवाब दें")
    val editQ = L("Edit and ask again", "बदलकर फिर पूछें")
    val camera = L("Take a photo", "फ़ोटो खींचें")
    val gallery = L("From gallery", "गैलरी से")
    val noCamera = L("No camera app found", "कैमरा ऐप नहीं मिला")
    val english = L("English", "अंग्रेज़ी")
    val hindi = L("Hindi", "हिंदी")
    val tutorial = Tutorial.title
}

private val TOOL_NAMES = mapOf(
    "set_alarm" to L("Alarm", "अलार्म"), "set_timer" to L("Timer", "टाइमर"), "set_reminder" to L("Reminder", "याद दिलाना"),
    "call" to L("Phone call", "कॉल"), "send_sms" to L("Text message", "मैसेज"), "send_email" to L("Email", "ईमेल"),
    "flashlight" to L("Torch", "टॉर्च"), "volume" to L("Volume", "आवाज़"), "add_note" to L("Write a note", "नोट लिखना"),
    "show_notes" to L("Show notes", "नोट दिखाना"), "datetime" to L("Time and date", "समय और तारीख"),
    "save_contact" to L("Keep a number", "नंबर याद रखना"), "search_chats" to L("Search past chats", "पिछली बातचीत खोजना"))

private data class Cat(val icon: ImageVector, val title: L, val qs: List<L>)

private val CATS = listOf(
    Cat(Icons.Rounded.Shield, L("Money & UPI safety", "पैसा और UPI सुरक्षा"), listOf(
        L("Someone on a call is asking for my OTP. What should I do?", "कोई फ़ोन करके ओटीपी माँग रहा है, क्या करूँ?"),
        L("How does UPI work?", "यूपीआई कैसे काम करता है?"),
        L("Where do I report online fraud?", "ऑनलाइन ठगी की शिकायत कहाँ करें?"))),
    Cat(Icons.Rounded.TouchApp, L("Phone tasks", "फ़ोन के काम"), listOf(
        L("Set an alarm for 6 tomorrow morning", "कल सुबह 6 बजे का अलार्म लगाओ"),
        L("Remind me to take my medicine at 9 pm", "रात 9 बजे दवा लेने की याद दिलाना"),
        L("Set a timer for 10 minutes", "10 मिनट का टाइमर लगाओ"),
        L("Turn on the torch", "टॉर्च चालू करो"))),
    Cat(Icons.Rounded.LocalHospital, L("Health & first aid", "स्वास्थ्य और प्राथमिक उपचार"), listOf(
        L("What should I do if a child has diarrhoea?", "बच्चे को दस्त हो तो क्या करें?"),
        L("What are the signs of heatstroke?", "लू लगने के लक्षण क्या हैं?"),
        L("How do I make ORS at home?", "घर पर ओआरएस कैसे बनाएँ?"))),
    Cat(Icons.Rounded.Agriculture, L("Farming", "खेती"), listOf(
        L("Which crops are sown in winter?", "गेहूं कब बोया जाता है?"),
        L("How much money do farmers get under PM-KISAN?", "पीएम किसान में कितने पैसे मिलते हैं?"),
        L("What is crop rotation?", "फसल चक्र क्या है?"))),
    Cat(Icons.Rounded.AccountBalance, L("Government & IDs", "सरकारी सेवाएँ और पहचान"), listOf(
        L("What is Aadhaar?", "आधार कार्ड क्या है?"),
        L("What is a PAN card used for?", "पैन कार्ड किस काम आता है?"),
        L("How much health cover does the Ayushman card give?", "आयुष्मान भारत कार्ड से कितने का इलाज मिलता है?"))),
    Cat(Icons.Rounded.Emergency, L("Emergency", "आपातकाल"), listOf(
        L("Which number should I call for an ambulance?", "एम्बुलेंस के लिए कौन सा नंबर डायल करें?"),
        L("Someone was bitten by a snake. What should we do?", "साँप ने काट लिया तो क्या करें?"))),
)

/** Every sample question on the welcome screen, so the test runner can check each one (the phone
 *  tasks are commands, checked by the agent's golden plans instead). */
val SAMPLE_QUESTIONS: List<String> get() = CATS.filter { it.icon != Icons.Rounded.TouchApp }
    .flatMap { c -> c.qs.flatMap { listOf(it.en, it.hi) } }

private val HELPLINES = listOf("112", "14416", "1098", "1800-180-1551", "14555", "1930", "1947", "108", "181", "101", "100")
/** Said when the microphone is refused: what to do instead, kindly. */
/** The button word for a note's fix (ChatViewModel.noteFix). */
internal fun fixLabel(fix: String?, lang: String): String? = when (fix) {
    "copy", "scan" -> tr(lang, "Photo again", "फिर फ़ोटो लो")
    "mic" -> tr(lang, "Try again", "फिर कोशिश")
    "tts", "settings" -> tr(lang, "Open settings", "सेटिंग खोलो")
    else -> null
}

internal fun micNote(lang: String) = if (lang == "hi") "बोलने के लिए माइक चाहिए। कोई बात नहीं: लिखकर पूछो। (माइक बाद में फ़ोन की सेटिंग में चालू कर सकते हो।)"
    else "I need the microphone to hear you. No problem: type instead. (You can turn the mic on later in the phone's settings.)"

private fun helplines(text: String): List<String> =
    HELPLINES.filter { Regex("(?<![\\d-])" + Regex.escape(it) + "(?![\\d-])").containsMatchIn(text) }.take(3)

// ------------------------------------------------------------------ screen
/**
 * The chat screen. Inside the kid app [kidBar] draws the kid top bar (title, back) and gets this screen's actions
 * (new chat, the menu) for its right side, so there is one bar, not two; an empty chat then shows [KidChatEmpty]
 * with [suggest] (questions on the open chapter or subject) instead of the study home.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AnuApp(vm: ChatViewModel, kidBar: (@Composable (@Composable RowScope.() -> Unit) -> Unit)? = null, suggest: List<String> = emptyList()) {
    var showAbout by remember { mutableStateOf(false) }
    var showHistory by remember { mutableStateOf(false) }
    var showSettings by remember { mutableStateOf(false) }
    var showDemos by remember { mutableStateOf(false) }
    /** The Learn / Practice chapter picker: (practice?, the packs it offers or null for all). */
    var picker by remember { mutableStateOf<Pair<Boolean, List<String>?>?>(null) }
    val lang = vm.lang
    Box {
    Scaffold(
        topBar = {
            val menu: @Composable () -> Unit = { ChatMenu(lang, onInfo = { showAbout = true }, onHistory = { showHistory = true },
                hasHistory = vm.chats.isNotEmpty() && !vm.busy, onSettings = { showSettings = true }, onTutorial = { vm.openTutorial() },
                study = vm.studyMode, onStudy = { vm.setStudy(!vm.studyMode) },
                onDemos = if (vm.demos.isNotEmpty() && !vm.busy) ({ showDemos = true }) else null) }
            if (kidBar != null) kidBar {
                if (vm.messages.isNotEmpty() && !vm.busy) IconButton(onClick = { vm.clear() }) { Icon(Icons.Rounded.AddComment, S.newChat.of(lang)) }
                menu()
            } else TopBar(lang, vm.load is ChatViewModel.Load.Ready, onLang = { vm.lang = it },
                onClear = { vm.clear() }, canClear = vm.messages.isNotEmpty() && !vm.busy, menu = menu)
        },
        bottomBar = {
            if (vm.load is ChatViewModel.Load.Ready) Column {
                DemoBar(vm, lang, onLearn = { picker = false to listOf(it) }, onPractice = { picker = true to listOf(it) })
                InputBar(lang, vm, onSend = { vm.send(it) }, onStop = { vm.stop() })
            }
        },
        containerColor = MaterialTheme.colorScheme.background,
    ) { pad ->
        Box(Modifier.padding(pad).fillMaxSize()) {
            when (val l = vm.load) {
                is ChatViewModel.Load.Loading -> LoadingView(lang)
                is ChatViewModel.Load.Unpacking -> LoadingView(lang, l)
                is ChatViewModel.Load.Missing -> OfflineMode(vm, lang, l.path)
                is ChatViewModel.Load.Failed -> Problem(if (lang == "hi") "मॉडल लोड नहीं हुआ" else "Could not load the model", l.error, vm, lang)
                is ChatViewModel.Load.Ready ->
                    // Hands-free voice: one big, calm screen (a thin bar at the bottom was easy to miss).
                    if (vm.live) LivePanel(vm, lang)
                    else if (vm.messages.isEmpty()) { when {
                        kidBar != null -> KidChatEmpty(vm, lang, suggest)
                        vm.studyMode -> StudyHome(vm, lang, onPicker = { picker = it to null })
                        else -> Welcome(lang, onAsk = { vm.ask(it) })
                    } }
                    else Chat(vm, lang)
            }
        }
    }
    // The tutorial (first launch, the menu, or `--es open tutorial`) sits over the chat, which keeps its state.
    if (vm.showTutorial) TutorialScreen(lang, onLang = { vm.lang = it },
        // A sample question is asked at once; while the model is still loading it waits in the box instead.
        onAsk = { vm.closeTutorial(); if (vm.load is ChatViewModel.Load.Ready) vm.ask(it) else vm.editQuestion(it) },
        onDraft = { vm.closeTutorial(); vm.editQuestion(it) }, onClose = { vm.closeTutorial() })
    }
    // Learn and Practice (LearnUi.kt) cover the chat while open; the chat keeps its state underneath.
    vm.lesson?.let { l -> LearnScreen(vm, l.packId, l.chapterNo, l.lang, onClose = { vm.closeLearn() },
        onPractice = { vm.closeLearn(); vm.startPractice(l.packId, l.chapterNo, l.lang) }) }
    if (vm.lesson == null) vm.practiceSet?.let { s -> PracticeScreen(vm, s.packId, s.chapterNo, s.lang, onClose = { vm.closePractice() }) }
    picker?.let { (practice, ids) -> ChapterPicker(vm, lang, practice, ids, onClose = { picker = null }, onPick = { id, no ->
        picker = null
        when {
            !practice && no != null -> vm.startLearn(id, no, lang, resume = true)
            no != null -> vm.startPractice(id, no, lang)
            vm.pack(id)?.demo != null -> vm.practiceDemoPage(id, lang)
            else -> vm.startPracticeFromPage(id, lang)
        } }) }
    if (showAbout) About(vm, onDismiss = { showAbout = false })
    if (showDemos) DemoPicker(vm, lang, onClose = { showDemos = false })
    if (showHistory) History(vm, lang, onDismiss = { showHistory = false })
    if (showSettings) AgentSettings(vm.agentPrefs, lang, onDismiss = { showSettings = false },
        onTutorial = { showSettings = false; vm.openTutorial() })
}

@Composable
private fun Logo(size: Int = 38) {
    Box(
        Modifier.size(size.dp).clip(RoundedCornerShape((size * 0.32).dp))
            .background(Brush.linearGradient(listOf(Brand.Indigo, Brand.Saffron))),
        contentAlignment = Alignment.Center,
    ) { Text("अ", color = Color.White, fontSize = (size * 0.5).sp, fontWeight = FontWeight.Bold) }
}

@Composable
private fun TopBar(lang: String, ready: Boolean, onLang: (String) -> Unit, onClear: () -> Unit, canClear: Boolean, menu: @Composable () -> Unit) {
    Surface(color = MaterialTheme.colorScheme.background) {
        Row(Modifier.statusBarsPadding().fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 8.dp, bottom = 8.dp),
            verticalAlignment = Alignment.CenterVertically) {
            Logo()
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text("AnuLM", style = MaterialTheme.typography.titleLarge, maxLines = 1)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(7.dp).clip(CircleShape)
                        .background(if (ready) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.outline))
                    Spacer(Modifier.width(6.dp))
                    Text(S.tagline.of(lang), style = Caption, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
            }
            LangToggle(lang, onLang)
            if (canClear) IconButton(onClick = onClear) { Icon(Icons.Rounded.AddComment, S.newChat.of(lang)) }
            menu()
        }
    }
}

/** Past chats, study / full assistant, demos, settings, tutorial and About share one menu, so the title keeps its
 *  room on a narrow phone. */
@Composable
private fun ChatMenu(lang: String, onInfo: () -> Unit, onHistory: () -> Unit, hasHistory: Boolean, onSettings: () -> Unit,
                     onTutorial: () -> Unit, study: Boolean = true, onStudy: () -> Unit = {}, onDemos: (() -> Unit)? = null) {
    var menu by remember { mutableStateOf(false) }
    Box {
        IconButton(onClick = { menu = true }) { Icon(Icons.Rounded.MoreVert, S.more.of(lang)) }
        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
            if (hasHistory) DropdownMenuItem(text = { Text(S.history.of(lang)) }, onClick = { menu = false; onHistory() },
                leadingIcon = { Icon(Icons.Rounded.History, null) })
            // Study mode hides the phone assistant's settings; the switch brings the full assistant back.
            DropdownMenuItem(text = { Text((if (study) S.fullAssistant else S.studyOnly).of(lang)) }, onClick = { menu = false; onStudy() },
                leadingIcon = { Icon(if (study) Icons.Rounded.Apps else Icons.Rounded.School, null) })
            if (onDemos != null) DropdownMenuItem(text = { Text(S.demos.of(lang)) }, onClick = { menu = false; onDemos() },
                leadingIcon = { Icon(Icons.Rounded.Science, null) })
            if (!study) DropdownMenuItem(text = { Text(S.agentSettings.of(lang)) }, onClick = { menu = false; onSettings() },
                leadingIcon = { Icon(Icons.Rounded.Tune, null) })
            DropdownMenuItem(text = { Text(S.tutorial.of(lang)) }, onClick = { menu = false; onTutorial() },
                leadingIcon = { Icon(Icons.Rounded.School, null) })
            DropdownMenuItem(text = { Text(S.about.of(lang)) }, onClick = { menu = false; onInfo() },
                leadingIcon = { Icon(Icons.Rounded.Info, null) })
        }
    }
}

@Composable
internal fun LangToggle(lang: String, onLang: (String) -> Unit) {
    // Each half is a 48 dp touch target around a smaller pill, and TalkBack reads it as a tab.
    Row(Modifier.selectableGroup().clip(RoundedCornerShape(50)).background(MaterialTheme.colorScheme.surfaceContainerHigh).padding(2.dp),
        verticalAlignment = Alignment.CenterVertically) {
        for ((code, label) in listOf("en" to "EN", "hi" to "हिं")) {
            val on = code == lang
            Box(Modifier.sizeIn(minWidth = 48.dp, minHeight = 48.dp).clip(RoundedCornerShape(50))
                .selectable(selected = on, role = Role.Tab, onClick = { onLang(code) })
                .semantics { contentDescription = (if (code == "en") S.english else S.hindi).of(lang) },
                contentAlignment = Alignment.Center) {
                Box(Modifier.clip(RoundedCornerShape(50))
                    .background(if (on) MaterialTheme.colorScheme.primary else Color.Transparent)
                    .padding(horizontal = 10.dp, vertical = 5.dp)) {
                    Text(label, style = MaterialTheme.typography.labelLarge,
                        color = if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

@Composable
private fun LoadingView(lang: String, unpacking: ChatViewModel.Load.Unpacking? = null) {
    Column(Modifier.fillMaxSize().padding(32.dp), verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally) {
        Logo(72)
        Spacer(Modifier.height(24.dp))
        val hi = lang == "hi"
        Text(if (unpacking != null) (if (hi) "पहली बार तैयारी हो रही है" else "Getting ready the first time")
             else (if (hi) "तैयार हो रहा हूँ…" else "Getting ready…"), style = MaterialTheme.typography.titleLarge,
             fontWeight = FontWeight.Bold, textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text(if (unpacking != null) (if (hi) "सिर्फ़ पहली बार · ${unpacking.doneMb}${if (unpacking.totalMb > 0) " / ${unpacking.totalMb}" else ""} MB"
                                     else "First launch only · ${unpacking.doneMb}${if (unpacking.totalMb > 0) " / ${unpacking.totalMb}" else ""} MB")
             else if (hi) "सब कुछ इसी फ़ोन पर चलता है · इंटरनेट नहीं चाहिए"
             else "Everything runs on this phone · no internet needed",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center)
        Spacer(Modifier.height(24.dp))
        // First launch takes a while: use it to say what the app is (one card every 5 s).
        if (unpacking != null) {
            var k by remember { mutableStateOf(0) }
            LaunchedEffect(Unit) { while (true) { kotlinx.coroutines.delay(5000); k = (k + 1) % ONBOARD.size } }
            val (icon, slide) = ONBOARD[k]
            Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.primaryContainer,
                modifier = Modifier.fillMaxWidth().animateContentSize()) {
                Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(icon, null, Modifier.size(28.dp), tint = MaterialTheme.colorScheme.onPrimaryContainer)
                    Spacer(Modifier.width(14.dp))
                    Text(slide.of(lang), style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onPrimaryContainer)
                }
            }
            Row(Modifier.padding(top = 10.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                for (i in ONBOARD.indices) Box(Modifier.size(7.dp).clip(CircleShape)
                    .background(if (i == k) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant))
            }
            Spacer(Modifier.height(24.dp))
        }
        if (unpacking != null && unpacking.totalMb > 0)
            LinearProgressIndicator({ unpacking.doneMb.toFloat() / unpacking.totalMb }, Modifier.width(180.dp).clip(RoundedCornerShape(50)))
        else LinearProgressIndicator(Modifier.width(180.dp).clip(RoundedCornerShape(50)))
    }
}

private val ONBOARD = listOf(
    Icons.Rounded.Lightbulb to L("Ask any question from your maths, science, English or Hindi lessons: I explain it step by step.",
        "गणित, विज्ञान, English या हिंदी के पाठ का कोई भी सवाल पूछो: मैं कदम-दर-कदम समझाऊँगा।"),
    Icons.Rounded.DocumentScanner to L("Take a photo of a book page or your copy: I read it and check your answers.",
        "किताब के पेज या अपनी कॉपी की फ़ोटो लो: मैं पढ़कर तुम्हारे उत्तर जाँचूँगा।"),
    Icons.Rounded.Mic to L("Tap \"Talk to me\" and just speak, in Hindi or English. Everything stays on this phone.",
        "\"बोलकर पूछो\" दबाओ और बस बोलो, हिंदी या English में। सब कुछ इसी फ़ोन पर रहता है।"),
)

/** No model yet: Offline mode downloads it once (resumable, checked), or the person picks a model file. */
@Composable
private fun OfflineMode(vm: ChatViewModel, lang: String, devPath: String) {
    val hi = lang == "hi"
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { vm.importModel(it) }
    val d = vm.download
    val total = d?.totalMb ?: 0
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(32.dp), verticalArrangement = Arrangement.Center) {
        Icon(Icons.Rounded.CloudDownload, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(40.dp))
        Spacer(Modifier.height(12.dp))
        Text(if (hi) "ऑफ़लाइन मोड" else "Offline mode", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(8.dp))
        Text(if (hi) "AnuLM इसी फ़ोन पर जवाब देता है, बिना इंटरनेट के। मॉडल एक बार डाउनलोड करें ($total MB); उसके बाद यह ऑफ़लाइन चलता है। आपके सवाल, आवाज़ और फ़ोटो कहीं नहीं भेजे जाते।"
             else "AnuLM answers on this phone, with no internet. Download the model once ($total MB); after that it works offline. Your questions, voice and photos are never sent anywhere.",
             style = MaterialTheme.typography.bodyMedium)
        Spacer(Modifier.height(16.dp))
        when {
            d == null -> {}
            d.placeholder -> Text(if (hi) "डाउनलोड सर्वर अभी तय नहीं हुआ है। नीचे से मॉडल फ़ाइल चुनें।"
                                  else "The download server is not set up yet. Choose a model file below instead.",
                                  style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            d.running -> {
                LinearProgressIndicator(progress = { if (d.totalMb > 0) d.doneMb.toFloat() / d.totalMb else 0f }, modifier = Modifier.fillMaxWidth())
                Spacer(Modifier.height(8.dp))
                Text("${d.doneMb} / ${d.totalMb} MB", style = MaterialTheme.typography.bodySmall)
                Spacer(Modifier.height(8.dp))
                OutlinedButton(onClick = { vm.pauseDownload() }) {
                    Icon(Icons.Rounded.Pause, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp))
                    Text(if (hi) "रोकें" else "Pause")
                }
            }
            else -> {
                if (d.metered) {
                    Text(if (hi) "आप मोबाइल डेटा पर हैं। ${d.totalMb} MB के लिए वाई-फ़ाई बेहतर है।"
                         else "You are on mobile data. Wi-Fi is better for ${d.totalMb} MB.", style = MaterialTheme.typography.bodySmall)
                    Spacer(Modifier.height(8.dp))
                }
                d.error?.let { NoteBar(it); Spacer(Modifier.height(8.dp)) }
                Button(onClick = { vm.startDownload() }) {
                    Icon(Icons.Rounded.CloudDownload, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp))
                    Text(when {
                        d.doneMb > 0 -> if (hi) "जारी रखें (${d.doneMb} / ${d.totalMb} MB)" else "Resume (${d.doneMb} / ${d.totalMb} MB)"
                        else -> if (hi) "मॉडल डाउनलोड करें (${d.totalMb} MB)" else "Download the model (${d.totalMb} MB)"
                    })
                }
            }
        }
        Spacer(Modifier.height(20.dp))
        val busy = vm.importing
        if (busy != null) {
            LinearProgressIndicator(Modifier.fillMaxWidth()); Spacer(Modifier.height(8.dp))
            Text(busy, style = MaterialTheme.typography.bodySmall)
        } else if (d?.running != true) OutlinedButton(onClick = { pick.launch(arrayOf("*/*")) }) {
            Icon(Icons.Rounded.FolderOpen, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp))
            Text(S.chooseModel.of(lang))
        }
        if (BuildConfig.DEBUG) {
            Spacer(Modifier.height(12.dp))
            Text("Developers: adb push anulm.pte $devPath", style = MaterialTheme.typography.bodySmall,
                 color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun Problem(title: String, body: String, vm: ChatViewModel, lang: String) {
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { vm.importModel(it) }
    Column(Modifier.fillMaxSize().padding(32.dp), verticalArrangement = Arrangement.Center) {
        Icon(Icons.Rounded.ErrorOutline, null, tint = MaterialTheme.colorScheme.error, modifier = Modifier.size(40.dp))
        Spacer(Modifier.height(12.dp))
        Text(title, style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.height(8.dp))
        Text(body, style = MaterialTheme.typography.bodyMedium)
        Spacer(Modifier.height(20.dp))
        val busy = vm.importing
        if (busy != null) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Spacer(Modifier.height(8.dp))
            Text(busy, style = MaterialTheme.typography.bodySmall)
        } else Button(onClick = { pick.launch(arrayOf("*/*")) }) {
            Icon(Icons.Rounded.FolderOpen, null, Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text(S.chooseModel.of(lang))
        }
    }
}

// ------------------------------------------------------------------ kid chat, empty
/** An empty chat inside the kid app: a friendly hello for the open chapter or subject, questions to tap (asked at
 *  once), and the photo and voice ways in. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun KidChatEmpty(vm: ChatViewModel, lang: String, suggest: List<String>) {
    val c = MaterialTheme.colorScheme
    val hi = lang == "hi"
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 16.dp, bottom = 24.dp)) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Image(painterResource(R.drawable.ic_anu_mark), contentDescription = null, modifier = Modifier.size(56.dp))
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    val t = if (hi) "पूछो, मैं समझाऊँगा! 🙌" else "Ask me, I'll explain! 🙌"
                    Text(t, style = MaterialTheme.typography.titleLarge.fit(t), fontWeight = FontWeight.Bold)
                    val sub = when {
                        vm.scope != null -> if (hi) "${vm.scope} से कोई भी सवाल" else "Any question on ${vm.scope}"
                        else -> if (hi) "अपनी किताब से कुछ भी, लिखकर या बोलकर" else "Anything from your books, typed or spoken"
                    }
                    Text(sub, style = MaterialTheme.typography.bodyMedium.fit(sub), color = c.onSurfaceVariant)
                }
            }
            Spacer(Modifier.height(20.dp))
            if (suggest.isNotEmpty()) {
                val t = if (hi) "ये पूछकर देखो" else "Try asking"
                Text(t, style = MaterialTheme.typography.titleSmall.fit(t), fontWeight = FontWeight.Bold, color = c.onSurfaceVariant)
                Spacer(Modifier.height(10.dp))
            }
        }
        // Each idea in its own bright colour (the home's palette), so the list reads as a set of cards, not a form.
        itemsIndexed(suggest) { i, q ->
            val tone = longArrayOf(0xFF7C4DFF, 0xFF00A884, 0xFFFF7043, 0xFFE91E63, 0xFF1E88E5)[i % 5]
            Surface(shape = RoundedCornerShape(20.dp), color = soft(tone),
                modifier = Modifier.fillMaxWidth().padding(bottom = 10.dp).clip(RoundedCornerShape(20.dp)).clickable(enabled = !vm.busy) { vm.ask(q) }) {
                Row(Modifier.heightIn(min = 60.dp).padding(horizontal = 14.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(40.dp).clip(CircleShape).background(Color(tone)), contentAlignment = Alignment.Center) { Text("💡", fontSize = 20.sp) }
                    Spacer(Modifier.width(12.dp))
                    Text(q, style = MaterialTheme.typography.bodyLarge.fit(q), modifier = Modifier.weight(1f))
                    Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(20.dp), tint = onSoft(tone))
                }
            }
        }
        item {
            Spacer(Modifier.height(10.dp))
            Row(Modifier.height(IntrinsicSize.Max), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                // the same icons and colours as the home screen's quick-help tiles (they were emoji here); all one height
                for ((tool, label, req) in listOf(Triple(Icons.Rounded.DocumentScanner to 0xFF00ACC1, if (hi) "पेज स्कैन करो" else "Scan a page", "scan"),
                    Triple(Icons.Rounded.FactCheck to 0xFF43A047, if (hi) "कॉपी जाँचो" else "Check my copy", "copy"),
                    Triple(Icons.Rounded.RecordVoiceOver to 0xFFFF7043, if (hi) "बोलकर पूछो" else "Talk to me", "live")))
                    Surface(shape = RoundedCornerShape(18.dp), color = c.surfaceContainerLow,
                        modifier = Modifier.weight(1f).fillMaxHeight().heightIn(min = 100.dp).clip(RoundedCornerShape(18.dp)).clickable(enabled = !vm.busy) { vm.studyRequest = req }) {
                        Column(Modifier.padding(horizontal = 8.dp, vertical = 12.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
                            Box(Modifier.size(44.dp).clip(RoundedCornerShape(14.dp)).background(Color(tool.second)), contentAlignment = Alignment.Center) {
                                Icon(tool.first, null, tint = Color.White, modifier = Modifier.size(26.dp))
                            }
                            Spacer(Modifier.height(8.dp))
                            Text(label, style = MaterialTheme.typography.labelLarge.fit(label), textAlign = TextAlign.Center, maxLines = 2)
                        }
                    }
            }
        }
    }
}

// ------------------------------------------------------------------ study home
/** The learning-first home: the voice tutor first, then the four study tools, then the pack's chapters. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun StudyHome(vm: ChatViewModel, lang: String, onPicker: (Boolean) -> Unit = {}) {
    val c = MaterialTheme.colorScheme
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 24.dp)) {
        item {
            Text("${S.studyHello.of(lang)} 📚", style = MaterialTheme.typography.headlineMedium)
            Spacer(Modifier.height(6.dp))
            Text(S.studyIntro.of(lang), style = MaterialTheme.typography.bodyLarge, color = c.onSurfaceVariant)
            Spacer(Modifier.height(16.dp))
            // The voice tutor: the main way in.
            Surface(shape = RoundedCornerShape(24.dp), color = c.primary, modifier = Modifier.fillMaxWidth()
                .clickable { vm.studyRequest = "live" }) {
                Row(Modifier.padding(20.dp), verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(52.dp).clip(CircleShape).background(c.onPrimary.copy(alpha = 0.15f)), contentAlignment = Alignment.Center) {
                        Icon(Icons.Rounded.RecordVoiceOver, null, Modifier.size(28.dp), tint = c.onPrimary)
                    }
                    Spacer(Modifier.width(16.dp))
                    Column(Modifier.weight(1f)) {
                        Text(S.talkTutor.of(lang), style = MaterialTheme.typography.titleLarge, color = c.onPrimary)
                        Text(S.talkTutorSub.of(lang), style = MaterialTheme.typography.bodyMedium, color = c.onPrimary.copy(alpha = 0.85f))
                    }
                }
            }
            Spacer(Modifier.height(12.dp))
            // Learn and Practice for any pack, with the streak and stars (kept on this phone)
            if (vm.allPacks.isNotEmpty()) {
                Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerLowest,
                    modifier = Modifier.fillMaxWidth().border(1.dp, c.outlineVariant, RoundedCornerShape(20.dp))) {
                    Column(Modifier.padding(14.dp)) {
                        StreakLine(vm, lang)
                        Spacer(Modifier.height(10.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            for ((practice, title, sub) in listOf(Triple(false, LS.learn, LS.learnSub), Triple(true, LS.practice, LS.practiceSub)))
                                Surface(shape = RoundedCornerShape(16.dp), color = if (practice) c.secondaryContainer else c.primaryContainer,
                                    modifier = Modifier.weight(1f).heightIn(min = 76.dp).clip(RoundedCornerShape(16.dp)).clickable { onPicker(practice) }) {
                                    Column(Modifier.padding(12.dp)) {
                                        Icon(if (practice) Icons.Rounded.EditNote else Icons.Rounded.AutoStories, null, Modifier.size(24.dp), tint = c.primary)
                                        Spacer(Modifier.height(6.dp))
                                        Text(title.of(lang), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                                        Text(sub.of(lang), style = Caption, color = c.onSurfaceVariant)
                                    }
                                }
                        }
                    }
                }
                Spacer(Modifier.height(12.dp))
            }
            val tools = listOf(
                Triple(Icons.Rounded.DocumentScanner, S.scanPage, "scan"), Triple(Icons.Rounded.FactCheck, S.checkCopy, "copy"),
                Triple(Icons.Rounded.School, S.practiceQ, "practice"), Triple(Icons.Rounded.RecordVoiceOver, S.readAloud, "read"))
            for (row in tools.chunked(2)) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    for ((icon, label, req) in row) Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerLowest,
                        modifier = Modifier.weight(1f).heightIn(min = 96.dp).border(1.dp, c.outlineVariant, RoundedCornerShape(20.dp))
                            .clickable { when (req) { "practice" -> vm.practiceQuestion(); "read" -> vm.readPractice(); else -> vm.studyRequest = req } }) {
                        Column(Modifier.padding(16.dp)) {
                            Icon(icon, null, Modifier.size(26.dp), tint = c.primary)
                            Spacer(Modifier.height(10.dp))
                            Text(label.of(lang), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
                Spacer(Modifier.height(12.dp))
            }
            Spacer(Modifier.height(8.dp))
        }
        if (vm.demos.isNotEmpty()) item {
            Text(labelCase(S.demos.of(lang)), style = MaterialTheme.typography.labelMedium, color = c.onSurfaceVariant, letterSpacing = labelSpacing)
            Spacer(Modifier.height(8.dp))
            DemoList(vm, lang)
            Spacer(Modifier.height(16.dp))
        }
        if (vm.packInfo.isEmpty()) item { Text(S.noPack.of(lang), style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant) }
        // Meaning search: an optional 193 MB download; keyword search works without it.
        if (vm.packInfo.isNotEmpty() && vm.betterSearch != "on") item {
            val st = vm.betterSearch
            Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(c.surfaceVariant.copy(alpha = 0.5f))
                .clickable(enabled = !st.startsWith("downloading")) { vm.getBetterSearch() }
                .padding(horizontal = 12.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(S.betterSearch.of(lang), style = MaterialTheme.typography.bodyLarge)
                    Text(when {
                        st.startsWith("downloading") -> st.replace("downloading", S.downloading.of(lang))
                        st.startsWith("error") -> st.removePrefix("error: ")
                        else -> S.betterSearchHint.of(lang)
                    }, style = MaterialTheme.typography.bodySmall, color = c.onSurfaceVariant)
                }
            }
            Spacer(Modifier.height(12.dp))
        }
        for ((title, chapters) in vm.packInfo) {
            item {
                Text(labelCase("${S.chapters.of(lang)} · $title"), style = MaterialTheme.typography.labelMedium,
                    color = c.onSurfaceVariant, letterSpacing = labelSpacing)
                Spacer(Modifier.height(8.dp))
            }
            items(chapters) { ch ->
                Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).clip(RoundedCornerShape(14.dp))
                    .clickable { vm.ask("$ch: ${S.explain.of(if (Regex("[\\u0900-\\u097F]").containsMatchIn(ch)) "hi" else lang)}") }
                    .padding(horizontal = 12.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.AutoMirrored.Rounded.MenuBook, null, Modifier.size(18.dp), tint = c.primary)
                    Spacer(Modifier.width(12.dp))
                    Text(ch, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                    Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(16.dp), tint = c.primary)
                }
            }
        }
    }
}

// ------------------------------------------------------------------ welcome
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Welcome(lang: String, onAsk: (String) -> Unit) {
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 24.dp)) {
        item {
            Text("${S.hello.of(lang)} 🙏", style = MaterialTheme.typography.headlineMedium)
            Spacer(Modifier.height(8.dp))
            Text(S.intro.of(lang), style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(16.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Pill(Icons.Rounded.WifiOff, S.offline.of(lang))
                Pill(Icons.Rounded.Translate, S.bilingual.of(lang))
                Pill(Icons.Rounded.VerifiedUser, S.checked.of(lang))
            }
            Spacer(Modifier.height(24.dp))
            Text(labelCase(S.tryAsking.of(lang)), style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant, letterSpacing = labelSpacing)
            Spacer(Modifier.height(8.dp))
        }
        items(CATS) { c -> CategoryCard(c, lang, onAsk); Spacer(Modifier.height(12.dp)) }
    }
}

@Composable
private fun Pill(icon: ImageVector, text: String) {
    Row(Modifier.clip(RoundedCornerShape(50)).background(MaterialTheme.colorScheme.primaryContainer)
        .padding(horizontal = 10.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, Modifier.size(14.dp), tint = MaterialTheme.colorScheme.onPrimaryContainer)
        Spacer(Modifier.width(5.dp))
        Text(text, style = Caption, color = MaterialTheme.colorScheme.onPrimaryContainer, fontWeight = FontWeight.Medium)
    }
}

@Composable
private fun CategoryCard(c: Cat, lang: String, onAsk: (String) -> Unit) {
    Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainerLowest,
        modifier = Modifier.fillMaxWidth().border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(20.dp))) {
        Column(Modifier.padding(vertical = 6.dp)) {
            Row(Modifier.padding(start = 16.dp, end = 16.dp, top = 10.dp, bottom = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(32.dp).clip(RoundedCornerShape(10.dp)).background(MaterialTheme.colorScheme.secondaryContainer),
                    contentAlignment = Alignment.Center) {
                    Icon(c.icon, null, Modifier.size(18.dp), tint = MaterialTheme.colorScheme.onSecondaryContainer)
                }
                Spacer(Modifier.width(12.dp))
                Text(c.title.of(lang), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            }
            for (q in c.qs) {
                Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).clickable { onAsk(q.of(lang)) }.padding(horizontal = 16.dp, vertical = 11.dp),
                    verticalAlignment = Alignment.CenterVertically) {
                    Text(q.of(lang), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                    Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.primary)
                }
            }
        }
    }
}

// ------------------------------------------------------------------ chat
@Composable
private fun Chat(vm: ChatViewModel, lang: String) {
    val state = rememberLazyListState()
    val last = vm.messages.lastOrNull()
    LaunchedEffect(vm.messages.size, last?.text?.length, last?.answer) {
        if (vm.messages.isNotEmpty()) state.animateScrollToItem(vm.messages.size - 1)
    }
    LazyColumn(state = state, modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)) {
        items(vm.messages, key = { it.id }) { m ->
            if (m.user) UserBubble(m.text.ifEmpty { if (m.image != null) S.photoQ.of(lang) else "" }, m.image, lang,
                onEdit = if (m.image == null && !vm.busy) ({ vm.editQuestion(m.text) }) else null)
            else AnswerView(m, lang, vm)
        }
    }
}

@Composable
private fun UserBubble(text: String, image: android.graphics.Bitmap? = null, lang: String, onEdit: (() -> Unit)? = null) {
    val shape = RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp)
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        // A tap puts the question back in the box, to change and ask again.
        Surface(color = MaterialTheme.colorScheme.primary, shape = shape,
            modifier = Modifier.widthIn(max = 320.dp).clip(shape)
                .then(if (onEdit != null) Modifier.clickable(onClickLabel = S.editQ.of(lang), onClick = onEdit) else Modifier)) {
            Column {
                if (image != null) {
                    val bmp = remember(image) { image.asImageBitmap() }
                    Image(bmp, null, contentScale = ContentScale.Crop,
                        modifier = Modifier.padding(4.dp).size(220.dp).clip(RoundedCornerShape(17.dp)))
                }
                Text(text, color = MaterialTheme.colorScheme.onPrimary, style = MaterialTheme.typography.bodyLarge,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 11.dp))
            }
        }
    }
}

@Composable
private fun AnswerView(m: ChatViewModel.Msg, uiLang: String, vm: ChatViewModel) {
    val a = m.answer
    // A Hinglish answer keeps the screen's own words; only its content is in Roman letters.
    val lang = if (a?.roman == true) uiLang else a?.lang ?: uiLang
    // the word being read aloud now, when it is this message being read (UI point 18)
    val spoken = vm.speaker.word?.takeIf { it.id == m.id }
    AnimatedVisibility(visible = true, enter = fadeIn() + slideInVertically { it / 6 }) { LangText(lang) {
        Column(Modifier.fillMaxWidth().animateContentSize()) {
            // a photo with the check's marks drawn on it (copy check, UI point 30): whole, not cropped
            m.image?.let { img ->
                val bmp = remember(img) { img.asImageBitmap() }
                Image(bmp, tr(lang, "Your copy with the marks", "तुम्हारी कॉपी, निशानों के साथ"), contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxWidth().heightIn(max = 420.dp).clip(RoundedCornerShape(18.dp)))
                Spacer(Modifier.height(8.dp))
            }
            when {
                m.pending -> Thinking(lang)
                a == null -> FreeCard(m.text, lang, streaming = true, stopped = false, glow = m.id to spoken)
                a.kind == Assistant.Kind.CARD -> SafetyCard(a, lang)
                a.kind == Assistant.Kind.READ -> ReadCard(a, lang, glow = m.id to spoken)
                a.kind == Assistant.Kind.CALC -> CalcCard(a, lang)
                a.kind == Assistant.Kind.NOTE -> NoteCard(a.text, glow = m.id to spoken)
                a.kind == Assistant.Kind.LOOK -> FreeCard(a.text, lang, streaming = false, stopped = false, note = S.photoNote.of(lang), trust = Trust.PHOTO)
                a.kind == Assistant.Kind.ACT -> ActionCards(m, lang, vm)
                else -> FreeCard(a.text, lang, streaming = false, stopped = a.stopped, glow = m.id to spoken)
            }
            m.anim?.let { AnimCard(it) }
            val again = a?.kind == Assistant.Kind.FREE && !vm.busy && vm.messages.lastOrNull()?.id == m.id
            if (a != null) Meta(a, m.ms, lang, speaking = vm.speaker.speaking == m.id, onSpeak = { vm.speak(m) },
                onAgain = if (again) ({ vm.regenerate(m.id) }) else null)
        }
    } }
}

@Composable
private fun Thinking(lang: String) {
    val t = rememberInfiniteTransition(label = "dots")
    Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainerLowest) {
        Row(Modifier.padding(horizontal = 16.dp, vertical = 14.dp), verticalAlignment = Alignment.CenterVertically) {
            AnuBadge(small = true)
            Spacer(Modifier.width(10.dp))
            for (i in 0 until 3) {
                val alpha by t.animateFloat(0.25f, 1f, infiniteRepeatable(tween(500, delayMillis = i * 160), RepeatMode.Reverse), label = "d$i")
                Box(Modifier.padding(end = 5.dp).size(8.dp).alpha(alpha).clip(CircleShape).background(MaterialTheme.colorScheme.primary))
            }
            Spacer(Modifier.width(8.dp))
            Text(S.thinking.of(lang), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun CardHeader(icon: ImageVector, text: String, tint: Color) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, Modifier.size(18.dp), tint = tint)
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.labelLarge, color = tint)
    }
}

/** How far to trust an answer, shown the same way on every answer card. */
private enum class Trust { CHECKED, PACK, CALC, MODEL, PHOTO }

@Composable
private fun TrustBadge(t: Trust, lang: String) {
    val c = MaterialTheme.colorScheme
    val ex = LocalExtra.current
    val (icon, label) = when (t) {
        Trust.CHECKED -> Icons.Rounded.VerifiedUser to S.verified
        Trust.PACK -> Icons.AutoMirrored.Rounded.MenuBook to S.fromPack
        Trust.CALC -> Icons.Rounded.Calculate to S.calc
        Trust.MODEL -> Icons.Rounded.AutoAwesome to S.modelGuess
        Trust.PHOTO -> Icons.Rounded.PhotoCamera to S.photoGuess
    }
    val (bg, fg) = when (t) {
        Trust.CHECKED -> c.tertiaryContainer to c.onTertiaryContainer
        Trust.PACK -> c.primaryContainer to c.onPrimaryContainer
        Trust.CALC -> c.secondaryContainer to c.onSecondaryContainer
        Trust.MODEL, Trust.PHOTO -> ex.caution to ex.onCaution
    }
    Row(Modifier.clip(RoundedCornerShape(50)).background(bg).padding(horizontal = 10.dp, vertical = 5.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, Modifier.size(15.dp), tint = fg)
        Spacer(Modifier.width(6.dp))
        Text(label.of(lang), style = MaterialTheme.typography.labelMedium, color = fg)
    }
}

/** One shell for every answer: the same card, with the AnuLM mark (who is answering) and the trust badge on top.
 *  The child's own messages and the agent's action cards carry no mark. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AnswerShell(t: Trust, lang: String, content: @Composable ColumnScope.() -> Unit) {
    val c = MaterialTheme.colorScheme
    Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerLowest, modifier = Modifier.fillMaxWidth()
        .border(1.dp, if (t == Trust.CHECKED) c.tertiary.copy(alpha = 0.6f) else c.outlineVariant, RoundedCornerShape(20.dp))) {
        Column(Modifier.padding(16.dp)) {
            // A long Hindi trust label wraps under the mark instead of squeezing it.
            FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                AnuBadge(Modifier.align(Alignment.CenterVertically))
                TrustBadge(t, lang)
            }
            Spacer(Modifier.height(10.dp))
            content()
        }
    }
}

@Composable
private fun SafetyCard(a: Assistant.Answer, lang: String) {
    val c = MaterialTheme.colorScheme
    AnswerShell(Trust.CHECKED, lang) {
        for ((i, p) in a.cards.withIndex()) {
            if (i > 0) HorizontalDivider(Modifier.padding(vertical = 12.dp), color = c.outlineVariant)
            Text(p.title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(4.dp))
            Text(p.text, style = MaterialTheme.typography.bodyLarge)
        }
        CallChips(a.text, lang, c.tertiary, c.onTertiary)
    }
}

@Composable
private fun ReadCard(a: Assistant.Answer, lang: String, glow: Pair<Long, Speaker.Spoken?>? = null) {
    val c = MaterialTheme.colorScheme
    val src = a.source ?: return
    var open by remember { mutableStateOf(!a.grounded) }
    AnswerShell(Trust.PACK, lang) {
        if (a.grounded) {
            // A short span stays large; a written answer of a few sentences (answer bank, book sentences) reads as text.
            Text(glowing(AnnotatedString(a.text.replaceFirstChar { it.uppercase() }), glow),
                style = if (a.text.length <= 90) MaterialTheme.typography.titleLarge else MaterialTheme.typography.bodyLarge)
            Spacer(Modifier.height(12.dp))
        }
        Surface(shape = RoundedCornerShape(14.dp), color = c.surfaceContainerLow, modifier = Modifier.fillMaxWidth()
            .clickable(enabled = a.grounded) { open = !open }) {
            Column(Modifier.padding(12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.AutoMirrored.Rounded.MenuBook, null, Modifier.size(16.dp), tint = c.tertiary)
                    Spacer(Modifier.width(8.dp))
                    Column(Modifier.weight(1f)) {
                        Text(S.source.of(lang), style = Caption, color = c.tertiary, fontWeight = FontWeight.SemiBold)
                        Text(src.title, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                    }
                    if (a.grounded) Icon(if (open) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, null, tint = c.onSurfaceVariant)
                }
                AnimatedVisibility(open) {
                    Text(marked(src.text, a.text), style = MaterialTheme.typography.bodyMedium, color = c.onSurface,
                        modifier = Modifier.padding(top = 8.dp))
                }
            }
        }
        CallChips(src.text, lang, c.primary, c.onPrimary)
    }
}

@Composable
private fun CalcCard(a: Assistant.Answer, lang: String) {
    AnswerShell(Trust.CALC, lang) {
        Text(a.text, style = MaterialTheme.typography.headlineMedium)
    }
}

private fun toolIcon(tool: String?) = when (tool) {
    "set_alarm" -> Icons.Rounded.Alarm; "set_timer" -> Icons.Rounded.Timer; "set_reminder" -> Icons.Rounded.Event
    "call" -> Icons.Rounded.Call; "send_sms" -> Icons.Rounded.Sms; "send_email" -> Icons.Rounded.Email; "flashlight" -> Icons.Rounded.FlashlightOn
    "volume" -> Icons.AutoMirrored.Rounded.VolumeUp; "datetime" -> Icons.Rounded.Schedule; "calculator" -> Icons.Rounded.Calculate
    "add_note" -> Icons.Rounded.EditNote; "show_notes" -> Icons.AutoMirrored.Rounded.ListAlt
    "save_contact" -> Icons.Rounded.Call; "search_chats" -> Icons.Rounded.Schedule; else -> Icons.Rounded.CloudOff
}

/** The agent's steps. A plan of several steps is shown first as a checklist ("I will do these 3
 *  things"), each with what it changes and whether it can be taken back; nothing runs until "Do all".
 *  Then hand-off steps wait for a tap that opens the phone's own screen (the person finishes there);
 *  local steps have run and show their result. */
@Composable
private fun ActionCards(m: ChatViewModel.Msg, lang: String, vm: ChatViewModel) {
    val c = MaterialTheme.colorScheme
    val ctx = LocalContext.current
    val hi = lang == "hi"
    // A reminder the app keeps itself is a notification: ask for that permission (Android 13+)
    // when the person taps, then set it either way (without it the reminder is kept but silent).
    var pendingTap by remember { mutableStateOf(-1) }
    val goOn = { if (pendingTap >= 0) vm.openAction(m.id, pendingTap, ctx); pendingTap = -1 }
    val notifPermission = rememberExplainedPermission(if (Build.VERSION.SDK_INT >= 33) Manifest.permission.POST_NOTIFICATIONS else "",
        lang, PermissionText.notify(lang), onDenied = goOn, onGranted = goOn)
    // A call or SMS to a name with no number: ask once to read the phone's contacts (read only, never
    // leaves the phone), then open it either way (without it, saved numbers still work).
    val contactsPermission = rememberExplainedPermission(Manifest.permission.READ_CONTACTS, lang, PermissionText.contacts(lang),
        onDenied = goOn, onGranted = goOn)
    val tap = { i: Int ->
        val st = m.actions[i].step
        if (st.tool == "set_reminder" && Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            pendingTap = i; notifPermission()
        } else if (st.tool in setOf("call", "send_sms") && (st.args["number"] as String?).isNullOrEmpty() &&
            !(st.args["contact"] as String?).isNullOrBlank() && !Memory.hasContactsPermission(ctx) &&
            Memory.matchContacts(People(ctx).all(), st.args["contact"] as String).isEmpty()) {
            pendingTap = i; contactsPermission()
        } else vm.openAction(m.id, i, ctx)
    }
    val planning = m.actions.any { it.state == "planned" || it.state == "dropped" }
    // Hinglish: the Hindi texts in Roman letters; the buttons stay in the screen's language.
    val roman = m.answer?.roman == true
    val cl = if (roman) "hi" else lang
    val t = { x: String -> if (roman) Roman.roman(x) else x }
    val describe = { act: ChatViewModel.Action -> t(act.desc.ifEmpty { Tools.describe(act.step, cl) }) }
    val gone = mapOf("off" to S.toolOff.of(lang), "limit" to S.overLimit.of(lang))
    if (planning) {
        val n = m.actions.count { it.state == "planned" || it.state == "dropped" }
        Surface(shape = RoundedCornerShape(20.dp), color = c.secondaryContainer, contentColor = c.onSecondaryContainer,
            modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp)) {
                CardHeader(Icons.Rounded.Checklist, if (n == 1) S.planOne.of(lang) else S.planTitle.of(lang).format(n), c.onSecondaryContainer)
                Spacer(Modifier.height(8.dp))
                m.actions.forEachIndexed { i, act ->
                    val s = act.step
                    val off = act.state != "planned"
                    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp).alpha(if (off) 0.5f else 1f), verticalAlignment = Alignment.Top) {
                        Text("${i + 1}.", style = MaterialTheme.typography.titleMedium, modifier = Modifier.width(26.dp))
                        Icon(toolIcon(s.tool), null, Modifier.padding(top = 2.dp).size(20.dp))
                        Spacer(Modifier.width(10.dp))
                        Column(Modifier.weight(1f)) {
                            Text(when (act.state) {
                                "unsupported" -> if (s.why == "conditional") (if (hi) "शर्त पर काम नहीं हो सकता: ${s.q}" else "Can't wait for a condition: ${s.q}")
                                                 else if (hi) "यह ऑफ़लाइन नहीं हो सकता: ${s.q}" else "Can't do this offline: ${s.q}"
                                "skipped" -> (if (hi) "अलग से पूछें: " else "Ask on its own: ") + s.q
                                else -> describe(act)
                            }, style = MaterialTheme.typography.titleMedium)
                            if (act.state in gone) Text(gone.getValue(act.state), style = MaterialTheme.typography.bodySmall)
                            else if (s.kind == "tool") Text(t(Tools.undoNote(s, cl)), style = MaterialTheme.typography.bodySmall)
                            if (s.missing.isNotEmpty() && s.kind == "tool")
                                Text(if (hi) "कुछ जानकारी अगली स्क्रीन पर भरनी होगी" else "Some details to fill in on the next screen",
                                    style = MaterialTheme.typography.bodySmall)
                        }
                        if (act.state == "planned" || act.state == "dropped")
                            TextButton(onClick = { vm.toggleStep(m.id, i) }) {
                                Text((if (act.state == "planned") S.leaveOut else S.putBack).of(lang))
                            }
                    }
                }
                if (m.actions.any { it.state == "planned" && it.step.tool in Tools.HANDOFF }) {
                    Spacer(Modifier.height(4.dp))
                    Text(S.handoffHint.of(lang), style = MaterialTheme.typography.bodySmall)
                }
                Spacer(Modifier.height(12.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Button(onClick = { vm.runPlan(m.id) }, enabled = m.actions.any { it.state == "planned" }) {
                        Icon(Icons.Rounded.PlayArrow, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp))
                        Text((if (n == 1) S.doIt else S.doAll).of(lang))
                    }
                    OutlinedButton(onClick = { vm.cancelPlan(m.id) }) { Text(S.cancel.of(lang)) }
                    // Shown because a tool is set to "Ask": allow it from now on, and do it.
                    if (m.actions.any { it.state == "planned" && vm.agentPrefs.mode(it.step.tool) == AgentPrefs.Mode.ASK })
                        TextButton(onClick = { vm.allowAlways(m.id) }) { Text(S.alwaysAllow.of(lang)) }
                }
            }
        }
        return
    }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        m.actions.forEachIndexed { i, act ->
            val s = act.step
            val bg = when (act.state) { "unsupported", "cancelled", "dropped", "expired", "off", "limit" -> c.surfaceContainerLowest; "failed" -> c.errorContainer; else -> c.secondaryContainer }
            val fg = if (act.state == "failed") c.onErrorContainer else c.onSecondaryContainer
            Surface(shape = RoundedCornerShape(20.dp), color = bg, contentColor = fg, modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(toolIcon(s.tool), null, Modifier.size(22.dp), tint = fg)
                        Spacer(Modifier.width(10.dp))
                        Text(when (act.state) {
                                "unsupported" -> if (s.why == "conditional") (if (hi) "शर्त पर काम नहीं हो सकता" else "Can't wait for a condition")
                                                 else if (hi) "यह ऑफ़लाइन नहीं हो सकता" else "Can't do this offline"
                                "skipped" -> if (hi) "इसे अलग से पूछें" else "Ask this on its own"
                                else -> describe(act)
                            }, style = MaterialTheme.typography.titleMedium, color = fg, modifier = Modifier.weight(1f))
                        when (act.state) {
                            "done" -> DoneMark(S.done.of(lang), c.primary, vm.takeFresh(m.id, i))
                            "failed" -> Icon(Icons.Rounded.ErrorOutline, S.failed.of(lang), Modifier.size(20.dp), tint = fg)
                        }
                    }
                    val body = when (act.state) {
                        "unsupported" -> if (s.why == "conditional")
                                             (if (hi) "फ़ोन किसी शर्त (\"अगर …\") का इंतज़ार नहीं कर सकता, इसलिए कुछ नहीं चलाया। बिना \"अगर\" के कहें तो अभी कर दूँगा।"
                                              else "The phone can't wait for a condition (\"if …\"), so nothing was run. Say it without \"if\" and I'll do it now.")
                                         else if (hi) "\"${s.q}\" के लिए इंटरनेट या किसी दूसरे ऐप की ज़रूरत है। AnuLM पूरी तरह ऑफ़लाइन चलता है।"
                                         else "\"${s.q}\" needs the internet or another app. AnuLM works fully offline."
                        "skipped" -> s.q
                        "cancelled", "dropped" -> S.cancelled.of(lang)
                        "expired" -> S.expired.of(lang)
                        "off", "limit" -> gone.getValue(act.state)
                        else -> t(act.result).takeIf { it.isNotEmpty() && it != describe(act) } ?: ""
                    }
                    if (body.isNotEmpty()) {
                        Spacer(Modifier.height(6.dp))
                        Text(body, style = MaterialTheme.typography.bodyLarge, color = fg)
                    }
                    if (s.missing.isNotEmpty() && act.state == "ready") {
                        Spacer(Modifier.height(6.dp))
                        Text(if (hi) "कुछ जानकारी नहीं मिली — खुलने वाली स्क्रीन पर भरें" else "Some details were not clear — fill them in on the next screen",
                            style = MaterialTheme.typography.bodySmall, color = fg)
                    }
                    if (act.state == "ready") {
                        Spacer(Modifier.height(10.dp))
                        FilledTonalButton(onClick = { tap(i) }) {
                            Icon(Icons.AutoMirrored.Rounded.OpenInNew, null, Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(Tools.button(s, lang))
                        }
                    }
                    if (act.state == "done" && act.value != null && (s.tool == "add_note" || s.tool == "set_reminder" || s.tool == "save_contact")) {
                        TextButton(onClick = { vm.undo(m.id, i) }) {
                            Text(if (s.tool == "set_reminder") (if (hi) "रद्द करें" else "Cancel reminder") else (if (hi) "वापस लें" else "Undo"))
                        }
                    }
                }
            }
        }
    }
}

/** The tick on a finished step; a step finished just now springs in, with a short buzz. */
@Composable
private fun DoneMark(label: String, tint: Color, fresh: Boolean) {
    val view = LocalView.current
    val scale = remember { Animatable(if (fresh) 0.2f else 1f) }
    LaunchedEffect(Unit) {
        if (!fresh) return@LaunchedEffect
        view.performHapticFeedback(if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.CONFIRM else HapticFeedbackConstants.VIRTUAL_KEY)
        scale.animateTo(1f, spring(dampingRatio = Spring.DampingRatioMediumBouncy, stiffness = Spring.StiffnessLow))
    }
    Icon(Icons.Rounded.CheckCircle, label, Modifier.size(22.dp).graphicsLayer { scaleX = scale.value; scaleY = scale.value }, tint = tint)
}

@Composable
private fun NoteCard(text: String, glow: Pair<Long, Speaker.Spoken?>? = null) {
    Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainerLowest) {
        Column(Modifier.padding(16.dp)) {
            AnuBadge()
            Spacer(Modifier.height(8.dp))
            Text(glowing(AnnotatedString(text), glow), style = MaterialTheme.typography.bodyLarge)
        }
    }
}

/** A short note for the child (could not read the photo, no microphone, nothing heard): kind words on a soft
 *  colour with a bulb, not red error text; the cross hides it. */
@Composable
internal fun NoteBar(text: String, onClose: (() -> Unit)? = null, action: String? = null, onAction: (() -> Unit)? = null) {
    val ex = LocalExtra.current
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp).clip(RoundedCornerShape(16.dp)).background(ex.caution)
        .padding(start = 12.dp, top = 8.dp, bottom = 8.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text("💡", fontSize = 18.sp)
        Spacer(Modifier.width(10.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium.fit(text), color = ex.onCaution, modifier = Modifier.weight(1f))
        // UI point 89: one button that does the fix ("take the photo again", "open settings")
        if (action != null && onAction != null) FilledTonalButton(onClick = onAction, Modifier.padding(start = 6.dp).heightIn(min = 44.dp),
            contentPadding = PaddingValues(horizontal = 12.dp)) { Text(action, style = MaterialTheme.typography.labelLarge, maxLines = 2) }
        if (onClose != null) IconButton(onClick = onClose, Modifier.size(36.dp)) { Icon(Icons.Rounded.Close, null, Modifier.size(18.dp), tint = ex.onCaution) }
    }
}

/** The passage with the short answer marked, so a reader sees where it came from. */
@Composable
private fun marked(text: String, answer: String) = buildAnnotatedString {
    val at = if (answer.isBlank()) -1 else text.indexOf(answer, ignoreCase = true)
    if (at < 0) { append(text); return@buildAnnotatedString }
    append(text.substring(0, at))
    withStyle(SpanStyle(background = MaterialTheme.colorScheme.secondaryContainer,
        color = MaterialTheme.colorScheme.onSecondaryContainer, fontWeight = FontWeight.SemiBold)) {
        append(text.substring(at, at + answer.length))
    }
    append(text.substring(at + answer.length))
}

@Composable
private fun FreeCard(text: String, lang: String, streaming: Boolean, stopped: Boolean, note: String = S.unchecked.of(lang),
                     trust: Trust = Trust.MODEL, glow: Pair<Long, Speaker.Spoken?>? = null) {
    val c = MaterialTheme.colorScheme
    AnswerShell(trust, lang) {
        Text(glowing(rich(text + if (streaming) " ▍" else ""), glow), style = MaterialTheme.typography.bodyLarge)
        if (!streaming) {
            if (stopped) Text(S.stopped.of(lang), style = Caption, color = c.onSurfaceVariant, modifier = Modifier.padding(top = 6.dp))
            Spacer(Modifier.height(10.dp))
            Text(note, style = MaterialTheme.typography.bodySmall, color = c.onSurfaceVariant)
        }
    }
}

/** [display] with the word being read aloud lit up (UI point 18). [glow]: the message's id and the word the voice is
 *  saying now (null between words and when the message is not being read). The place found last is kept per
 *  message, so a growing (streaming) text does not start the search over. */
@Composable
private fun glowing(display: AnnotatedString, glow: Pair<Long, Speaker.Spoken?>?): AnnotatedString {
    if (glow == null) return display
    var from by remember(glow.first) { mutableIntStateOf(0) }
    var at by remember(glow.first) { mutableStateOf<IntRange?>(null) }
    val w = glow.second
    LaunchedEffect(glow.first, w?.n) {
        if (w == null) { from = 0; at = null }
        else Karaoke.find(display.text, w.word, from)?.let { at = it; from = it.last + 1 }
    }
    val r = at?.takeIf { w != null && it.last < display.length } ?: return display
    return AnnotatedString.Builder(display).apply {
        addStyle(SpanStyle(background = MaterialTheme.colorScheme.tertiaryContainer, color = MaterialTheme.colorScheme.onTertiaryContainer,
            fontWeight = FontWeight.SemiBold), r.first, r.last + 1)
    }.toAnnotatedString()
}

/** The little markdown a model writes: "- " or "* " lists become bullets, **words** bold. */
private fun rich(text: String): AnnotatedString = buildAnnotatedString {
    val lines = text.split("\n")
    for ((k, raw) in lines.withIndex()) {
        var line = raw
        Regex("""^\s*[-*•]\s+""").find(line)?.let { append("•  "); line = line.substring(it.range.last + 1) }
        val parts = line.split("**")
        for ((j, p) in parts.withIndex())
            if (j % 2 == 1 && j < parts.size - 1) withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append(p) } else append(p)
        if (k < lines.size - 1) append("\n")
    }
}

@Composable
private fun CallChips(text: String, lang: String, bg: Color, fg: Color) {
    val nums = helplines(text)
    if (nums.isEmpty()) return
    val ctx = LocalContext.current
    Spacer(Modifier.height(12.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for (n in nums) {
            Row(Modifier.heightIn(min = 48.dp).clip(RoundedCornerShape(50)).background(bg)
                .clickable { ctx.startActivity(Intent(Intent.ACTION_DIAL, Uri.parse("tel:" + n.replace("-", "")))) }
                .padding(horizontal = 14.dp, vertical = 7.dp), verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Rounded.Call, null, Modifier.size(15.dp), tint = fg)
                Spacer(Modifier.width(6.dp))
                Text("${S.call.of(lang)} $n", style = MaterialTheme.typography.labelLarge, color = fg)
            }
        }
    }
}

@Composable
private fun Meta(a: Assistant.Answer, ms: Long, lang: String, speaking: Boolean = false, onSpeak: () -> Unit = {},
                 onAgain: (() -> Unit)? = null) {
    val ctx = LocalContext.current
    val c = MaterialTheme.colorScheme
    val share = when (a.kind) {
        Assistant.Kind.CARD -> a.text
        Assistant.Kind.READ -> listOf(a.text, a.source?.let { "${S.source.of(lang)}: ${it.title}. ${it.text}" } ?: "")
            .filter { it.isNotBlank() }.joinToString("\n\n")
        else -> if (a.roman) Roman.roman(a.text) else a.text
    } + "\n\n— AnuLM (offline)"
    val info = when (a.kind) {
        Assistant.Kind.CARD -> if (lang == "hi") "जाँचा हुआ पाठ · तुरंत" else "checked text · instant"
        Assistant.Kind.CALC -> if (lang == "hi") "कैलकुलेटर · तुरंत" else "calculator · instant"
        Assistant.Kind.NOTE -> ""
        Assistant.Kind.ACT -> (if (lang == "hi") "फ़ोन पर काम · %.1f s" else "phone action · %.1f s").format(ms / 1000.0)
        Assistant.Kind.LOOK -> (if (lang == "hi") "फ़ोटो · %.1f s" else "photo · %.1f s").format(ms / 1000.0)
        else -> if (ms > 0) (if (lang == "hi") "इसी फ़ोन पर · %.1f s" else "on this phone · %.1f s").format(ms / 1000.0) else ""
    }
    Row(Modifier.fillMaxWidth().padding(start = 6.dp, top = 2.dp), verticalAlignment = Alignment.CenterVertically) {
        Icon(Icons.Rounded.PhoneAndroid, null, Modifier.size(13.dp), tint = c.onSurfaceVariant)
        Spacer(Modifier.width(4.dp))
        Text(info, style = Caption, color = c.onSurfaceVariant, modifier = Modifier.weight(1f))
        if (onAgain != null) IconButton(onClick = onAgain) {
            Icon(Icons.Rounded.Refresh, S.answerAgain.of(lang), Modifier.size(19.dp), tint = c.onSurfaceVariant)
        }
        IconButton(onClick = onSpeak) {
            Icon(if (speaking) Icons.Rounded.Stop else Icons.AutoMirrored.Rounded.VolumeUp,
                 if (speaking) (if (lang == "hi") "पढ़ना रोकें" else "Stop reading") else (if (lang == "hi") "सुनें" else "Read aloud"),
                 Modifier.size(19.dp), tint = if (speaking) c.primary else c.onSurfaceVariant)
        }
        IconButton(onClick = {
            (ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager).setPrimaryClip(ClipData.newPlainText("AnuLM", share))
        }) { Icon(Icons.Rounded.ContentCopy, S.copy.of(lang), Modifier.size(19.dp), tint = c.onSurfaceVariant) }
        IconButton(onClick = {
            ctx.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, share), null))
        }) { Icon(Icons.Rounded.Share, S.share.of(lang), Modifier.size(19.dp), tint = c.onSurfaceVariant) }
    }
}

// ------------------------------------------------------------------ input
@Composable
private fun InputBar(lang: String, vm: ChatViewModel, onSend: (String) -> Unit, onStop: () -> Unit) {
    val busy = vm.busy
    var text by rememberSaveable { mutableStateOf("") }
    val c = MaterialTheme.colorScheme
    val ctx = LocalContext.current
    val send = { if (text.isNotBlank() && !busy) { onSend(text); text = "" } }
    val media = vm.assistant?.engine?.multimodal == true
    // A transcript lands in the box to be checked (and edited) before it is sent.
    LaunchedEffect(vm.heard) { vm.heard?.let { text = it.second } }
    // the app's own explainer first, then Android's box (UI point 3; Permissions.kt)
    val mic = rememberExplainedPermission(Manifest.permission.RECORD_AUDIO, lang, PermissionText.mic(lang),
        onDenied = { vm.note(micNote(lang), "settings") }) { vm.startListening() }
    val goLive = rememberExplainedPermission(Manifest.permission.RECORD_AUDIO, lang, PermissionText.mic(lang),
        onDenied = { vm.note(micNote(lang), "settings") }) { vm.startLive() }
    // The next photo is a book page to scan (page scan), not a picture to describe.
    var scanNext by rememberSaveable { mutableStateOf(false) }
    // The next photo is the student's written working, to be checked.
    var copyNext by rememberSaveable { mutableStateOf(false) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri: Uri? ->
        if (uri != null) { when {
            scanNext -> vm.scanPage(uri)
            copyNext -> { vm.checkCopy(uri, text); text = "" }
            else -> { vm.lookUri(uri, text); text = "" } } }
        scanNext = false; copyNext = false
    }
    // A photo straight from the camera app (no camera permission: the camera app takes it, and only
    // this one picture comes back). On Android 10+ it goes to a MediaStore item in Pictures/AnuLM, not
    // to this app's FileProvider: while the camera is open the phone may stop this app to free memory,
    // and some phones (OPPO) then refuse to restart it for the camera to write the photo. (Not a
    // pending item: only its owner may write one, and the OPPO camera crashes on it.) The item is
    // deleted once read. `shot` is saveable so the photo is found again if the app was restarted.
    var shot by rememberSaveable { mutableStateOf<Uri?>(null) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok ->
        shot?.let { u ->
            if (ok && scanNext) vm.scanPage(u, deleteAfter = u.authority == MediaStore.AUTHORITY)
            else if (ok && copyNext) { vm.checkCopy(u, text, deleteAfter = u.authority == MediaStore.AUTHORITY); text = "" }
            else if (ok) { vm.lookUri(u, text, deleteAfter = u.authority == MediaStore.AUTHORITY); text = "" }
            else if (u.authority == MediaStore.AUTHORITY) runCatching { ctx.contentResolver.delete(u, null, null) }
        }
        shot = null; scanNext = false; copyNext = false
    }
    val takePhoto = {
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
        try { camera.launch(target) } catch (_: ActivityNotFoundException) { vm.voiceNote = S.noCamera.of(lang) }
    }
    var photoMenu by remember { mutableStateOf(false) }
    // The study home's buttons: the camera and the microphone are started here, where their launchers live.
    LaunchedEffect(vm.studyRequest) {
        when (vm.studyRequest) {
            "scan" -> { scanNext = true; vm.guideCamera(copy = false); takePhoto() }
            "copy" -> { copyNext = true; vm.guideCamera(copy = true); takePhoto() }
            "live" -> goLive()
            "speak" -> vm.speakPractice()
        }
        vm.studyRequest = null
    }
    // Opened from the Quick Settings tile or the launcher shortcut: start listening at once.
    LaunchedEffect(vm.autoListen) { if (vm.autoListen) { vm.autoListen = false; mic() } }
    Surface(color = c.background) {
        Column(Modifier.fillMaxWidth().navigationBarsPadding().imePadding()) {
        // Work with no answer bubble yet (reading a photo, making questions): a thin moving line, so it never looks stuck.
        val last = vm.messages.lastOrNull()
        if (vm.busy && last?.pending != true && last?.streaming != true)
            LinearProgressIndicator(Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 4.dp).clip(RoundedCornerShape(50)))
        if (!vm.live) vm.voiceNote?.let { NoteBar(it, onClose = { vm.voiceNote = null }, action = fixLabel(vm.noteFix, lang),
            onAction = { val f = vm.noteFix; vm.voiceNote = null; when (f) {
                "copy" -> { copyNext = true; takePhoto() }
                "scan" -> { scanNext = true; takePhoto() }
                "mic" -> mic()
                "tts" -> runCatching { ctx.startActivity(Intent("com.android.settings.TTS_SETTINGS").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
                "settings" -> runCatching { ctx.startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.fromParts("package", ctx.packageName, null)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
            } }) }   // live: shown big in LivePanel
        if (vm.pageLines > 0) Row(Modifier.padding(start = 20.dp, top = 6.dp, end = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Rounded.DocumentScanner, null, tint = c.primary, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text("${S.pageSet.of(lang)} · ${vm.pageLines}", style = Caption, color = c.primary, modifier = Modifier.weight(1f))
            TextButton(onClick = { vm.clearPage() }) { Text(S.clearPage.of(lang), style = Caption) }
        }
        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.Bottom) {
            if (vm.live) VoiceWave(vm.level, when (vm.liveState) {
                    "hearing" -> S.liveHearing; "thinking" -> S.liveThinking
                    "speaking" -> S.liveSpeaking; else -> S.liveListening }.of(lang),
                Modifier.weight(1f).heightIn(min = 52.dp), showLabel = false)   // the big LivePanel says it
            else if (vm.listening) VoiceWave(vm.level, S.listening.of(lang), Modifier.weight(1f).heightIn(min = 52.dp))
            else TextField(
                value = text, onValueChange = { text = it; vm.voiceNote = null },
                placeholder = { Text(when { vm.listening -> S.listening.of(lang); vm.hearing -> S.hearing.of(lang); vm.studyMode -> S.studyHint.of(lang); else -> S.hint.of(lang) }) },
                leadingIcon = if (media) ({
                    Box {
                        IconButton(onClick = { photoMenu = true }, enabled = !busy && !vm.listening) {
                            Icon(Icons.Rounded.AddPhotoAlternate, S.photo.of(lang))
                        }
                        DropdownMenu(expanded = photoMenu, onDismissRequest = { photoMenu = false }) {
                            DropdownMenuItem(text = { Text(S.camera.of(lang)) }, leadingIcon = { Icon(Icons.Rounded.PhotoCamera, null) },
                                onClick = { photoMenu = false; takePhoto() })
                            DropdownMenuItem(text = { Text(S.gallery.of(lang)) }, leadingIcon = { Icon(Icons.Rounded.PhotoLibrary, null) },
                                onClick = { photoMenu = false; picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) })
                            DropdownMenuItem(text = { Text(S.scanPage.of(lang)) }, leadingIcon = { Icon(Icons.Rounded.DocumentScanner, null) },
                                onClick = { photoMenu = false; scanNext = true; takePhoto() })
                            DropdownMenuItem(text = { Text(S.checkCopy.of(lang)) }, leadingIcon = { Icon(Icons.Rounded.FactCheck, null) },
                                onClick = { photoMenu = false; copyNext = true; takePhoto() })
                            DropdownMenuItem(text = { Text(S.practiceQ.of(lang)) }, leadingIcon = { Icon(Icons.Rounded.School, null) },
                                onClick = { photoMenu = false; vm.practiceQuestion() })
                            DropdownMenuItem(text = { Text(S.readAloud.of(lang)) }, leadingIcon = { Icon(Icons.Rounded.RecordVoiceOver, null) },
                                onClick = { photoMenu = false; vm.readPractice() })
                        }
                    }
                }) else null,
                modifier = Modifier.weight(1f).heightIn(min = 52.dp),
                shape = RoundedCornerShape(26.dp), maxLines = 5,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                keyboardActions = KeyboardActions(onSend = { send() }),
                colors = TextFieldDefaults.colors(
                    focusedContainerColor = c.surfaceContainerHigh, unfocusedContainerColor = c.surfaceContainerHigh,
                    focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent),
            )
            Spacer(Modifier.width(8.dp))
            if (!vm.live && text.isBlank() && media && !busy && !vm.listening) {
                FilledTonalIconButton(onClick = goLive, modifier = Modifier.size(52.dp)) {
                    Icon(Icons.Rounded.RecordVoiceOver, S.live.of(lang))
                }
                Spacer(Modifier.width(8.dp))
            }
            when {
                vm.live -> FilledIconButton(onClick = { vm.stopLive() }, modifier = Modifier.size(52.dp),
                    colors = IconButtonDefaults.filledIconButtonColors(containerColor = c.error)) {
                    Icon(Icons.Rounded.CallEnd, S.endLive.of(lang))
                }
                vm.listening -> FilledIconButton(onClick = { vm.stopListening() }, modifier = Modifier.size(52.dp),
                    colors = IconButtonDefaults.filledIconButtonColors(containerColor = c.error)) {
                    Icon(Icons.Rounded.Stop, S.stopListening.of(lang))
                }
                busy -> FilledIconButton(onClick = onStop, modifier = Modifier.size(52.dp),
                    colors = IconButtonDefaults.filledIconButtonColors(containerColor = c.secondary)) {
                    Icon(Icons.Rounded.Stop, S.stop.of(lang))
                }
                text.isBlank() && media -> FilledIconButton(onClick = mic, modifier = Modifier.size(52.dp)) {
                    Icon(Icons.Rounded.Mic, S.speak.of(lang))
                }
                else -> FilledIconButton(onClick = send, enabled = text.isNotBlank(), modifier = Modifier.size(52.dp)) {
                    Icon(Icons.AutoMirrored.Rounded.Send, S.send.of(lang))
                }
            }
        }
        }
    }
}

/** A live animation under an answer: the scene JSON played by the offline JS engine (assets/anim). */
@Composable
private fun AnimCard(scene: String) {
    androidx.compose.ui.viewinterop.AndroidView(factory = { ctx ->
        android.webkit.WebView(ctx).apply {
            // fill the fixed box (wrap-content would make the page's 100% height 0)
            layoutParams = android.view.ViewGroup.LayoutParams(android.view.ViewGroup.LayoutParams.MATCH_PARENT, android.view.ViewGroup.LayoutParams.MATCH_PARENT)
            settings.javaScriptEnabled = true
            settings.blockNetworkLoads = true          // the engine is one local file; nothing goes online
            webViewClient = object : android.webkit.WebViewClient() {
                override fun onPageFinished(v: android.webkit.WebView, url: String) {
                    v.evaluateJavascript("play(${org.json.JSONObject.quote(scene)})", null)
                }
            }
            loadUrl("file:///android_asset/anim/engine.html")
        }
    }, modifier = Modifier.padding(top = 8.dp).fillMaxWidth().height(380.dp).clip(RoundedCornerShape(16.dp)))   // the engine fills its box: picture, line, buttons
}

/** While listening: a pill with bars that follow the voice, in place of the text box. */
/** Hands-free voice, full screen: a big circle that breathes with the child's voice, what the app is doing in
 *  large words, what it heard and its answer. The red button below ends it. */
@Composable
private fun LivePanel(vm: ChatViewModel, lang: String) {
    val c = MaterialTheme.colorScheme
    val hi = lang == "hi"
    val state = vm.liveState
    val (icon, tint, label) = when (state) {
        "hearing" -> Triple(Icons.Rounded.Hearing, Color(0xFF00ACC1), S.liveHearing)
        "thinking" -> Triple(Icons.Rounded.Lightbulb, Color(0xFFF9A825), S.liveThinking)
        "speaking" -> Triple(Icons.AutoMirrored.Rounded.VolumeUp, Color(0xFF43A047), S.liveSpeaking)
        else -> Triple(Icons.Rounded.Mic, c.primary, S.liveListening)
    }
    val pulse = rememberInfiniteTransition(label = "live")
    val breathe by pulse.animateFloat(1f, 1.10f, infiniteRepeatable(tween(1100), RepeatMode.Reverse), label = "breathe")
    val voice by androidx.compose.animation.core.animateFloatAsState(vm.level.coerceIn(0f, 1f), label = "voice")
    val scale = if (state == "listening") maxOf(breathe, 1f + 0.35f * voice) else breathe
    val asked = vm.messages.lastOrNull { it.user }?.text
    val answer = vm.messages.lastOrNull()?.takeIf { !it.user }?.text?.takeIf { it.isNotBlank() }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 24.dp, vertical = 16.dp),
        horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(24.dp))
        Box(Modifier.size(220.dp), contentAlignment = Alignment.Center) {
            Box(Modifier.size(190.dp).graphicsLayer { scaleX = scale; scaleY = scale }.clip(CircleShape).background(tint.copy(alpha = 0.14f)))
            Box(Modifier.size(140.dp).clip(CircleShape).background(tint.copy(alpha = 0.26f)))
            Box(Modifier.size(100.dp).clip(CircleShape).background(tint), contentAlignment = Alignment.Center) {
                Icon(icon, null, tint = Color.White, modifier = Modifier.size(50.dp))
            }
        }
        Spacer(Modifier.height(20.dp))
        val title = label.of(lang)
        Text(title, style = MaterialTheme.typography.headlineSmall.fit(title), fontWeight = FontWeight.Bold, textAlign = TextAlign.Center,
            modifier = Modifier.semantics { contentDescription = title })
        if (state == "listening") {
            Spacer(Modifier.height(6.dp))
            Text(if (hi) "हिंदी या English में कुछ भी पूछो" else "Ask anything, in Hindi or English",
                style = MaterialTheme.typography.bodyLarge, color = c.onSurfaceVariant, textAlign = TextAlign.Center)
        }
        vm.voiceNote?.let { note ->
            Spacer(Modifier.height(16.dp))
            Surface(shape = RoundedCornerShape(18.dp), color = c.tertiaryContainer, modifier = Modifier.fillMaxWidth()) {
                Text(note, style = MaterialTheme.typography.titleMedium, color = c.onTertiaryContainer, textAlign = TextAlign.Center,
                    modifier = Modifier.padding(16.dp))
            }
        }
        if (asked != null) {
            Spacer(Modifier.height(20.dp))
            Surface(shape = RoundedCornerShape(20.dp), color = c.surfaceContainerHigh, modifier = Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp)) {
                    Text(if (hi) "तुमने पूछा" else "You asked", style = Caption, color = c.onSurfaceVariant)
                    Text(asked, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                    if (answer != null) {
                        Spacer(Modifier.height(10.dp))
                        Text(answer, style = MaterialTheme.typography.bodyLarge, maxLines = 10, overflow = TextOverflow.Ellipsis)
                    }
                }
            }
        }
        Spacer(Modifier.height(20.dp))
        Text(if (hi) "बंद करने के लिए नीचे लाल बटन दबाओ" else "Tap the red button below to stop",
            style = Caption, color = c.onSurfaceVariant, textAlign = TextAlign.Center)
    }
}

@Composable
private fun VoiceWave(level: Float, label: String, modifier: Modifier, showLabel: Boolean = true) {
    val c = MaterialTheme.colorScheme
    val hist = remember { mutableStateListOf<Float>() }
    LaunchedEffect(level) { hist.add(level); while (hist.size > 24) hist.removeAt(0) }
    Row(modifier.clip(RoundedCornerShape(26.dp)).background(c.surfaceContainerHigh).padding(horizontal = 16.dp)
        .semantics { contentDescription = label }, verticalAlignment = Alignment.CenterVertically) {
        Row(Modifier.height(32.dp).weight(1f), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(3.dp)) {
            for (v in hist) Box(Modifier.width(4.dp).fillMaxHeight(0.15f + 0.85f * v).clip(RoundedCornerShape(2.dp)).background(c.primary))
        }
        if (showLabel) {
            Spacer(Modifier.width(10.dp))
            Text(label, style = Caption, color = c.onSurfaceVariant, maxLines = 2, modifier = Modifier.widthIn(max = 150.dp))
        }
    }
}

// ------------------------------------------------------------------ about
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun About(vm: ChatViewModel, onDismiss: () -> Unit) {
    val ready = vm.load as? ChatViewModel.Load.Ready
    val hi = vm.lang == "hi"
    val speed = vm.messages.mapNotNull { it.answer?.stats?.tokPerSec }.lastOrNull()
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true), containerColor = MaterialTheme.colorScheme.surfaceContainerLowest) {
        Column(Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 24.dp).padding(bottom = 32.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Logo(48); Spacer(Modifier.width(14.dp))
                Column {
                    Text("AnuLM-Omni-400M", style = MaterialTheme.typography.titleLarge)
                    Text(if (hi) "भारत के लिए, खुला, फ़ोन पर चलने वाला · v${BuildConfig.VERSION_NAME}"
                         else "India-first, open, on-device · v${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Spacer(Modifier.height(20.dp))
            Fact(Icons.Rounded.Memory, if (hi) "इसी फ़ोन के CPU पर चलता है" else "Runs on this phone's CPU",
                (if (hi) "ExecuTorch + XNNPACK · 4-बिट विशेषज्ञ, बाकी 8-बिट" else "ExecuTorch + XNNPACK · 4-bit experts, 8-bit elsewhere") +
                (ready?.let { if (hi) " · ${it.mb} MB, %.1f s में लोड".format(it.loadMs / 1000.0) else " · ${it.mb} MB, loaded in %.1f s".format(it.loadMs / 1000.0) } ?: "") +
                (speed?.let { if (hi) " · आख़िरी जवाब %.1f टोकन/सेकंड".format(it) else " · last answer %.1f tokens/s".format(it) } ?: ""))
            ready?.let {
                Fact(Icons.Rounded.SdStorage, if (hi) "फ़ोन में जगह" else "Space on this phone",
                    if (hi) "मॉडल ${it.mb} MB लेता है (स्टोर से इंस्टॉल पर पैक और खुली कॉपी मिलाकर करीब दोगुना)"
                    else "The model takes ${it.mb} MB (about twice that after a store install: the pack and the unpacked copy)")
            }
            Fact(Icons.Rounded.WifiOff, if (hi) "आपकी बातें फ़ोन पर ही" else "Your words stay on the phone",
                if (hi) "इंटरनेट सिर्फ़ एक बार मॉडल डाउनलोड के लिए लगता है। आपकी लिखी कोई बात फ़ोन से बाहर नहीं जाती, और पुरानी चैट सिर्फ़ इसी फ़ोन पर रहती हैं।"
                else "The internet is used only for the one-time model download. Nothing you type leaves the phone, and past chats stay only on this phone.")
            Fact(Icons.Rounded.VerifiedUser, if (hi) "जाँचा हुआ ज्ञान पैक" else "Checked knowledge pack",
                if (hi) "अंग्रेज़ी और हिंदी में हाथ से लिखे ${ready?.passages ?: 0} पैराग्राफ़। सुरक्षा के विषय (PIN/OTP, आपातकाल, प्राथमिक उपचार) जाँचा हुआ पाठ दिखाते हैं; बाकी उत्तर अपना स्रोत दिखाते हैं।"
                else "${ready?.passages ?: 0} hand-written passages in English and Hindi. Safety topics (PIN/OTP, emergencies, first aid) show checked text; other answers show their source.")
            Fact(Icons.Rounded.WarningAmber, if (hi) "सीमाएँ" else "Limits",
                if (hi) "ज्ञान पैक से बाहर के उत्तर एक छोटे मॉडल से आते हैं और गलत हो सकते हैं। इलाज, कानून या पैसे के फ़ैसलों के लिए नहीं।"
                else "Answers outside the pack come from a small model and can be wrong. Not for medical, legal or financial decisions.")
            Spacer(Modifier.height(16.dp))
            OutlinedButton(onClick = { vm.runSelfTest() }, enabled = !vm.busy && ready != null, modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.Checklist, null); Spacer(Modifier.width(8.dp))
                Text(if (hi) "फ़ोन पर सेल्फ़-टेस्ट चलाएँ" else "Run on-device self-test")
            }
            vm.selfTest?.let {
                Spacer(Modifier.height(12.dp))
                Text(it, style = MaterialTheme.typography.bodySmall,
                    color = if (it.startsWith("All")) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.onSurface)
            }
        }
    }
}

// ------------------------------------------------------------------ past chats
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun History(vm: ChatViewModel, lang: String, onDismiss: () -> Unit) {
    var confirm by remember { mutableStateOf(false) }
    val fmt = remember(lang) { java.text.DateFormat.getDateTimeInstance(java.text.DateFormat.MEDIUM, java.text.DateFormat.SHORT,
        if (lang == "hi") java.util.Locale.forLanguageTag("hi-IN") else java.util.Locale.getDefault()) }
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true), containerColor = MaterialTheme.colorScheme.surfaceContainerLowest) {
        Column(Modifier.padding(horizontal = 16.dp).padding(bottom = 24.dp)) {
            Text(S.history.of(lang), style = MaterialTheme.typography.titleLarge, modifier = Modifier.padding(horizontal = 8.dp))
            Spacer(Modifier.height(8.dp))
            if (vm.chats.isEmpty()) Text(S.noHistory.of(lang), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(8.dp))
            LazyColumn(Modifier.heightIn(max = 480.dp)) {
                items(vm.chats, key = { it.id }) { ch ->
                    Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).clip(RoundedCornerShape(14.dp))
                        .clickable { vm.openChat(ch.id); onDismiss() }.padding(horizontal = 8.dp),
                        verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Rounded.ChatBubbleOutline, null, Modifier.size(20.dp), tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f).padding(vertical = 8.dp)) {
                            Text(ch.title, style = MaterialTheme.typography.bodyLarge, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Text(fmt.format(java.util.Date(ch.updated)), style = Caption, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        IconButton(onClick = { vm.deleteChat(ch.id) }) {
                            Icon(Icons.Rounded.DeleteOutline, S.delete.of(lang) + ": " + ch.title, tint = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
            if (vm.chats.isNotEmpty()) {
                Spacer(Modifier.height(8.dp))
                TextButton(onClick = { confirm = true }, colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)) {
                    Icon(Icons.Rounded.DeleteSweep, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp)); Text(S.deleteAll.of(lang))
                }
            }
        }
    }
    if (confirm) AlertDialog(onDismissRequest = { confirm = false },
        text = { Text(S.deleteAllQ.of(lang)) },
        confirmButton = { TextButton(onClick = { vm.deleteAllChats(); confirm = false; onDismiss() }) { Text(S.delete.of(lang)) } },
        dismissButton = { TextButton(onClick = { confirm = false }) { Text(S.cancel.of(lang)) } })
}

@Composable
private fun Fact(icon: ImageVector, title: String, body: String) {
    Row(Modifier.padding(vertical = 8.dp)) {
        Icon(icon, null, Modifier.size(22.dp).padding(top = 2.dp), tint = MaterialTheme.colorScheme.primary)
        Spacer(Modifier.width(14.dp))
        Column {
            Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            Text(body, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

// ------------------------------------------------------------------ agent settings
/** The person's rules for the agent: a template, each tool Allow / Ask / Off, and the most steps. */
@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
private fun AgentSettings(p: AgentPrefs, lang: String, onDismiss: () -> Unit, onTutorial: () -> Unit) {
    val c = MaterialTheme.colorScheme
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true), containerColor = c.surfaceContainerLowest) {
        Column(Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 20.dp).padding(bottom = 32.dp)) {
            Text(S.agentSettings.of(lang), style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.height(4.dp))
            Text(S.agentIntro.of(lang), style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant)
            Spacer(Modifier.height(10.dp))
            Pill(Icons.Rounded.Lock, S.dataOnPhone.of(lang))
            Spacer(Modifier.height(16.dp))
            Row(Modifier.fillMaxWidth().selectableGroup(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                for ((key, title, sub) in listOf(Triple("assistant", S.tplAssistant, S.tplAssistantSub), Triple("tutor", S.tplTutor, S.tplTutorSub))) {
                    val on = p.template == key
                    Column(Modifier.weight(1f).heightIn(min = 72.dp).clip(RoundedCornerShape(16.dp))
                        .background(if (on) c.primaryContainer else c.surfaceContainerHigh)
                        .selectable(on, role = Role.RadioButton) { p.apply(key) }.padding(12.dp)) {
                        Text(title.of(lang), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold,
                            color = if (on) c.onPrimaryContainer else c.onSurface)
                        Text(sub.of(lang), style = Caption, color = if (on) c.onPrimaryContainer else c.onSurfaceVariant)
                    }
                }
            }
            Spacer(Modifier.height(16.dp))
            Text(S.modesHelp.of(lang), style = MaterialTheme.typography.bodySmall, color = c.onSurfaceVariant)
            Spacer(Modifier.height(8.dp))
            for (tool in AgentPrefs.TOOLS) {
                Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(toolIcon(tool), null, Modifier.size(20.dp), tint = c.primary)
                    Spacer(Modifier.width(10.dp))
                    Text(TOOL_NAMES.getValue(tool).of(lang), style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                }
                ModeSwitch(p.mode(tool), lang, TOOL_NAMES.getValue(tool).of(lang)) { p.set(tool, it) }
                Spacer(Modifier.height(6.dp))
            }
            Spacer(Modifier.height(12.dp))
            Text(S.maxSteps.of(lang), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = { p.maxSteps = p.maxSteps - 1 }, enabled = p.maxSteps > 1) { Icon(Icons.Rounded.Remove, S.fewer.of(lang)) }
                Text("${p.maxSteps}", style = MaterialTheme.typography.titleLarge, modifier = Modifier.widthIn(min = 32.dp), textAlign = TextAlign.Center)
                IconButton(onClick = { p.maxSteps = p.maxSteps + 1 }, enabled = p.maxSteps < AgentPrefs.MAX_LIMIT) { Icon(Icons.Rounded.Add, S.moreSteps.of(lang)) }
            }
            Spacer(Modifier.height(12.dp))
            OutlinedButton(onClick = onTutorial, modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.School, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp)); Text(S.tutorial.of(lang))
            }
        }
    }
}

/** Allow / Ask / Off as one joined pill, each part a radio button for TalkBack. */
@Composable
private fun ModeSwitch(mode: AgentPrefs.Mode, lang: String, name: String, onPick: (AgentPrefs.Mode) -> Unit) {
    val c = MaterialTheme.colorScheme
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(50)).background(c.surfaceContainerHigh).selectableGroup()) {
        for ((m, label) in listOf(AgentPrefs.Mode.ALLOW to S.allow, AgentPrefs.Mode.ASK to S.askFirst, AgentPrefs.Mode.OFF to S.off)) {
            val on = mode == m
            Box(Modifier.weight(1f).heightIn(min = 48.dp).clip(RoundedCornerShape(50))
                .background(if (on) (if (m == AgentPrefs.Mode.OFF) c.errorContainer else c.primary) else Color.Transparent)
                .selectable(on, role = Role.RadioButton) { onPick(m) }
                .semantics { contentDescription = "$name: ${label.of(lang)}" }, contentAlignment = Alignment.Center) {
                Text(label.of(lang), style = MaterialTheme.typography.labelLarge,
                    color = if (on) (if (m == AgentPrefs.Mode.OFF) c.onErrorContainer else c.onPrimary) else c.onSurfaceVariant)
            }
        }
    }
}

// ------------------------------------------------------------------ Class 6 demos
private val SUBJECT_ICON = mapOf("maths" to "➗", "science" to "🔬", "english" to "🔤", "hindi" to "अ", "social" to "🌏")

/** The subject list: one card per demo pack; picking one opens its demo in a new chat. */
@Composable
private fun DemoList(vm: ChatViewModel, lang: String, onPick: () -> Unit = {}) {
    val c = MaterialTheme.colorScheme
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        for (p in vm.demos) Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).clip(RoundedCornerShape(16.dp))
            .border(1.dp, c.outlineVariant, RoundedCornerShape(16.dp)).clickable { onPick(); vm.openDemo(p.id) }
            .padding(horizontal = 14.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(38.dp).clip(CircleShape).background(c.primaryContainer), contentAlignment = Alignment.Center) {
                Text(SUBJECT_ICON[p.subject] ?: "📘", style = MaterialTheme.typography.titleMedium)
            }
            Spacer(Modifier.width(12.dp))
            Column(Modifier.weight(1f)) {
                Text(p.titleIn(lang), style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                Text(p.demo?.optJSONObject("intro")?.optString(lang).orEmpty(), style = MaterialTheme.typography.bodySmall,
                    color = c.onSurfaceVariant, maxLines = 2, overflow = TextOverflow.Ellipsis)
            }
            vm.progress.version.collectAsState().value
            val sp = vm.progress.subject(p.id)
            if (sp.stars > 0) Text("⭐ ${sp.stars}", style = Caption, modifier = Modifier.padding(horizontal = 6.dp))
            Icon(Icons.AutoMirrored.Rounded.ArrowForward, null, Modifier.size(16.dp), tint = c.primary)
        }
    }
}

@Composable
private fun DemoPicker(vm: ChatViewModel, lang: String, onClose: () -> Unit) {
    AlertDialog(onDismissRequest = onClose,
        title = { Text(S.demos.of(lang)) },
        text = { Column(Modifier.verticalScroll(rememberScrollState())) {
            Text(S.demosSub.of(lang), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(12.dp))
            DemoList(vm, lang, onPick = onClose)
        } },
        confirmButton = { TextButton(onClick = onClose) { Text(S.close.of(lang)) } })
}

/** Above the input while a demo is open: its four examples and its sample questions. */
@Composable
private fun DemoBar(vm: ChatViewModel, lang: String, onLearn: (String) -> Unit = {}, onPractice: (String) -> Unit = {}) {
    val p = vm.demo ?: return
    if (vm.lesson != null || vm.practiceSet != null) return
    val c = MaterialTheme.colorScheme
    val idle = !vm.busy && !vm.live
    Surface(color = c.surfaceContainerLow) {
        Column(Modifier.fillMaxWidth().padding(top = 6.dp, bottom = 2.dp)) {
            Row(Modifier.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("${SUBJECT_ICON[p.subject] ?: "📘"}  ${p.titleIn(lang)} · ${S.demo.of(lang)}", style = MaterialTheme.typography.labelLarge,
                    color = c.primary, modifier = Modifier.weight(1f))
                IconButton(onClick = { vm.closeDemo() }, Modifier.size(32.dp)) { Icon(Icons.Rounded.Close, S.closeDemo.of(lang), Modifier.size(18.dp)) }
            }
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                AssistChip(onClick = { onLearn(p.id) }, enabled = idle, label = { Text(LS.learn.of(lang)) },
                    leadingIcon = { Icon(Icons.Rounded.AutoStories, null, Modifier.size(18.dp)) })
                AssistChip(onClick = { onPractice(p.id) }, enabled = idle, label = { Text(LS.practice.of(lang)) },
                    leadingIcon = { Icon(Icons.Rounded.EditNote, null, Modifier.size(18.dp)) })
                if (p.demo?.optJSONObject("answer_sheet")?.has(lang) == true)
                    AssistChip(onClick = { vm.openSheet(p.id, lang) }, enabled = idle, label = { Text(LS.checkAnswers.of(lang)) },
                        leadingIcon = { Icon(Icons.Rounded.Grading, null, Modifier.size(18.dp)) })
                AssistChip(onClick = { vm.demoPage() }, enabled = idle, label = { Text(S.scanPage.of(lang)) },
                    leadingIcon = { Icon(Icons.Rounded.DocumentScanner, null, Modifier.size(18.dp)) })
                AssistChip(onClick = { vm.demoCopy() }, enabled = idle, label = { Text(S.checkCopy.of(lang)) },
                    leadingIcon = { Icon(Icons.Rounded.FactCheck, null, Modifier.size(18.dp)) })
                AssistChip(onClick = { vm.demoVoice() }, enabled = idle, label = { Text(S.demoVoice.of(lang)) },
                    leadingIcon = { Icon(Icons.Rounded.RecordVoiceOver, null, Modifier.size(18.dp)) })
            }
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (q in vm.demoQuestions()) SuggestionChip(onClick = { vm.ask(q) }, enabled = idle,
                    label = { Text(q, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.widthIn(max = 260.dp)) })
            }
        }
    }
}
