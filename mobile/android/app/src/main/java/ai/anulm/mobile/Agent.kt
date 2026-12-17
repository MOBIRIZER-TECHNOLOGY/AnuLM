package ai.anulm.mobile

/**
 * The phone agent's planner: a message -> a list of steps (a tool call, an answer, or "can't do that
 * offline"). A port of mobile/agent/agent.py, the reference: the unit test (AgentTest) and the
 * on-device check (DevTools.runAgent) replay its golden plans, assets/agent_golden.jsonl.
 *
 * Nothing here acts. Tools.kt runs a step; anything that reaches another person or changes the
 * phone's schedule (call, SMS, alarm, timer, reminder) opens Android's own screen for the person to
 * finish, so the model can never place a call or send a message by itself.
 *
 * A step's tool comes from, in order: explicit rules; a safety card (a question the knowledge pack
 * answers with checked text is answered, never acted on); exact arithmetic; the model's intent label
 * (one of its 60 trained MASSIVE labels, written by constrained decoding). Arguments (times, numbers,
 * message text) always come from rules: the model was never trained to write them.
 */
class Agent(private val intent: (String) -> String,
            private val kbMode: ((String) -> String)? = null,
            private val calc: ((String) -> String?)? = null,
            /** A model trained to write tool calls: used instead of the intent label (ToolCall.kt). */
            private val toolCall: ((String) -> Pair<String, Map<String, String>>?)? = null,
            /** A model trained on multi-step traces: decode(question, message, results) -> its next answer
             *  (MultiStep.kt). With it, [plan] may show the loop's plan instead of the rules' split. */
            private val multiStep: ((String, String, List<String>) -> String)? = null) {

    /** A clock time (h, m, day offset), or [inSec] seconds from now ("in two hours"). */
    data class Time(val h: Int? = null, val m: Int = 0, val day: Int = 0, val inSec: Int? = null)

    data class Step(
        val kind: String,                       // tool | answer | unsupported
        val q: String,
        val why: String,                        // rule | model | calculator | safety card
        val tool: String? = null,
        val args: Map<String, Any?> = emptyMap(),
        val label: String? = null,
        val missing: List<String> = emptyList(),
        val uses: Int? = null,                  // takes the result of step [uses] ("add it to my notes")
    )

    companion object {
        val TOOLS: Map<String, List<String>> = linkedMapOf(
            "set_alarm" to listOf("time"), "set_timer" to listOf("seconds"), "set_reminder" to listOf("text", "when"),
            "call" to listOf("number"), "send_sms" to listOf("number", "text"),
            "send_email" to listOf("to", "subject", "text"), "flashlight" to listOf("on"),
            "volume" to listOf("direction"), "datetime" to emptyList(), "calculator" to listOf("expr"),
            "add_note" to listOf("text"), "show_notes" to emptyList(),
            "save_contact" to listOf("name", "number"), "search_chats" to emptyList())

        /** The 60 labels the model learned (MASSIVE, via omni_data.py), in training order. */
        val LABELS = listOf("alarm_query", "alarm_remove", "alarm_set", "audio_volume_down", "audio_volume_mute",
            "audio_volume_other", "audio_volume_up", "calendar_query", "calendar_remove", "calendar_set",
            "cooking_query", "cooking_recipe", "datetime_convert", "datetime_query", "email_addcontact",
            "email_query", "email_querycontact", "email_sendemail", "general_greet", "general_joke",
            "general_quirky", "iot_cleaning", "iot_coffee", "iot_hue_lightchange", "iot_hue_lightdim",
            "iot_hue_lightoff", "iot_hue_lighton", "iot_hue_lightup", "iot_wemo_off", "iot_wemo_on",
            "lists_createoradd", "lists_query", "lists_remove", "music_dislikeness", "music_likeness",
            "music_query", "music_settings", "news_query", "play_audiobook", "play_game", "play_music",
            "play_podcasts", "play_radio", "qa_currency", "qa_definition", "qa_factoid", "qa_maths", "qa_stock",
            "recommendation_events", "recommendation_locations", "recommendation_movies", "social_post",
            "social_query", "takeaway_order", "takeaway_query", "transport_query", "transport_taxi",
            "transport_ticket", "transport_traffic", "weather_query")
        const val INTENT_PROMPT = "प्रश्न: यह किस काम का आदेश है? {m}\nउत्तर:"

        private val LABEL_TOOL = mapOf(
            "alarm_set" to "set_alarm", "alarm_query" to "set_alarm", "calendar_set" to "set_reminder",
            "datetime_query" to "datetime", "qa_maths" to "calculator", "lists_createoradd" to "add_note",
            "lists_query" to "show_notes", "audio_volume_up" to "volume", "audio_volume_down" to "volume",
            "audio_volume_mute" to "volume", "audio_volume_other" to "volume", "iot_hue_lighton" to "flashlight",
            "iot_hue_lightoff" to "flashlight", "iot_hue_lightup" to "flashlight", "iot_hue_lightdim" to "flashlight",
            "iot_hue_lightchange" to "flashlight", "iot_wemo_on" to "flashlight", "iot_wemo_off" to "flashlight",
            "email_sendemail" to "send_sms", "social_post" to "send_sms", "email_querycontact" to "call",
            "email_addcontact" to "call")
        /** A label for something needing the internet or another app counts only when the message
         *  names that thing ("Why is the sky blue?" gets weather_query); see agent.py OFFLINE_NO. */
        private val OFFLINE_NO = listOf(
            // Short English words are whole words: "rain" is not in "drains", "bus" not in "business". agent.py OFFLINE_NO.
            "weather_" to """weather|\brain(s|y|ing|ed)?\b|forecast|temperature|humid|मौसम|बारिश|तापमान""",
            "play_" to """\bplay\b|music|song|radio|podcast|audiobook|गाना|गाने|रेडियो|बजाओ|चलाओ""",
            "music_" to "music|song|गाना|गाने",
            "takeaway_" to """\border(s|ed|ing)?\b|deliver|pizza|\bfood\b|swiggy|zomato|ऑर्डर|मंगा""",
            "transport_" to """taxi|\bcabs?\b|\buber\b|\bola\b|ticket|\bbook(ing|ed)?\b|\btrains?\b|\bbus(es)?\b|flight|traffic|टैक्सी|टिकट|बुक|ट्रेन|बस""",
            "iot_coffee" to "coffee|कॉफी", "iot_cleaning" to "vacuum|clean|सफाई",
            "social_" to """facebook|twitter|instagram|whatsapp|\bpost(s|ed|ing)?\b""", "email_query" to "e-?mail|inbox|ईमेल",
            "news_" to "news|headline|खबर|समाचार", "qa_stock" to """\bstocks?\b|share price|sensex|nifty|शेयर""",
        ).map { it.first to Regex(it.second) }
        /** The model's "unsupported" stands only when the message names something needing the internet or
         *  another app; "where is New Zealand on a map" or a bare name is a question. See agent.py ONLINE. */
        private val ONLINE = Regex(OFFLINE_NO.joinToString("|") { it.second.pattern } +
            """|wi-?fi|bluetooth|camera|selfie|youtube|navigat|directions?\s+to|\bgps\b|recharge|\bpay\b|upi|thermostat|pandora|spotify|gaana|saavn|audible|netflix|prime video|hotstar|zomato|swiggy|amazon|flipkart|\bac\b|\btv\b|लाइट|कैमरा|रिचार्ज""")
        /** Writing the model can do offline: a poem, a story, a joke, a letter or an application. agent.py WRITING. */
        private val WRITING = rx("""\b(write|draft|compose|tell me|recite|poem|poetry|story|stories|joke|jokes|essay|letter|application|speech|shayari|kavita|kahani|chutkula|nibandh|likho|likh do|sunao|suna do|bolo)\b|कविता|कहानी|चुटकुला|चुटकुले|शायरी|निबंध|पत्र|आवेदन|भाषण|लिखो|लिख दो|सुनाओ|सुना दो""")
        /** The torch is the only light the phone has: a smart-home label counts as the torch only when the message
         *  names a light. agent.py LIGHT. */
        private val LIGHT = rx("""\b(light|lights|lamp|torch|flashlight|flash light|bulb|batti)\b|लाइट|बत्ती|बल्ब|टॉर्च|फ्लैशलाइट|रोशनी""")

        /** The model's own "unsupported" stands for a command ("delete my dinner tomorrow"), not for a question or a
         *  bare word, unless it names something online ("pandora"); never when the knowledge pack answers the message
         *  (read or card) or the message asks for writing the model can do. agent.py model_unsupported_stands(). */
        fun modelUnsupportedStands(q: String, kbMode: String?): Boolean {
            val f = fold(q)
            if (ONLINE.containsMatchIn(f)) return true
            if (kbMode == "read" || kbMode == "card" || WRITING.containsMatchIn(f)) return false
            return !(ASKS.containsMatchIn(f) || f.trim().split(Regex("""\s+""")).size == 1)
        }

        /** A call or message about an OTP, PIN, password, CVV or KYC is answered (safety card), never dialled or drafted. */
        private val SENSITIVE = Regex("""\b(otp|pin|password|passcode|cvv|kyc)\b|ओटीपी|पिन|पासवर्ड|केवाईसी""")
        private val ALWAYS_ASKED = setOf("datetime", "calculator", "show_notes", "search_chats")
        /** "… se call aaya tha": something that happened, never acted on. */
        val REPORTED = rx("""\b(aaya|aayi|aaye|aya|ayi)\b|\b(got|received|had)\s+(a|an|the)\s+(missed\s+)?(call|message|text|sms|mail|email)\b|आया|आई|आए""")

        val HELPLINES = linkedMapOf("police" to "112", "पुलिस" to "112", "ambulance" to "108", "एम्बुलेंस" to "108",
            "एंबुलेंस" to "108", "fire" to "101", "दमकल" to "101", "cyber" to "1930", "साइबर" to "1930",
            "women" to "181", "महिला" to "181", "child" to "1098", "emergency" to "112", "आपातकाल" to "112")

        private const val NUM = """(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}"""
        private const val LEAD = """^\s*(?:(?:please|pls|hey anulm|anulm|can you|could you|will you)[\s,]+)*"""
        private const val TOLL = """1800[\s-]?\d{3}[\s-]?\d{4}"""     // toll-free helplines
        private val WORD_NUM = linkedMapOf("one" to 1.0, "two" to 2.0, "three" to 3.0, "four" to 4.0, "five" to 5.0,
            "six" to 6.0, "seven" to 7.0, "eight" to 8.0, "nine" to 9.0, "ten" to 10.0, "eleven" to 11.0, "twelve" to 12.0,
            "fifteen" to 15.0, "twenty" to 20.0, "thirty" to 30.0, "half" to 0.5, "एक" to 1.0, "दो" to 2.0, "तीन" to 3.0,
            "चार" to 4.0, "पांच" to 5.0, "पाँच" to 5.0, "छह" to 6.0, "सात" to 7.0, "आठ" to 8.0, "नौ" to 9.0, "दस" to 10.0,
            "आधा" to 0.5)

        private fun rx(p: String) = Regex(p)
        private fun rxi(p: String) = Regex(p, RegexOption.IGNORE_CASE)

        private val RULES = listOf(
            // A search of the notes first: "find my note about the timer" is not a timer (NotesSearch.kt).
            "show_notes" to NotesSearch.FIND,
            // Memory (Memory.kt): a name and number to keep, a search of past chats, a fact to keep ("remember that").
            "save_contact" to Memory.SAVE_CONTACT,
            "search_chats" to Memory.CHATS,
            "add_note" to Memory.REMEMBER,
            "set_timer" to rx("""\btimers?\b|टाइमर|\bcount\s*down\b|काउंटडाउन|उल्टी\s*गिनती|\bulti\s+ginti\b"""),
            "set_alarm" to rx("""\balarm\b|wake me|अलार्म|उठा\s*(देना|दो)|जगा\s*(देना|दो)|\b(utha|jaga)\s*(dena|do)\b"""),
            "set_reminder" to rx("""\bremind(ing)?\b|reminder|याद\s*दिला|\byaad\s*dila"""),
            "send_email" to rx("""$LEAD(tell\s+(my\s+)?\S+\s+(by|via|over|in\s+an?)\s+(e-?mail|mail)\b)|$LEAD((send|write|draft|compose)\s+(an?\s+|the\s+)?([\w-]+\s+){0,3}?(e-?mail|mail)(?!\s*(address|id)\b)|e-?mail)\b|(ईमेल|मेल)\s*(भेजो|भेजें|लिखो|लिखें|करो|करें|कर दो|भेज दो)|(ईमेल|मेल)\s*(में|का\s*(जवाब|उत्तर))\s*(कहें|कहो|कह दो|लिखें|लिखो|लिख दो|बताएं|बताएँ|बताओ|दें|दो|दे दो|भेजें|भेजो)|\b(e-?mail|mail)\s+(bhejo|bhej do|karo|kar do|likho|likh do)\b"""),
            // English call/SMS rules match a command only, verb first: "someone on a call is asking…" is not one.
            "send_sms" to rx("""$LEAD(tell\s+(my\s+)?\S+\s+(by|via|over|on|in\s+an?)\s+(sms|text|message|msg)\b)|$LEAD(send\s+(an?\s+)?(text|sms|message|msg)|text|sms|message|msg)\b.*($NUM)|$LEAD(send\s+(an?\s+)?(text|sms|message|msg)\s+to)\b|$NUM.*(मैसेज|संदेश|एसएमएस)\s*(भेजो|भेजें|भेज दो|करो|करें)|\b(msg|message|sms)\s+(bhejo|bhej do|karo|kar do)\b"""),
            "call" to rx("""$LEAD(call|dial)\s+($NUM|$TOLL|the\s+\w+|(?!(?:me|is|was|from|and|it|back|log|history|center|centre)\b)\w+)|$LEAD(phone|ring)\s+($NUM|the\s+(police|ambulance|fire)|(?!(?:a|an|the|is|was|me|it|number|numbers|battery|charger|charging|screen|settings|not|ka|ki|ke|se|pe|par)\b)(my\s+)?[a-z]+(\s+[a-z]+)?\s*(now|please|quickly|right now|abhi|na)?\s*$)|(कॉल|फोन)\s*(करो|करें|लगाओ|लगा दो|मिलाओ)|\b(call|phone|fon)\s+(karo|kar do|lagao|laga do|milao|mila do)\b"""),
            "add_note" to rx("""\b(make|take|write|save)\s+(it\s+)?(as\s+)?(a\s+)?note\b|\b(put|add)\b.*\b(on|to)\s+(my\s+|the\s+)?(shopping\s+)?(list|notes)\b(?!\s+app)|\bnote\s*(down|:)|नोट\s*(करो|कर लो|बनाओ|लिखो)|लिख\s*लो|\blist\s+(mein|me)\b.*\b(add|daal|dal|likh)|\bnote\s+(karo|kar lo|kar do)\b|\blikh\s+lo\b|\b(create|make|start)\s+(me\s+)?(a\s+)?(new\s+)?(shopping\s+|grocery\s+|to-?do\s+)?list\b|(नई\s+)?(लिस्ट|सूची)\s*(बनाओ|बना दो)|\blist\s+bana|(लिस्ट|सूची)\s*में\s+(?:\S.*\s)?(जोडो|डालो|लिखो|जोड दो|डाल दो)\s*$"""),
            "show_notes" to rx("""\b(show|read|recite|what('s| is) on)\b.*\b(notes?|list)\b|(नोट्स|लिस्ट|सूची)\s*(दिखाओ|बताओ|पढ़ो)|\b(notes?|list)\s+(dikhao|batao|padho)\b"""),
            "flashlight" to rx("""\b(torch|flashlight|flash light)\b|टॉर्च|फ्लैशलाइट"""),
            "volume" to rx("""\b(volume|mute|unmute)\b|आवाज|वॉल्यूम|म्यूट|\bawaa?z\b"""),
            "datetime" to rx("""what time is it|what('s| is) the time|(today'?s|what('s| is) the) date|(what|which) day is (it|today)|कितने बजे|कौन सा दिन|क्या तारीख|आज की तारीख|समय क्या|kitne\s+baje|\btime\s+kya\s+(hua|hai)|\baaj\s+(ki|kya)\s+date|kaun\s+sa\s+din|\bis it (morning|afternoon|evening|night|noon|midnight)( yet)?\b|\bcurrent (local )?time\b|\btime ?zone\b|वर्तमान\s*(स्थानीय\s*)?समय|समय\s*क्षेत्र"""),
        )
        private val QUESTION = rx("""\?|\bwhat should|\bhow (do|can|should)|\bis it safe|\bshould i\b|क्या करें|क्या करूँ|कैसे|चाहिए""")
        private val ASKS = rx("""^\s*(what|why|how|who|whom|when|where|which|is|are|can|could|does|do|should|will|would)\b|\?|क्यों|कैसे|कौन|कब|कहाँ|कहां|क्या""")
        val SPLIT_COMMA = rxi("""\s*,\s*(?:and then|and|then|also|और फिर|और|फिर|aur phir|aur|phir)?\s*|(?<!hundred)(?<!thousand)(?<!lakh)\s+(?:and after that|and then|and also|after that|then|and|also""" +
                              """|और उसके बाद|उसके बाद|और फिर|और|फिर|तथा|aur uske baad|uske baad|aur phir|aur fir|aur|phir)\s+""")
        val SPLIT = rxi("""(?<!hundred)(?<!thousand)(?<!lakh)\s+(?:and after that|and then|and also|after that|then|and|also""" +
                        """|और उसके बाद|उसके बाद|और फिर|और|फिर|तथा|aur uske baad|uske baad|aur phir|aur fir|aur|phir)\s+""")
        // A part that copies an earlier result: "it", "the answer", Hinglish "answer"/"result"/"isko", Hindi
        // जवाब/नतीजा/इसे; "that"/"this" only as the thing sent ("text that to Rohan", "note this down"), not in
        // "save a note that …"; not "make it"/"turn it". agent.py REFER.
        private val REFER = rxi("""(?<!\bmake )(?<!\bturn )(?<!\bkeep )\bit\b|\b(?:the result|the answer|answer|result|isko|isse|usko)\b""" +
                                """|\b(?:that|this)\b(?=\s+(?:to|down|in|on)\b|\s*[.!]?\s*$)""" +
                                """|इसे|उसे|इसका|उसका|यह|वह|नतीजा|जवाब""")
        // A condition the phone cannot wait for: "if …", "अगर … तो", "agar … to" (agent.py conditional).
        private val COND_HI = rxi("""(?:^|\s)(?:अगर|यदि|जब)\s|\b(?:agar|yadi|jab)\b|(?:ूँ|ूं)\s+तो(?=[\s,]|$)|\b\w+(?:un|oon)\s+(?:to|toh)\b|^\s*(?:when|once|as soon as)\s+(?:i|we|you|he|she|they|it)\b""")
        private val COND_EN = rxi("""\bif\b""")
        private val NOT_COND = rxi("""\b(?:check|checking|see|ask|asking|asks|know|wonder|confirm|sure|even|as|what|him|her|them|me|us|out|tell|whether)\s*$""")
        // A part that asks in its own words: ASKS without a bare "?" ("… and 2 pens?" is a fragment), and the
        // Hinglish question words ASKS lacks; asking someone else ("unse poocho …") is no question for the phone.
        private val ASKS_WORDS = rx("""^\s*(what|why|how|who|whom|when|where|which|is|are|can|could|does|do|should|will|would)\b|क्यों|कैसे|कौन|कब|कहाँ|कहां|क्या""")
        private val ASKS_HINGLISH = rxi("""\b(kya|kaise|kaun|kab|kahan|kahaan|kyon|kyun|kitna|kitni|kitne)\b""")
        // Today's or tomorrow's weather needs the internet: such a part is unsupported. agent.py weather_now.
        private val WEATHER_NOW = rxi("""\bweather\b|\bmausam\b|मौसम|\bforecast\b|\btemperature\b|तापमान""")
        private val BARE_DURATION = rxi("""^\s*(?:\d+(?:\.\d+)?|one|two|three|five|ten|fifteen|twenty|thirty|an?|ek|do|दो|एक)\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|minute|ghante|घंटे|घंटा|मिनट|सेकंड)\s*$""")
        private val ASK_START = rxi("""^\s*(?:ask|tell|say|poocho|puchho|pucho|poochho|pooch\w*|puch\w*|batao|bata\s+do|kaho|keh\s+do|bolo|bol\s+do|bolna)\b|^\s*(?:पूछ|बता|कह|बोल)""")
        private val UNITS = listOf("s" to rxi("""seconds?|secs?|सेकंड"""), "m" to rxi("""minutes?|mins?|minute|मिनट"""), "h" to rxi("""hours?|hrs?|ghante|घंटे|घंटा"""))
        private val ASKS_OTHER = rxi("""\b(ask|poocho|puchho|pucho|poochho|pooch)\b|पूछो|पूछना|पूछ""")

        /** "if it rains, remind me …", "call dad if he doesn't reply", "अगर … तो", "agar … to": the action
         *  waits for a condition the phone cannot watch. "check if the door is locked" is none (agent.py conditional). */
        fun conditional(q: String): Boolean =
            COND_HI.containsMatchIn(q) || COND_EN.findAll(q).any { !NOT_COND.containsMatchIn(q.substring(0, it.range.first)) }
        private val TOMORROW = rx("""\btomorrow\b|कल|\bkal\b""")

        fun normDigits(s: String): String = buildString { for (c in s) append(if (c in '०'..'९') '0' + (c - '०') else c) }
        fun fold(s: String): String = normDigits(s.lowercase()).replace("़", "")

        fun findNumber(q: String): String? {
            Regex(NUM).find(normDigits(q))?.let { return it.value.filter(Char::isDigit).takeLast(10) }
            Regex(TOLL).find(normDigits(q))?.let { return it.value.filter(Char::isDigit) }
            val short = HELPLINES.values.toSet().sortedByDescending { it.length }.joinToString("|")
            Regex("""(?<!\d)($short)(?!\d)""").find(normDigits(q))?.let { return it.groupValues[1] }
            val low = q.lowercase()
            for ((k, v) in HELPLINES) {
                val p = if (k.all { it.code < 128 }) """\b${Regex.escape(k)}\b""" else Regex.escape(k)
                if (Regex(p).containsMatchIn(low)) return v
            }
            return null
        }

        private val T1 = rx("""\b(\d{1,2})(?::|\.)(\d{2})(?!\s*(?:घंटे|घंटा|ghante|hours?))\s*(am|pm|a\.m\.|p\.m\.)?""")
        private val T2 = rx("""\b(\d{1,2})()\s*(am|pm|a\.m\.|p\.m\.|o'?clock|बजे|baje)""")
        private val T3 = rx("""(?:at|by|for|पर|को)\s+(\d{1,2})()(?!\d)(?!\s*(?:minute|min|hour|second|मिनट|घंटे|सेकंड|%|rupee|रुपये))""")

        /** '6 am', '5:30', '7 pm', 'सुबह 7 बजे', 'शाम 4 बजे', 'रात 9 बजे' -> hour, minute, day offset. */
        fun findTime(q: String): Time? {
            val s = normDigits(q.lowercase())
            val day = if (TOMORROW.containsMatchIn(s)) 1 else 0
            val m = T1.find(s) ?: T2.find(s) ?: T3.find(s)
            if (m == null) {
                // A length of time and no clock time: from now ("in two hours", "अभी से दो घंटे", an
                // alarm "for two hours"). "पांच मिनट पहले" (before something) is not one.
                val sec = findSeconds(s)
                return if (sec != null && !Regex("""\bbefore\b|पहले|\bpehle\b""").containsMatchIn(s)) Time(null, 0, 0, sec) else null
            }
            val g = m.groupValues
            var h = g[1].toInt()
            val mi = g.getOrNull(2)?.takeIf { it.isNotEmpty() }?.toInt() ?: 0
            val ap = (g.getOrNull(3) ?: "").replace(".", "")
            if (h > 23 || mi > 59) return null
            if (ap == "pm" && h < 12) h += 12
            if (ap == "am" && h == 12) h = 0
            if (ap.isEmpty() || ap in listOf("बजे", "baje", "oclock", "o'clock")) {
                val night = Regex("""रात|night|\braat\b""").containsMatchIn(s)
                if (night && h <= 12) h = if (h == 12) 0 else if (h >= 6) h + 12 else h    // रात 9 -> 21, रात 2 -> 2
                else if (Regex("""शाम|evening|दोपहर|afternoon|\bshaam\b|\bsham\b|\bdopahar\b""").containsMatchIn(s) && h < 12) h += 12
            }
            return Time(h, mi, day)
        }

        private val HALF_UNIT = """\s+(?:and\s+)?a\s+half\s+(?=hours?\b|hrs?\b|minutes?\b|mins?\b)"""

        fun findSeconds(q: String): Int? {
            // "one and a half hours" (spoken() writes "1 a half hours") is 1.5 hours, not the "half" alone
            var s = normDigits(q.lowercase()).replace(Regex("""\ban hour and a half\b"""), "1.5 hours")
            s = Regex("""(?<!\w)(\d+(?:\.\d+)?|${WORD_NUM.keys.joinToString("|")})$HALF_UNIT""").replace(s) { m ->
                val n = m.groupValues[1]
                val v = (if (n[0].isDigit()) n.toDouble() else WORD_NUM.getValue(n)) + 0.5
                (if (v == Math.floor(v)) v.toLong().toString() else v.toString()) + " "
            }
            if (Regex("""half an? hour|आधे?\s*घंटे|aadhe?\s*ghante""").containsMatchIn(s)) return 1800
            if (Regex("""\b1:30\s*(?:घंटे|ghante|hours?)""").containsMatchIn(s)) return 5400      // डेढ़ घंटे
            if (Regex("""\b2:30\s*(?:घंटे|ghante|hours?)""").containsMatchIn(s)) return 9000      // ढाई घंटे
            if (!s.any { it.isDigit() }) for ((p, sec) in listOf("""\ban hour\b|\bek ghante?\b|\bek ghanta\b""" to 3600,
                    """\ba minute\b""" to 60, """\bdedh ghante?\b""" to 5400, """\bdhai ghante?\b""" to 9000))
                if (Regex(p).containsMatchIn(s)) return sec
            var total = 0.0
            val p = Regex("""(\d+(?:\.\d+)?|${WORD_NUM.keys.joinToString("|")})\s*(hours?|hrs?|घंटे|घंटा|ghante|ghanta|minutes?|mins?|मिनट|seconds?|secs?|सेकंड)""")
            for (m in p.findAll(s)) {
                val n = m.groupValues[1]; val unit = m.groupValues[2]
                val v = if (n[0].isDigit()) n.toDouble() else WORD_NUM.getValue(n)
                total += v * (if (unit[0] in "hघg") 3600 else if (unit[0] in "mम") 60 else 1)
            }
            return total.toInt().takeIf { it != 0 }
        }

        private fun after(q: String, words: String): String {
            val m = rxi(words).find(q) ?: return ""
            return q.substring(m.range.last + 1).trim(' ', ':', ',', '.', '-', '"', '\'')
        }

        fun messageText(q: String): String {
            var t = after(q, """\b(saying|that says|that|telling)\b|\s+(कि|ki)\s+""")
            if (t.isEmpty()) t = Regex("""$NUM\s*:\s*(.+)$""").find(normDigits(q))?.groupValues?.get(1)?.trim() ?: ""
            // Hinglish: "98... pe msg karo ghar pahunch gaya"
            if (t.isEmpty()) t = after(q, """\b(?:msg|message|sms)\s+(?:bhejo|bhej do|karo|kar do)\b""")
            return t
        }

        private const val NUM_WORDS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|forty-five|fifty|half past \\w+|quarter (?:past|to) \\w+"

        fun reminderText(q: String): String {
            // "set a reminder tonight to X", "set a reminder on Monday to X": the day between "reminder" and "to"
            var t = after(q, """\bremind(?:ing)? me (to|about|that)\b|\bremind(?:ing)? me\b|reminder\s+(?:(?:tonight|tomorrow|today|(?:on|this|next|coming)\s+[a-z]+)\s+)?(to|for)\b|^\s*reminder\s*:""")
            if (t.isEmpty()) {   // Hindi: "<what> की याद दिलाना" / "याद दिलाना कि <what>" / "<what> याद दिला देना"
                val m = Regex("""(.+?)\s*(?:की|का|के)\s*याद\s*दिला""").find(q)
                t = m?.groupValues?.get(1) ?: after(q, """याद\s*दिला[\p{L}\p{M}]*(?:\s+(?:देना|दो|दीजिए))?\s*(कि)?""")
                if (m == null && Regex("""(?:देना|दो|दीजिए|दीजियेगा)?""").matches(t))
                    Regex("""(.+?)\s*याद\s*दिला""").find(q)?.let { t = it.groupValues[1] }
            }
            if (t.isEmpty()) {   // Hinglish: "<what> yaad dilana", "<what> ka reminder do", "yaad dila dena ki <what>"
                t = after(q, """\byaad\s*dila\w*(\s+dena)?\s+ki\b""")
                if (t.isEmpty()) t = rxi("""(.+?)\s*(?:\b(?:ka|ki|ke)\s+)?(?:\breminder\b|\byaad\s*dila)""").find(q)?.groupValues?.get(1) ?: ""
                t = rxi("""\b(aaj|kal|parso|subah|dopahar|shaam|sham|raat|mujhe|please|zara|abhi|anulm)\b|\b\w+var\s+ko\b|\d{1,2}([:.]\d{2})?\s*baje\b""").replace(t, "")
            }
            t = rxi("""\b(tomorrow|today|tonight|at\s+\d{1,2}([:.]\d{2})?\s*(am|pm)?|in the (morning|evening))\b""").replace(t, "")
            t = rxi("""\b(?:in|after)\s+\d+\s*(?:hours?|hrs?|minutes?|mins?|seconds?)(?:\s+from now)?\b""").replace(t, "")
            // The time and the day said in words belong to "when": "at three o'clock", "this Sunday". agent.py reminder_text.
            t = rxi("""\bat\s+(?:$NUM_WORDS)(?:\s+(?:$NUM_WORDS))?(?:\s+o'?clock)?\b|\bo'?clock\b""").replace(t, "")
            t = rxi("""\b(?:(?:this|next|on|coming)\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b""").replace(t, "")
            t = rxi("""\bin the (?:morning|afternoon|evening|night)\b|\bat (?:night|noon|midnight)\b""").replace(t, "")
            t = Regex("""\d+\s*(?:मिनट|घंटे)\s*(?:बाद|में)""").replace(t, "")
            t = Regex("""(कल|आज|परसों|सुबह|शाम|रात|दोपहर|मुझे|कृपया|ज\u093cरा|\u095bरा|जरा|अनुलम)\s*|\S+वार\s+को\s*""").replace(t, "")
            t = Regex("""\d{1,2}(?:[:.]\d{2})?\s*बजे""").replace(normDigits(t), "")
            t = Regex("""\s+""").replace(t, " ").trim(' ', ',', '.')
            return rxi("""^(to|about|that)\s+""").replace(t, "")
        }

        fun noteText(q: String): String {
            var t = after(q, """\b(?:add|make|write|take|save)\s+(?:a\s+)?note\b\s*(?:that\b)?\s*:?|\bnote\s+(?:karo|kar lo|kar do)\b\s*:?|\blikh\s+lo\b\s*:?|\bnote\b\s*(down)?\s*:?|\badd\b|\bput\b|\bsave\b|नोट\s*(करो|कर लो|बनाओ|लिखो)?\s*:?|लिख\s*लो\s*:?""")
            t = rxi("""\s*\b(to|in|on|as)\s+(my\s+|the\s+|a\s+)?(shopping\s+)?(list|notes?)\b.*$""").replace(t, "")
            if (Regex("""(लिस्ट|सूची|नोट)\s*में""").containsMatchIn(q)) {
                Regex("""(?:लिस्ट|सूची|नोट)\s*में\s*(.+?)\s*(जोड़ो|डालो|लिखो|जोड़ दो)?$""").find(q)?.let { t = it.groupValues[1] }
            }
            // Hinglish: "shopping list mein doodh add karo"
            rxi("""\blist\s+(?:mein|me)\s+(.+?)\s+(?:add|daal|dal|likh)\w*(?:\s+(?:karo|kar do|do|lo|dena))?$""").find(q)?.let { t = it.groupValues[1] }
            // Hinglish: "aata aur daal note karo"
            if (t.trim(' ', ',', '.').isEmpty())
                rxi("""^(.+?)\s+(?:note|likh)\s*(?:karo|kar lo|kar do|lo|do)?\s*$""").find(q.trim(' ', ',', '.'))?.let {
                    t = rxi("""^(?:(?:hey\s+)?anulm|please|zara)\s+""").replace(it.groupValues[1], "")
                }
            return t.trim(' ', ',', '.')
        }

        private val PRICE = rxi("""\b(?:an?|one|1|each|per|every)\s+([a-z]+?)(?:es|s)?\s+(?:costs?|is|are|was|for|at|=)?\s*(?:rs\.?\s*|₹\s*|\$\s*)?(\d+(?:\.\d+)?)""")
        private val QTY = rxi("""(\d+(?:\.\d+)?)\s+([a-z]+?)(?:es|s)?\b""")
        private val TOTAL_ASK = rxi("""\bhow much\b|\btotal\b|\bpay\b|\bspend\b""")
        private val BUY = rxi("""\b(?:buy|buying|bought|purchase|get|take|order)\b(.*)$""")

        /** "a pencil costs 4 dollars and a book 10 … how much if I buy 2 pencils and 3 books" -> "2 * 4 + 3 * 10". */
        fun wordProblem(s: String): String? {
            if (!TOTAL_ASK.containsMatchIn(s)) return null
            val prices = linkedMapOf<String, String>()
            for (m in PRICE.findAll(s)) prices.putIfAbsent(m.groupValues[1].lowercase(), m.groupValues[2])
            val buy = BUY.find(s) ?: return null
            if (prices.isEmpty()) return null
            val terms = QTY.findAll(buy.groupValues[1]).mapNotNull { m ->
                prices[m.groupValues[2].lowercase()]?.let { "${m.groupValues[1]} * $it" } }.toList()
            return if (terms.isEmpty()) null else terms.joinToString(" + ")
        }

        /** '125 times 8' -> '125 * 8', so Calc.solve can read spoken arithmetic. */
        fun wordsToOps(q: String): String {
            var s = normDigits(q)
            wordProblem(s)?.let { return it }
            for ((pat, op) in listOf("""\b(times|into|multiplied by|guna|gune)\b|गुणा|गुणे""" to "*", """\bdivided by\b|भाग""" to "/",
                                     """\bplus\b|जमा""" to "+", """\bminus\b|घटा""" to "-"))
                s = rxi("""(?<=\d)\s*(?:$pat)\s*(?=\d)""").replace(s, " $op ")
            s = rxi("""(?<=\d)\s*(?:percent|per cent|प्रतिशत|फीसदी|pratishat|fisadi)""").replace(s, "%")
            for ((word, op) in listOf("sum|total" to "+", "product" to "*", "difference" to "-"))
                s = rxi("""\b(?:$word)\s+(?:of|between)\s+(?:the\s+)?(?:(?:two|2)\s+)?(?:numbers?\s+)?(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)""")
                    .replace(s, "$1 $op $2")
            return s
        }

        val EMAIL = Regex("""[\w.+-]+@[\w-]+(\.[\w-]+)+""")

        fun emailSubject(q: String): String {
            val m = rxi("""\b(?:about|regarding|re:|asking for|for)\s+(.+?)(?:\s+(?:saying|that says|telling)\b.*)?$""").find(q)
                ?: Regex("""(.+?)\s+(?:के बारे में|के लिए)""").find(q)
            var t = if (m != null) Regex("""^.*\s(?:को)\s+""").replace(m.groupValues[1], "") else ""
            if (t.isEmpty()) {              // "write a short leave email to my manager": Leave
                val k = rxi("""\b(?:write|send|draft|compose)\s+(?:an?\s+)?(?:short\s+|quick\s+|formal\s+)?([a-z-]+)\s+(?:e-?mail|mail)\b""").find(q)
                if (k != null && k.groupValues[1].lowercase() !in setOf("reply", "replay", "new", "follow-up", "the", "my", "this", "an", "a"))
                    t = k.groupValues[1].replaceFirstChar { it.uppercase() }
            }
            t = EMAIL.replace(t, "")
            t = rxi("""^(?:my\s+)?(?:to|the)\s+\w+\s+""").replace(t, "")
            return Regex("""\s+""").replace(t, " ").trim(' ', ',', '.').take(80)
        }

        private val EMAIL_FOR = rxi("""\bto\s+((?:my\s+)?[a-z]+)\b(?:\s+(?:saying|that|about|for|asking)\b|\s*$)|(?:^|\s)(\S+)\s+(?:द्वारा|ने)\s+भेजे""")

        /** Who an email is for: "a leave email to my manager", "राम द्वारा भेजे गए ईमेल में कहें …". */
        fun emailContact(q: String): String {
            val m = EMAIL_FOR.find(q)
            val name = if (m != null) m.groupValues[1].ifEmpty { m.groupValues[2] } else contactOf(q)
            return if (name.isEmpty() || name.split(Regex("""\s+""")).last().lowercase() in NOT_A_NAME) "" else name
        }

        private val CONTACT_HI = rxi("""(?:^|\s)((?:mere|meri|mera|मेरे|मेरी|मेरा|my)\s+)?(\S+(?:\s+(?:साहब|जी|sahab|saheb|ji))?)\s+(?:ko|को)\s+(?:call|phone|fon|कॉल|फोन|message|msg|sms|मैसेज|संदेश|एसएमएस|e-?mail|mail|ईमेल|मेल)""")
        private val CONTACT_EN = rxi("""$LEAD(?:call|phone|ring|text|message|msg|sms|tell)\s+((?:my\s+)?\S+)|\bsend\s+(?:an?\s+)?(?:message|text|sms|msg)\s+to\s+((?:my\s+|the\s+)?\S+)""")
        private val NOT_A_NAME = setOf("me", "the", "a", "an", "to", "him", "her", "them", "back", "now", "it", "this", "that", "please",
            "by", "on", "someone", "somebody", "anyone", "number", "mujhe", "mujh", "मुझे", "is", "us", "contact", "संपर्क")

        /** Who a call or message is for, when no number is given: "Rahul ko call karo", "phone my boss". */
        fun contactOf(q: String): String {
            var name = CONTACT_HI.find(q)?.let { it.groupValues[1] + it.groupValues[2] } ?: ""
            if (name.isEmpty()) name = CONTACT_EN.find(q)?.let { it.groupValues[1].ifEmpty { it.groupValues[2] } } ?: ""
            name = name.trim(' ', ',', '.', ':', ';', '!', '?')
            val last = name.split(Regex("""\s+""")).last().lowercase()
            return if (name.isEmpty() || last in NOT_A_NAME || name.any { it.isDigit() }) "" else name
        }

        private fun withContact(args: Map<String, Any?>, q: String): Map<String, Any?> {
            if (!(args["number"] as? String).isNullOrEmpty()) return args
            val c = contactOf(q)
            return if (c.isEmpty()) args else args + ("contact" to c)
        }

        fun argsFor(tool: String, q: String): Map<String, Any?> {
            val low = q.lowercase()
            val qs = Spoken.spoken(q)           // numbers from speech as digits
            return when (tool) {
                "set_alarm" -> mapOf("time" to findTime(qs))
                "set_timer" -> mapOf("seconds" to findSeconds(qs))
                "set_reminder" -> mapOf("text" to reminderText(qs),
                    "when" to (findTime(qs) ?: if (TOMORROW.containsMatchIn(fold(q))) Time(null, 0, 1) else null))
                "call" -> withContact(mapOf("number" to findNumber(qs)), qs)
                "send_sms" -> withContact(mapOf("number" to findNumber(qs), "text" to messageText(q)), qs)
                "send_email" -> {
                    val to = EMAIL.find(q)?.value ?: ""
                    val a = mapOf("to" to to, "subject" to emailSubject(q), "text" to messageText(q))
                    val c = if (to.isEmpty()) emailContact(q) else ""
                    if (c.isEmpty()) a else a + ("contact" to c)
                }
                "flashlight" -> mapOf("on" to !Regex("""\boff\b|बंद|बुझा|\bband\b|\bbujha""").containsMatchIn(low))
                "volume" -> mapOf("direction" to when {
                    Regex("""\bmute\b|silent|म्यूट|बंद|\bband\b""").containsMatchIn(low) -> "mute"
                    Regex("""\b(down|lower|decrease|reduce|kam|dheemi|dheere|dhire)\b|कम|धीमी|धीरे""").containsMatchIn(low) -> "down"
                    else -> "up" })
                "calculator" -> mapOf("expr" to wordsToOps(qs))
                "add_note" -> mapOf("text" to if (Memory.REMEMBER.containsMatchIn(fold(q))) Memory.rememberText(q) else noteText(q))
                "save_contact" -> Memory.contactArgs(q)
                "search_chats" -> Memory.chatQuery(q).takeIf { it.isNotEmpty() }?.let { mapOf("query" to it.joinToString(" ")) } ?: emptyMap()
                // A search ("find my note about …") carries its words; "show my list" shows all notes.
                "show_notes" -> NotesSearch.query(q).takeIf { NotesSearch.FIND.containsMatchIn(fold(q)) && it.isNotEmpty() }
                    ?.let { mapOf("query" to it.joinToString(" ")) } ?: emptyMap()
                else -> emptyMap()
            }
        }

        private val MESSAGE_START = rxi("""\b(saying|that says|that|telling)\b|\s+(कि|ki)\s+""")

        /** The command without the message it carries: "… ईमेल में कहें कि मुझे पैसे चाहिए" asks nothing. */
        fun commandPart(q: String, tool: String?): String {
            val m = if (tool == "send_sms" || tool == "send_email" || tool == "set_reminder") MESSAGE_START.find(q) else null
            return if (m != null) q.substring(0, m.range.first) else q
        }

        fun ruleTool(q: String): String? { val f = fold(Spoken.spoken(q)); return RULES.firstOrNull { it.second.containsMatchIn(f) }?.first }

        fun labelTool(label: String, q: String = ""): String = when {
            label == "email_sendemail" && Regex("""e-?mail|\bmail\b|ईमेल|मेल""").containsMatchIn(fold(q)) -> "send_email"
            (label.startsWith("iot_hue_light") || label.startsWith("iot_wemo_")) && !LIGHT.containsMatchIn(fold(q)) ->
                if (ONLINE.containsMatchIn(fold(q))) "unsupported" else "answer"
            label in LABEL_TOOL -> LABEL_TOOL.getValue(label)
            OFFLINE_NO.any { (prefix, words) -> label.startsWith(prefix) && words.containsMatchIn(fold(q)) &&
                !(prefix == "email_query" && QUESTION.containsMatchIn(fold(q))) } -> "unsupported"
            else -> "answer"
        }

        fun missing(tool: String, args: Map<String, Any?>): List<String> =
            if (tool == "send_email") emptyList() else TOOLS.getValue(tool).filter { (args[it] == null || args[it] == "") && it != "on" && it != "when" &&
                !(it == "number" && (args["contact"] as? String).orEmpty().isNotEmpty()) }   // the phone's contacts have the number
    }

    fun planOne(q: String): Step {
        var tool = ruleTool(q)
        var why = "rule"
        val cmd = fold(commandPart(q, tool))
        // A question a rule happened to match ("Call 1800-180-1551 for what?") is answered when the
        // pack knows about it or the command's details are missing.
        if (tool != null && tool !in ALWAYS_ASKED && QUESTION.containsMatchIn(cmd) &&
            (kbMode?.invoke(q) in setOf("read", "card") || missing(tool, argsFor(tool, q)).isNotEmpty()))
            return Step("answer", q, "question")
        if ((tool == "call" || tool == "send_sms" || tool == "send_email") && SENSITIVE.containsMatchIn(fold(q))) return Step("answer", q, "safety")
        if (kbMode != null && (tool == null || QUESTION.containsMatchIn(cmd)) && kbMode.invoke(q) == "card")
            return Step("answer", q, "safety card")
        var label: String? = null
        if (tool == null) {
            if (calc?.invoke(wordsToOps(Spoken.spoken(q))) != null) { tool = "calculator"; why = "calculator" }
            else if (toolCall != null) {
                // The model writes the call: tool and argument spans copied from the message.
                val tc = toolCall.invoke(q)
                why = "model"
                when {
                    tc == null || tc.first == "answer" -> return Step("answer", q, why)
                    // Believed for a command ("delete my dinner tomorrow"), not for a question or a bare word
                    // ("where is New Zealand on a map", "ट्रम्प"), unless it names an online service ("pandora").
                    tc.first == "unsupported" -> return Step(if (modelUnsupportedStands(q, kbMode?.invoke(q))) "unsupported" else "answer", q, why)
                    tc.first in TOOLS -> {
                        val args = ToolCall.args(tc.first, tc.second, q)
                        val miss = missing(tc.first, args).filter {
                            !(it == "number" && (args["contact"] as? String).orEmpty().isNotEmpty()) }
                        // As with the label: a question, or a command missing its details, is answered.
                        if (tc.first !in ALWAYS_ASKED && ASKS.containsMatchIn(fold(q)) && miss.isNotEmpty())
                            return Step("answer", q, "question")
                        if (kbMode?.invoke(q) == "read") return Step("answer", q, why)
                        return Step("tool", q, why, tc.first, args, null, miss)
                    }
                    else -> return Step("answer", q, why)
                }
            }
            else {
                label = intent(q); tool = labelTool(label, q); why = "model"
                // The model's tool guess stands only for a command: a question, or one missing its details, is answered.
                if (tool in TOOLS && tool !in ALWAYS_ASKED && (ASKS.containsMatchIn(fold(q)) || missing(tool, argsFor(tool, q)).isNotEmpty()))
                    tool = "answer"
                // "98... se call aaya tha", "I got a message from…": a report, not a command.
                if ((tool == "call" || tool == "send_sms" || tool == "send_email") && REPORTED.containsMatchIn(fold(q))) tool = "answer"
            }
        }
        if (why == "model" && tool in TOOLS && kbMode?.invoke(q) == "read") tool = "answer"
        if (tool == "answer") return Step("answer", q, why, label = label)
        if (tool == "unsupported") return Step("unsupported", q, why, label = label)
        val args = argsFor(tool!!, q)
        return Step("tool", q, why, tool, args, label, missing(tool, args))
    }

    /** The plan shown to the person. With a multi-step model: MultiStep.choose between the rules'
     *  plan and the model's loop (MultiStep.choose says when the loop's is taken); otherwise the rules' plan. */
    fun plan(q: String): List<Step> {
        val phone = phonePlan(q)
        val ms = multiStep ?: return phone
        return MultiStep.choose(q, phone) { MultiStep.runLoop(q, ms) }.second
    }

    /** An unsupported part keeps the split only when it names something with no offline tool (an ONLINE
     *  word) that none of the command parts names too: "torch on karo aur phir music band karo" splits,
     *  "add new email address and send email" is one email command. agent.py names_other_thing(). */
    private fun namesOtherThing(s: Step, steps: List<Step>): Boolean {
        val words = ONLINE.findAll(fold(s.q)).map { it.value }.toSet()
        val others = steps.filter { it.kind == "tool" }.joinToString(" ") { fold(it.q) }
        return words.isNotEmpty() && words.none { it in others }
    }

    /** Two names, one verb: "mummy aur papa ko call karo", "call mummy and papa". One part is a bare
     *  name, the other a call or message whose contact is the other name: one step per name, in the
     *  order spoken. agent.py shared_contact(). */
    private fun weatherNow(q: String): Boolean {
        val f = fold(q)
        return WEATHER_NOW.containsMatchIn(f) && !QUESTION.containsMatchIn(f) && ruleTool(q) == null
    }

    /** Two durations, one timer: "5 मिनट और 20 मिनट के टाइमर लगाओ": a timer for each. agent.py shared_timer(). */
    private fun sharedTimer(parts: List<String>, steps: List<Step>): List<Step>? {
        if (parts.size != 2) return null
        for (i in 0..1) {
            val s = steps[1 - i]
            val secs = findSeconds(parts[i])
            // Two timers only in one unit: "5 मिनट और 20 मिनट", not "one hour and thirty minutes".
            if (BARE_DURATION.containsMatchIn(normDigits(parts[i])) && s.tool == "set_timer" && secs != null && secs != 0 &&
                ruleTool(parts[1 - i]) == "set_timer" && unit(parts[i]) == unit(parts[1 - i])) {
                val mine = s.copy(args = mapOf("seconds" to secs), q = parts[i], missing = emptyList())
                return if (i == 0) listOf(mine, s) else listOf(s, mine)
            }
        }
        return null
    }

    private fun unit(part: String): String? = UNITS.flatMap { (u, rx) -> rx.findAll(part).map { it.range.first to u }.toList() }
        .maxByOrNull { it.first }?.second

    private fun sharedContact(parts: List<String>, steps: List<Step>): List<Step>? {
        if (parts.size != 2) return null
        for (i in 0..1) {
            val name = parts[i].trim(' ', ','); val s = steps[1 - i]
            val words = name.split(Regex("""\s+""")).filter { it.isNotEmpty() }
            if (s.kind == "tool" && (s.tool == "call" || s.tool == "send_sms") && !(s.args["contact"] as? String).isNullOrEmpty()
                && steps[i].kind != "tool" && words.size in 1..2 && name.none { it.isDigit() }
                && words.last().lowercase() !in NOT_A_NAME) {
                val mine = s.copy(args = s.args + ("contact" to name), q = name)
                return if (i == 0) listOf(mine, s) else listOf(s, mine)
            }
        }
        return null
    }

    /** The rules' plan: split on "and/then/और/phir" when every part is a command, a reference to the
     *  previous result, or something named that has no offline tool ("torch on karo aur phir music
     *  band karo": the torch goes on, music is reported as unsupported); a rule (or the single-step
     *  model) per part. agent.py plan(). */
    fun phonePlan(q: String): List<Step> {
        val steps = phoneParts(q)
        // A conditional action runs nothing (P5): the phone cannot wait for "if it rains". A plan with no
        // action in it (a question, a sum) stays as it is. agent.py plan().
        if (conditional(q) && steps.any { it.kind == "tool" && it.tool !in ALWAYS_ASKED })
            return listOf(Step("unsupported", q, "conditional"))
        return steps
    }

    /** A knowledge question next to an action ("what is UPI and call dad"): an answer step of its own. Not
     *  a part a rule reads ("how do I set an alarm") nor one asking someone else. agent.py asked_part(). */
    private fun askedPart(s: Step): Boolean =
        s.kind == "answer" && (ASKS_WORDS.containsMatchIn(fold(s.q)) || ASKS_HINGLISH.containsMatchIn(s.q)) &&
            !ASKS_OTHER.containsMatchIn(s.q) && ruleTool(s.q) == null

    /** A part after a message that asks or tells something, and is no command of its own, is what the
     *  message says: "माँ को ईमेल करें और पूछें कि मौसम कैसा है" is one email (phone model_tools m19).
     *  agent.py message_content(). */
    private fun messageContent(parts: List<String>, steps: List<Step>): Boolean = (1 until parts.size).any { i ->
        steps[i - 1].tool in setOf("send_sms", "send_email", "call") && steps[i].tool !in setOf("send_sms", "send_email", "call") &&
            ASK_START.containsMatchIn(parts[i])
    }

    /** "torch jalao, 6 minute ka timer lagao aur awaaz kam karo": commas part commands too when every part is
     *  one; otherwise the split on the words alone, as before. agent.py plan_parts / split_plan. */
    private fun phoneParts(q: String): List<Step> {
        for (splitter in if (q.contains(',')) listOf(SPLIT_COMMA, SPLIT) else listOf(SPLIT))
            splitPlan(q, splitter)?.let { return it }
        return listOf(planOne(q))
    }

    private fun splitPlan(q: String, splitter: Regex): List<Step>? {
        val parts = splitter.split(q.trim()).map { it.trim(' ', ',') }.filter { it.isNotEmpty() }
        if (parts.size > 1) {
            if (oneCommand(q, parts)) return listOf(planOne(q))
            val steps = parts.map { planOne(it) }.map {
                if (it.kind == "answer" && weatherNow(it.q)) Step("unsupported", it.q, "online") else it }.toMutableList()
            if (messageContent(parts, steps)) return listOf(planOne(q))
            sharedTimer(parts, steps)?.let { return it }
            val allCommands = steps.all { it.kind == "tool" || REFER.containsMatchIn(it.q) ||
                (it.kind == "unsupported" && (it.why == "online" || namesOtherThing(it, steps))) || askedPart(it) }
            // Questions alone split only when none follows up on another ("how does dengue spread and how can I prevent it").
            val questions = steps.any { askedPart(it) } && steps.drop(1).none { REFER.containsMatchIn(it.q) }
            val allNotes = steps.all { it.kind == "tool" && it.tool == "add_note" }
            // "the time and the time zone": one step, not the same one twice
            val allSame = steps.all { it.kind == "tool" && it.tool == steps[0].tool && it.args == steps[0].args }
            if (allCommands && (steps.any { it.kind == "tool" } || questions) && !allNotes && !allSame) {
                for (i in 1 until steps.size) if (REFER.containsMatchIn(steps[i].q)) {
                    val s = steps[i]
                    steps[i] = if (s.tool == "add_note") s.copy(uses = i - 1, args = s.args + ("text" to ""), missing = emptyList())
                               else s.copy(uses = i - 1)
                }
                return steps
            }
            sharedContact(parts, steps)?.let { return it }
        }
        return null
    }

    /** One reminder or note about two things ("शाम 6 बजे दूध और अंडे लाने की याद दिलाना"): the whole is one, the last
     *  part says so too, and no earlier part is a command or a question of its own. agent.py one_command(). */
    private fun oneCommand(q: String, parts: List<String>): Boolean {
        val whole = ruleTool(q)
        return whole in setOf("set_reminder", "add_note") && ruleTool(parts.last()) == whole && !REFER.containsMatchIn(parts.last()) &&
            parts.dropLast(1).all { ruleTool(it) == null && !ASKS_WORDS.containsMatchIn(fold(it)) && !ASKS_HINGLISH.containsMatchIn(it) }
    }
}
