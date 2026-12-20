package ai.anulm.mobile

import ai.anulm.sdk.Mel
import ai.anulm.sdk.Vision
import ai.anulm.sdk.AnuLMEngine
import ai.anulm.sdk.AdapterGate
import ai.anulm.sdk.ChildSafety

/**
 * One question -> one answer, the way the app answers it. The UI and the on-device test runner
 * (DevTools.runScript) both call this, so what is tested is exactly what is shown.
 *
 * Order: a child-safety card (ChildSafety: fixed text with helplines, the model never sees the message); no words at all -> a note; the date or time -> the clock; today's news, scores, weather -> "I can't know
 * that offline" (LiveGuard); arithmetic -> computed exactly; a scanned page; the study packs (a demo's own
 * question, our answer bank, then the reader or the best sentences: AnswerBank); then the knowledge pack's
 * plan: card (checked text), read (the model reads the passages; its short answer is kept only
 * if two readings agree and it is grounded), or free (the model's own answer, flagged).
 */
class Assistant(val engine: AnuLMEngine, val kb: Knowledge, private val childSafety: ChildSafety, private val templates: Map<String, String>,
                val toolCalls: Boolean = false, val multiStep: Boolean = false) {
    enum class Kind { CARD, READ, FREE, CALC, NOTE, LOOK, ACT }

    data class Answer(
        val kind: Kind,
        val lang: String,
        val text: String,                       // main text shown
        val source: Knowledge.Passage? = null,  // read mode: the matched passage
        val cards: List<Knowledge.Passage> = emptyList(),
        val grounded: Boolean = false,          // read mode: the short answer is shown
        val modelText: String = "",             // first reading / free answer, also when dropped
        val checkText: String = "",             // read mode: the second reading
        val stats: AnuLMEngine.Stats? = null,
        val stopped: Boolean = false,
        val roman: Boolean = false,             // a Hinglish question: Hindi text, shown in Roman letters
    )

    fun langOf(q: String) = kb.langOf(q)

    /** The fixed card for a message about suicide, abuse, violence, bullying, weapons or sexual content, else null. A Hinglish
     *  message shows the card in Roman letters and reads it aloud in Hindi. */
    fun safetyCard(q: String): Answer? = childSafety.check(q)?.let { c ->
        val lang = if (c.lang == "en") "en" else "hi"
        Answer(Kind.CARD, lang, if (lang == "hi") c.textHi else c.text, roman = c.lang == "hinglish",
            cards = listOf(Knowledge.Passage(SAFETY_ID + c.id, lang, true, c.title, c.text, emptySet(), emptySet(), emptySet())))
    }

    // ---------------------------------------------------------------- the agent (Agent.kt)
    private val labelSeqs by lazy { Agent.LABELS.map { engine.tok.encode(" $it") + engine.tok.eosId } }

    /** The model's intent label for a command: its trained MASSIVE prompt, decoding held to label names. */
    fun intent(q: String): String =
        Agent.LABELS[engine.chooseSequence(engine.tok.encode(Agent.INTENT_PROMPT.replace("{m}", q.trim())), labelSeqs)]

    /** The model's own tool call (ToolCall.kt), decoded inside the tool grammar; null if it is not one.
     *  A one-file model writes it with its adapter on (AdapterGate); everything else runs with it off. */
    fun toolCall(q: String): Pair<String, Map<String, String>>? {
        return ToolCall.call(engine.withAdapter(true) { ToolCall.decode(engine, ToolCall.prompt(q), q, off = offTools()).text }, q)
    }

    /** Tools the person switched off (Settings); the token grammar never lets the model name them. */
    @Volatile var offTools: () -> Set<String> = { emptySet() }

    /** One step of the multi-step loop (MultiStep.runLoop): [question] is the trace so far ("फ़ोन टूल कॉल: …"
     *  and its "नतीजा i: …" lines), wrapped as in training (make_qa.PROMPTS: Hindi for Hindi and Hinglish);
     *  values may be copied from the message or from [results]; `done` ends the trace. */
    fun stepCall(question: String, msg: String, results: List<String>): String {
        val hi = ToolCall.prompt(msg).startsWith("प्रश्न")
        val p = if (hi) "प्रश्न: $question\nउत्तर:" else "Question: $question\nAnswer:"
        return engine.withAdapter(true) { ToolCall.decode(engine, p, msg, results, off = offTools()).text }
    }

    val agent = Agent(::intent, { kb.plan(it).mode }, { Calc.solve(it) }, if (toolCalls) ::toolCall else null,
                      if (toolCalls && multiStep) ::stepCall else null)

    data class Seen(val text: String, val prepMs: Long, val encMs: Long, val decMs: Long, val tokens: Int)

    /** An image -> a caption, or with [question] a short answer, as vision_encoder.caption does it:
     *  <|image|> patches <|/image|> [" Question: ... Answer:"], greedy, repetition penalty 1.2. */
    fun look(image: android.graphics.Bitmap, question: String = ""): Seen {
        val t0 = System.nanoTime()
        val px = Vision.pixels(image)
        val t1 = System.nanoTime()
        var (prefix, n) = engine.imagePrefix(px)
        val q = question.trim()
        if (q.isNotEmpty()) {
            val ids = engine.tok.encode(" Question: $q Answer:")
            prefix = prefix + engine.embed(ids); n += ids.size
        }
        val t2 = System.nanoTime()
        val max = if (q.isEmpty()) 40 else 16
        val ids = engine.greedyFromEmbeds(prefix, n, max, 0, 1.2f)
        val t3 = System.nanoTime()
        val raw = engine.tok.bytesToText(engine.tok.bytes(ids)).substringBefore("\n").trim()
        val text = if (ids.size >= max && !raw.contains('\n')) whole(raw) else raw   // ran out mid-sentence
        return Seen(text, (t1 - t0) / 1_000_000, (t2 - t1) / 1_000_000, (t3 - t2) / 1_000_000, ids.size)
    }

    companion object {
        const val SAFETY_ID = "child_"
        private val LABELS = setOf("unsupported", "answer", "tool")
        private val SNAKE = Regex("""[a-z]+(?:_[a-z]+)+""")

        /** "unsupported", "cooking_recipe", "set_alarm": a label or a tool name, never a sentence. */
        internal fun bareLabel(raw: String): Boolean {
            val t = raw.trim().trimEnd('.').lowercase()
            return t in LABELS || t in Agent.LABELS || t in Agent.TOOLS || SNAKE.matches(t)
        }
        private val DANGLING = Regex("""(?i)[\s,;:]+(and|or|with|of|the|a|an|to|in|on|at|for|from|by|is|are|its|their|which|that|while)$""")

        /** A caption that ran out of tokens mid-sentence: cut back to its last full sentence, or,
         *  with none, drop the dangling words and end with "…". "The rod faces right, and" ->
         *  "The rod faces right…". */
        fun whole(text: String): String {
            val t = text.trim()
            if (t.isEmpty() || t.last() in ".!?।") return t
            val end = t.indexOfLast { it in ".!?।" }
            if (end >= 20) return t.substring(0, end + 1)
            var u = t
            while (true) { val v = u.replace(DANGLING, ""); if (v == u) break; u = v }
            return u.trimEnd(',', ';', ':', ' ') + "…"
        }
    }

    data class Heard(val text: String, val seconds: Float, val melMs: Long, val encMs: Long, val decMs: Long,
                     val tokens: Int)

    /** Pronunciation (Pron.kt): how well each word of [target] was said in [audio], from the model's own
     *  ear with the known sentence fed in (no free decoding). Null when there is no speech or no words.
     *  Up to 30 s; the sentences of the English section are a few seconds. */
    fun pronounce(audio: FloatArray, target: String): Pron.Result? {
        if (!SpeechGate.hasSpeech(audio)) return null
        val words = Pron.wordsOf(target)
        if (words.isEmpty()) return null
        val per = words.map { engine.tok.encode(" $it") }
        val gold = IntArray(per.sumOf { it.size } + 1)
        var k = 0
        for (ids in per) for (t in ids) gold[k++] = t
        gold[k] = engine.tok.eosId
        val (prefix, n) = lastPrefix?.takeIf { it.first === audio }?.second ?: run {
            val (mel, frames) = Mel.logMel(if (audio.size > 30 * 16000) audio.copyOf(30 * 16000) else audio)
            if (frames < 8) return null
            engine.audioPrefix(mel, frames)
        }
        val (lp, gop) = engine.scoreAfterEmbeds(prefix, n, gold)
        val p = Pron.pauses(audio)
        return Pron.Result(Pron.group(words, per.map { it.size }, lp, gop), p.count, p.longest, p.speechS)
    }

    /** The audio prefix of the last [hear] when it was one piece: [pronounce] on the same audio reuses it. */
    private var lastPrefix: Pair<FloatArray, Pair<FloatArray, Int>>? = null

    /** 16 kHz speech -> transcript, through the model's own ear (Whisper-small encoder + projector)
     *  and the same decoder that answers. At most 30 s is heard. */
    fun hear(audio: FloatArray): Heard {
        val seconds = audio.size / 16000f
        // No speech (silence, hiss, a pocket tap): say nothing rather than let the model invent a sentence.
        if (!SpeechGate.hasSpeech(audio)) return Heard("", seconds, 0, 0, 0, 0)
        val parts = ArrayList<String>()
        lastPrefix = null
        var melMs = 0L; var encMs = 0L; var decMs = 0L; var tokens = 0
        for (r in SpeechGate.split(audio)) {            // over 15 s: pieces cut at pauses
            if (!SpeechGate.hasSpeech(audio, r.first, r.last + 1)) continue
            val piece = audio.copyOfRange(r.first, r.last + 1)
            val t0 = System.nanoTime()
            val (mel, frames) = Mel.logMel(piece)
            val t1 = System.nanoTime()
            if (frames < 8) continue
            val (prefix, n) = engine.audioPrefix(mel, frames)
            if (r.first == 0 && r.last + 1 == audio.size) lastPrefix = audio to (prefix to n)
            val t2 = System.nanoTime()
            val ids = engine.transcribe(prefix, n)
            val t3 = System.nanoTime()
            parts.add(engine.tok.bytesToText(engine.tok.bytes(ids)).substringBefore("\n").trim())
            melMs += (t1 - t0) / 1_000_000; encMs += (t2 - t1) / 1_000_000; decMs += (t3 - t2) / 1_000_000; tokens += ids.size
        }
        return Heard(parts.filter { it.isNotEmpty() }.joinToString(" "), seconds, melMs, encMs, decMs, tokens)
    }

    /** The chat screen's routing: a command becomes actions (the steps); a question, or one sum
     *  alone, goes to [answer] (null). The script mode uses this too, so tests see what users see. */
    fun actionPlan(q: String): List<Agent.Step>? {
        if (childSafety.check(q) != null) return null        // answer() shows the card
        val steps = try { agent.plan(q) } catch (e: Throwable) { return null }
        val plain = steps.size == 1 && (steps[0].kind == "answer" || steps[0].tool == "calculator")
        return if (plain) null else steps
    }

    /** The app's screen language: a message with no words (a stray "*") is answered in it, not in
     *  the language guessed from the symbols (always English). */
    @Volatile var uiLang: String? = null

    /** A scanned book page (PageText pieces): while set, questions are first read against it. */
    @Volatile var page: List<String>? = null

    fun answer(raw: String, onPartial: (String) -> Unit = {}, stop: () -> Boolean = { false }): Answer {
        safetyCard(raw)?.let { return it }
        val q = sentenceCase(raw.trim())
        val lang = kb.langOf(q)
        if (q.none { it.isLetterOrDigit() }) {
            val say = uiLang ?: lang
            return Answer(Kind.NOTE, say, if (say == "hi") "कृपया हिंदी या English में सवाल लिखें।"
                else "Please type a question in English or Hindi.")
        }
        // "250 plus 175", "पांच जमा दो": words become operators first (the model said 270).
        // Today's news, a match result, the weather: not knowable offline, so say so (the model made answers up).
        // The date and time come from the phone's clock.
        if (LiveGuard.isClock(q)) return Answer(Kind.NOTE, lang, LiveGuard.clockReply(lang == "hi"))
        if (LiveGuard.isLive(q)) return Answer(Kind.NOTE, lang, LiveGuard.liveReply(lang == "hi"))
        // "Remember that …", "what did I study yesterday?", "when is my exam?": the phone's own memory (StudyMemory).
        memory?.let { m -> runCatching { m.reply(q, lang == "hi") }.getOrNull()?.let { return Answer(Kind.NOTE, lang, it) } }
        (Calc.solve(q) ?: Calc.solve(Agent.wordsToOps(Spoken.spoken(q))))?.let { return Answer(Kind.CALC, lang, it) }
        // A trig ratio, a current from V and R, a quadratic's zeroes: worked out in code (Anim.solved).
        runCatching { Anim.solved(q, lang) }.getOrNull()?.let { return Answer(Kind.CALC, lang, it) }
        // A word problem, with the adapter that learnt calculator steps: the model picks the numbers and the
        // operation, the calculator does the sum (CalcSteps; experiments/reasoning, v11). Before the page and the
        // packs, whose nearest passage is no answer to a sum ("Reena is shorter than Meena…" found a passage on
        // shadows); a pack's own sample question still gets its worked answer.
        // Number words become digits first ("बारह आम थे, पाँच खा लिए"): the model learnt sums with digits only (NumWords).
        val sum = NumWords.toDigits(q)
        if (toolCalls && CalcSteps.isWordProblem(sum)) {
            packQuestion(q)?.let { return it }
            reason(sum, lang)?.let { return it }
        }
        fromPage(q)?.let { return it }
        // Our own course material on the phone (study packs): the book's lines before the model's guess. A story
        // or poem to write is not looked up ("a short story about a farmer" found a passage on farming).
        if (!kb.wantsWriting(q)) fromPack(q)?.let { return it }
        val plan = kb.plan(q)
        return when (plan.mode) {
            "card" -> Answer(Kind.CARD, plan.lang, plan.hits.joinToString("\n\n") { it.text }, cards = plan.hits)
            "read" -> read(plan)
            else -> free(q, plan.lang, onPartial, stop)
        }
    }

    /** "WHAT IS THE CAPITAL OF INDIA" reads as shouting to a model trained on normal text. */
    private fun sentenceCase(q: String): String {
        val letters = q.filter { it in 'A'..'Z' || it in 'a'..'z' }
        if (letters.length < 4 || letters.any { it.isLowerCase() }) return q
        return q.lowercase().replaceFirstChar { it.uppercase() }
    }

    private fun readOnce(question: String, passages: List<Knowledge.Passage>): Pair<String, AnuLMEngine.Stats> {
        val ids = engine.tok.encode(kb.readPrompt(question, passages))
        // Greedy, no repetition penalty: the answer is copied out of the prompt.
        val (out, st) = engine.generate(ids, maxNew = 48, temperature = 0f, repPenalty = 1f) { gen ->
            engine.tok.bytesToText(engine.tok.bytes(gen)).contains("\n")
        }
        return engine.tok.bytesToText(engine.tok.bytes(out)).substringBefore("\n").trim() to st
    }

    /** Study packs on the phone (StudyPack.loadAll), searched for every question. */
    @Volatile var packs: List<StudyPack> = emptyList()
    /** The open demo's pack: while set, only it is searched. */
    @Volatile var only: StudyPack? = null
    /** The kid app's class: free questions are searched in these packs (the child's class books, demo pages and
     *  all); null (the plain chat, no class chosen): every pack on the phone. The Class 6 books are demo packs;
     *  leaving them out sent "What is a magnet?" to the model's free answer, which made one up (OPPO, 18 Dec). */
    @Volatile var allow: Set<String>? = null
    private val searched get() = only?.let { listOf(it) } ?: allow?.let { a -> packs.filter { it.id in a } } ?: packs

    /** A question the study packs answer: the reader's checked answer from the best chunks, else those chunks
     *  shown as the source (the book's own words, no model text). Null when no chunk shares enough of the
     *  question's words (at least two, and at least half of them). */
    /** EmbeddingGemma for meaning search in the packs (optional download); null: keyword search only. */
    @Volatile var embedder: Embedder? = null

    /** The child's facts and study diary, on this phone (StudyMemory); null: no memory answers. */
    @Volatile var memory: StudyMemory? = null

    /** The question's EmbeddingGemma vector, made once per question (the bank and the chunk search both use it);
     *  null without the embedder. */
    private var lastVec: Pair<String, FloatArray?>? = null
    private fun queryVec(q: String): FloatArray? {
        lastVec?.let { (k, v) -> if (k == q) return v }
        val v = embedder?.let { e -> runCatching { e.query(q) }.getOrNull() }
        lastVec = q to v
        return v
    }

    /** A question from a pack itself (a demo's sample question): its own worked answer, the book's words. */
    private fun packQuestion(q: String): Answer? {
        val key = PointCheck.norm(q)
        return searched.firstNotNullOfOrNull { p -> p.questions.firstOrNull { PointCheck.norm(it.question) == key }?.let { p to it } }?.let { (p, pq) ->
            val l = if (pq.lang == "hi") "hi" else kb.langOf(q)
            val body = (pq.steps + pq.answerText).map { it.trim() }.filter { it.isNotEmpty() }.distinct().joinToString("\n")
            val title = p.titleIn(l) + (p.chunks.firstOrNull { it.id.substringBeforeLast('_').substringAfterLast('_') ==
                pq.chapter.padStart(2, '0') && it.lang == pq.lang }?.chapter?.let { " · $it" } ?: "")
            Answer(Kind.READ, l, body, source = Knowledge.Passage(pq.id, l, false, title, body, emptySet(), emptySet(), emptySet()),
                grounded = true, modelText = body)
        }
    }

    fun fromPack(raw: String): Answer? {
        val packs = searched
        if (packs.isEmpty()) return null
        val q = sentenceCase(raw.trim())
        packQuestion(q)?.let { return it }
        // A question our own answer bank (qa.jsonl) answers closely, or "an example from <chapter>": that answer.
        fromBank(q, packs)?.let { return it }
        // A question that names a chapter: that chapter's chunks, best first (one hit already counts).
        val byChapter = packs.firstNotNullOfOrNull { p -> p.chapter(q).takeIf { it.isNotEmpty() }?.let { p to it } }
        val qn = StudyPack.query(q).size
        val hits = byChapter?.let { (p, cs) -> cs.take(2).map { p to StudyPack.Hit(it, 1.0, qn) } }
            ?: run {
                // Meaning search when the embedder and the pack's vectors are there; the keyword rule otherwise.
                val qv = queryVec(q)
                packs.flatMap { p -> p.searchHybrid(q, qv?.takeIf { p.hasVectors() }, k = 3).filter { p.accept(it, q) }.map { p to it } }
                    .sortedByDescending { it.second.score }.take(2)
            }
        if (hits.isEmpty()) return null
        val lang = kb.langOf(q)
        val (pack, best) = hits[0]
        val title = "${pack.titleIn(lang)} · ${best.chunk.chapter}"
        val ps = hits.mapIndexed { i, (_, h) -> Knowledge.Passage("pack$i", h.chunk.lang, false, "", h.chunk.text, emptySet(), emptySet(), emptySet()) }
        val whole = Knowledge.Passage(best.chunk.id, lang, false, title, hits.joinToString(" ") { it.second.chunk.text }, emptySet(), emptySet(), emptySet())
        val bookOnly = Knowledge.Passage(best.chunk.id, lang, false, title, best.chunk.text, emptySet(), emptySet(), emptySet())
        // "Explain …", "give an example …": the reader copies a short span, which cannot be either; the book's
        // own sentences that fit the question are the written answer.
        if (AnswerBank.ask(q) != AnswerBank.Ask.FACT)
            return Answer(Kind.READ, lang, AnswerBank.sentences(q, best.chunk.text), source = bookOnly, grounded = true)
        val (a, st) = readOnce(q, ps)
        if (a.isNotBlank() && kb.grounded(a, whole)) return Answer(Kind.READ, lang, a, source = whole, grounded = true, modelText = a, stats = st)
        // The reader's span failed its check: the sentences that fit the question best, so the child still gets
        // a written answer (the book's words), with the passage below.
        return Answer(Kind.READ, lang, AnswerBank.sentences(q, best.chunk.text), source = bookOnly, grounded = true, modelText = a, stats = st)
    }

    /** Our own Q&A in the packs (StudyPack.bank, AnswerBank): the chapter-level row for "an example from
     *  <chapter>", else the closest bank question's answer; null when none is close. The source card names the
     *  question it answers. */
    private fun fromBank(q: String, packs: List<StudyPack>): Answer? {
        val lang = kb.langOf(q).let { if (it == "hi") "hi" else "en" }
        val named = packs.firstNotNullOfOrNull { p -> p.chapter(q).firstOrNull()?.let { p to it } }
        val hit = named?.let { (p, c) -> AnswerBank.forChapter(q, lang, p.bank, c.chapterNo, c.chapter)?.let { p to it } }
            ?: packs.mapNotNull { p -> AnswerBank.best(q, lang, p.bank)?.let { p to it } }.maxByOrNull { it.second.score }
            ?: queryVec(q)?.let { qv ->
                packs.mapNotNull { p ->
                    p.bankEmbedding?.takeIf { it.modelSha256.equals(Embedder.MODEL_SHA256, ignoreCase = true) }
                        ?.let { e -> AnswerBank.byMeaning(q, qv, lang, p.bank, e)?.let { p to it } }
                }.maxByOrNull { it.second.score }
            }
            ?: return null
        val (p, m) = hit
        val chapter = p.chunks.firstOrNull { it.chapterNo == m.qa.chapterNo && it.lang == lang }?.chapter
        val title = p.titleIn(lang) + (chapter?.takeIf { m.qa.chapterNo > 0 }?.let { " · $it" } ?: "")
        val asked = (if (lang == "hi") "इस सवाल का जवाब: " else "Answer to: ") + m.qa.question
        val text = if (m.chapterLevel) "${m.qa.question}\n${m.qa.answer}" else m.qa.answer
        return Answer(Kind.READ, lang, text, source = Knowledge.Passage(m.qa.id, lang, false, title, asked,
            emptySet(), emptySet(), emptySet()), grounded = true, modelText = m.qa.answer)
    }

    /** A question while a page is set: the reader's checked answer, else the page's own sentences that fit
     *  the question best, shown as the source (no model text). Null when no sentence on the page shares at
     *  least two words with the question, so the normal answer (and the action planner) runs. */
    fun fromPage(raw: String): Answer? {
        if (childSafety.check(raw) != null) return null      // answer() shows the card
        val p = page ?: return null
        val q = sentenceCase(raw.trim())
        val sentences = p.flatMap { Regex("""(?<=[।.!?])\s+""").split(it) }.filter { it.isNotBlank() }
        val qw = PageText.words(q)
        val fit = sentences.mapIndexed { i, t -> Triple(i, t, PageText.words(t).count { it in qw }) }.filter { it.third >= 2 }
        if (fit.isEmpty()) return null
        readPage(q, p)?.let { return it }
        val lang = kb.langOf(q)
        val top = fit.sortedByDescending { it.third }.take(2).sortedBy { it.first }.map { it.second }
        // The page's own sentences that fit the question are the written answer; the page's best pieces below.
        val around = PageText.best(q, p, k = 3).joinToString(" ").ifBlank { top.joinToString(" ") }
        return Answer(Kind.READ, lang, top.joinToString(" "), source = Knowledge.Passage("page", lang, false,
            if (lang == "hi") "आपका पेज" else "Your page", around, emptySet(), emptySet(), emptySet()), grounded = true)
    }

    /** A question about the scanned page: the reader takes its answer from the pieces that fit the question
     *  best, and it counts only when its words are on the page (else the normal answer runs). */
    private fun readPage(q: String, page: List<String>): Answer? {
        val lang = kb.langOf(q)
        val best = PageText.best(q, page)
        if (best.isEmpty()) return null
        val ps = best.mapIndexed { i, t -> Knowledge.Passage("page$i", lang, false, "", t, emptySet(), emptySet(), emptySet()) }
        val (a, st) = readOnce(q, ps)
        val whole = Knowledge.Passage("page", lang, false, if (lang == "hi") "आपका पेज" else "Your page",
            best.joinToString(" "), emptySet(), emptySet(), emptySet())
        if (!kb.grounded(a, whole)) return null
        return Answer(Kind.READ, lang, a, source = whole, grounded = true, modelText = a, stats = st)
    }

    private fun read(plan: Knowledge.Plan): Answer {
        val right = plan.hits[0]
        val (a, st) = readOnce(plan.question, kb.readerPassages(plan))
        var ok = kb.grounded(a, right)
        var b = ""
        var stats = st
        if (ok) {
            // A second reading with the passages in another order: the int8 reader sometimes takes
            // a wrong span from the right passage, and such a slip rarely repeats in both orders.
            val (b2, st2) = readOnce(plan.question, kb.readerPassages(plan, alt = true))
            b = b2
            ok = kb.grounded(b, right) && kb.agree(a, b)
            stats = AnuLMEngine.Stats(st.promptTokens + st2.promptTokens, st.prefillMs + st2.prefillMs,
                st.genTokens + st2.genTokens, st.decodeMs + st2.decodeMs)
        }
        return Answer(Kind.READ, plan.lang, if (ok) a else "", source = right, grounded = ok,
            modelText = a, checkText = b, stats = stats)
    }

    private fun free(q: String, lang: String, onPartial: (String) -> Unit, stop: () -> Boolean): Answer {
        val prompt = templates[lang]!!.replace("{q}", q)
        var lastUi = 0L
        var stopped = false
        val (out, st) = engine.generate(engine.tok.encode(prompt), maxNew = 200) { gen ->
            val txt = engine.tok.bytesToText(engine.tok.bytes(gen))
            val now = System.currentTimeMillis()
            if (now - lastUi > 60) { lastUi = now; onPartial(clean(txt)) }
            if (stop()) { stopped = true; true }
            else looping(gen) || txt.endsWith("Question:") || txt.endsWith("प्रश्न:")
        }
        val raw = clean(engine.tok.bytesToText(engine.tok.bytes(out)))
        // A bare command label ("unsupported", "answer", or an intent such as "cooking_recipe", seen on the
        // OPPO on 17 Dec) is no answer to a question: say so plainly instead.
        val txt = if (bareLabel(raw)) (if (lang == "hi") "यह मुझे नहीं पता।" else "I don't know that one.") else raw
        return Answer(Kind.FREE, lang, txt, modelText = raw, stats = st, stopped = stopped)
    }

    /** A word problem with calculator steps, the adapter on: "<<710 - 40 - 80=" -> 590 -> the answer.
     *  Null when the model writes no step and no number (the normal answer then runs). */
    private fun reason(q: String, lang: String): Answer? {
        val prompt = templates[lang]!!.replace("{q}", q)
        var stats: AnuLMEngine.Stats? = null
        val raw = engine.withAdapter(true) {
            CalcSteps.generate(prompt, question = q) { text ->
                val (out, st) = engine.generate(engine.tok.encode(text), maxNew = 60, temperature = 0f, repPenalty = 1.1f) { gen ->
                    val t = engine.tok.bytesToText(engine.tok.bytes(gen))
                    t.contains('\n') || (t.lastIndexOf("<<") > t.lastIndexOf(">>") && t.endsWith("="))
                }
                stats = st
                engine.tok.bytesToText(engine.tok.bytes(out))
            }
        }
        if (!raw.contains("<<") && raw.none { it.isDigit() }) return null
        val txt = CalcSteps.show(CalcSteps.copyFinal(raw))
        return Answer(Kind.FREE, lang, txt, modelText = raw, stats = stats)
    }

    /** The last 12 tokens are one short pattern (period 1-4) repeated: the model is stuck. */
    private fun looping(gen: List<Int>): Boolean {
        val n = 12
        if (gen.size < n) return false
        val tail = gen.subList(gen.size - n, gen.size)
        return (1..4).any { p -> (p until n).all { tail[it] == tail[it - p] } }
    }


    private fun clean(t: String) =
        t.substringBefore("\nQuestion:").substringBefore("\nप्रश्न:")
            .removeSuffix("Question:").removeSuffix("प्रश्न:").trim()
}

/** Exact arithmetic, because a 400M model cannot add: "What is 2+2?", "15% of 200", "200 का 15%". */
object Calc {
    private val pctOf = Regex("""(\d+(?:\.\d+)?)\s*%\s*(?:of|का|की|के|ka|ki)\s*(\d+(?:\.\d+)?)""", RegexOption.IGNORE_CASE)
    private val ofPct = Regex("""(\d+(?:\.\d+)?)\s*(?:का|की|के|ka|ki)\s*(\d+(?:\.\d+)?)\s*%""", RegexOption.IGNORE_CASE)
    private val expr = Regex("""[\d(][\d\s.+\-*/x×÷^()]*[\d)]""")

    fun solve(q: String): String? {
        pctOf.find(q)?.let { m -> return show("${m.groupValues[1]}% × ${m.groupValues[2]}",
            m.groupValues[1].toDouble() / 100 * m.groupValues[2].toDouble()) }
        ofPct.find(q)?.let { m -> return show("${m.groupValues[2]}% × ${m.groupValues[1]}",
            m.groupValues[2].toDouble() / 100 * m.groupValues[1].toDouble()) }
        for (m in expr.findAll(q)) {
            val e = m.value.trim()
            // Needs an operator between numbers; "1800-180-1551" (a helpline) is not a sum.
            val norm = e.replace(Regex("""(?<=[\d)])\s*[x×]\s*(?=[\d(])"""), "*").replace('÷', '/')
            if (!Regex("""\d\s*[+*/^]\s*[\d(]|\d\s+-\s+\d""").containsMatchIn(norm)) continue
            val v = try { Parser(norm).parse() } catch (_: Exception) { continue }
            if (v.isNaN() || v.isInfinite()) continue
            return show(e, v)
        }
        return null
    }

    private fun show(e: String, v: Double): String {
        val s = if (v == Math.rint(v) && kotlin.math.abs(v) < 1e15) v.toLong().toString()
                else "%.4f".format(v).trimEnd('0').trimEnd('.')
        // A sum of fractions ("1/2 + 1/8") answers as a fraction, as a class 6 copy writes it: 5/8 (0.625).
        if (v != Math.rint(v) && FRACTION.containsMatchIn(e)) fraction(v)?.let { return "$e = $it ($s)" }
        return "$e = $s"
    }

    private val FRACTION = Regex("""\d\s*/\s*\d""")

    /** [v] as n/d in lowest terms with d up to 1000, or null. */
    fun fraction(v: Double): String? {
        for (d in 2..1000) {
            val n = Math.rint(v * d)
            if (kotlin.math.abs(n / d - v) < 1e-9) return "${n.toLong()}/$d"
        }
        return null
    }

    class Parser(val s: String) {
        var i = 0
        fun parse(): Double { val v = sum(); ws(); if (i != s.length) throw IllegalArgumentException(); return v }
        private fun ws() { while (i < s.length && s[i] == ' ') i++ }
        private fun sum(): Double {
            var v = prod()
            while (true) { ws(); if (i < s.length && (s[i] == '+' || s[i] == '-')) { val op = s[i++]; val r = prod(); v = if (op == '+') v + r else v - r } else return v }
        }
        private fun prod(): Double {
            var v = pow()
            while (true) { ws(); if (i < s.length && (s[i] == '*' || s[i] == '/')) { val op = s[i++]; val r = pow(); v = if (op == '*') v * r else v / r } else return v }
        }
        private fun pow(): Double { val b = atom(); ws(); return if (i < s.length && s[i] == '^') { i++; Math.pow(b, pow()) } else b }
        private fun atom(): Double {
            ws()
            if (i < s.length && s[i] == '(') { i++; val v = sum(); ws(); if (i >= s.length || s[i] != ')') throw IllegalArgumentException(); i++; return v }
            if (i < s.length && s[i] == '-') { i++; return -atom() }
            val st = i
            while (i < s.length && (s[i].isDigit() || s[i] == '.')) i++
            return s.substring(st, i).toDouble()
        }
    }
}
