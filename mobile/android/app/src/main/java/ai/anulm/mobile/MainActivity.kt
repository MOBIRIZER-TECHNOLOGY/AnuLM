package ai.anulm.mobile

import android.app.Activity
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/**
 * AnuLM on the phone, fully offline. One screen: ask a question in English or Hindi,
 * the answer streams in, with tokens/second underneath.
 *
 * The model file (anulm.pte, ~400 MB) is not inside the APK. During development it is
 * pushed with adb to this app's external files folder (see MODEL_HELP).
 */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val ui = Handler(Looper.getMainLooper())
    private lateinit var log: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var status: TextView
    private lateinit var input: EditText
    private lateinit var send: Button
    private lateinit var test: Button
    private var engine: AnuLMEngine? = null
    private var kb: Knowledge? = null
    private var templates = mapOf("en" to "Question: {q}\nAnswer:", "hi" to "\u092A\u094D\u0930\u0936\u094D\u0928: {q}\n\u0909\u0924\u094D\u0924\u0930:")
    @Volatile private var busy = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildUi()
        // Android throttles a backgrounded or screen-off app; keep the screen on while it is open.
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setBusy(true)
        val bench = intent.getStringExtra("bench")
        if (bench != null) worker.execute { benchmark(bench, intent.getIntExtra("threads", 0)) }
        else if (intent.hasExtra("dump")) worker.execute { dumpLogits() }
        else worker.execute { load() }
    }

    /** adb shell am start ... --ez dump true : teacher-forces each golden answer and writes the
     *  phone's logits for those steps (top-8 plus the golden token's) to files/dump.json,
     *  so the PC can tell rounding from a real bug (mobile/compare_dump.py). */
    private fun dumpLogits() {
        val dir = getExternalFilesDir(null)!!
        val m = org.pytorch.executorch.Module.load(File(dir, intent.getStringExtra("file") ?: "anulm.pte").absolutePath,
            org.pytorch.executorch.Module.LOAD_MODE_MMAP, 4)
        m.loadMethod("forward")
        fun run(ids: LongArray, pos: Long): FloatArray = m.forward(
            org.pytorch.executorch.EValue.from(org.pytorch.executorch.Tensor.fromBlob(ids, longArrayOf(1, ids.size.toLong()))),
            org.pytorch.executorch.EValue.from(org.pytorch.executorch.Tensor.fromBlob(longArrayOf(pos), longArrayOf(1))))[0]
            .toTensor().dataAsFloatArray
        val cases = JSONArray(assets.open("golden.json").bufferedReader().readText())
        val out = JSONArray()
        for (c in 0 until cases.length()) {
            val case = cases.getJSONObject(c)
            val p = case.getJSONArray("prompt_ids").let { a -> LongArray(a.length()) { a.getLong(it) } }
            val g = case.getJSONArray("greedy_ids").let { a -> LongArray(a.length()) { a.getLong(it) } }
            val steps = JSONArray()
            var logits = run(p, 0)
            for (i in g.indices) {
                val top = logits.indices.sortedByDescending { logits[it] }.take(8)
                steps.put(JSONObject().put("top", JSONArray(top)).put("val", JSONArray(top.map { logits[it].toDouble() }))
                    .put("gold", logits[g[i].toInt()].toDouble()))
                logits = run(longArrayOf(g[i]), (p.size + i).toLong())
            }
            out.put(steps)
        }
        File(dir, (intent.getStringExtra("file") ?: "anulm.pte") + ".dump.json").writeText(out.toString())
        m.destroy()
        android.util.Log.i("AnuLMBench", "DUMP DONE")
    }

    /** adb shell am start -n ai.anulm.mobile/.MainActivity -e bench a.pte,b.pte --ei threads 4
     *  Times prefill and decode for each file (in the app's files dir); results go to logcat tag AnuLMBench. */
    private fun benchmark(files: String, threads: Int) {
        val dir = getExternalFilesDir(null)!!
        val sb = StringBuilder()
        for (name in files.split(",")) {
            try {
                val m = org.pytorch.executorch.Module.load(File(dir, name).absolutePath,
                    org.pytorch.executorch.Module.LOAD_MODE_MMAP, threads)
                m.loadMethod("forward")
                fun run(ids: LongArray, pos: Long) = m.forward(
                    org.pytorch.executorch.EValue.from(org.pytorch.executorch.Tensor.fromBlob(ids, longArrayOf(1, ids.size.toLong()))),
                    org.pytorch.executorch.EValue.from(org.pytorch.executorch.Tensor.fromBlob(longArrayOf(pos), longArrayOf(1))))
                val t0 = System.nanoTime()
                run(LongArray(64) { 300L + it }, 0)
                val prefill = (System.nanoTime() - t0) / 1e6
                for (i in 0 until 4) run(longArrayOf(400L), 64L + i)          // warm-up
                val t1 = System.nanoTime()
                val n = 32
                for (i in 0 until n) run(longArrayOf(400L + i), 68L + i)
                val ms = (System.nanoTime() - t1) / 1e6 / n
                m.destroy()
                val line = "%s threads=%d prefill64=%.0fms decode=%.1fms/tok (%.1f tok/s)".format(name, threads, prefill, ms, 1000 / ms)
                android.util.Log.i("AnuLMBench", line); sb.append(line).append('\n')
            } catch (e: Throwable) {
                android.util.Log.e("AnuLMBench", "$name failed: $e"); sb.append("$name failed: $e\n")
            }
        }
        android.util.Log.i("AnuLMBench", "DONE")
        post { status.text = "Benchmark\n$sb" }
    }

    private fun modelFile() = File(getExternalFilesDir(null), "anulm.pte")

    private fun load() {
        try {
            val tok = BpeTokenizer(assets.open("tokenizer.json").bufferedReader().readText())
            kb = Knowledge(assets.open("knowledge.json").bufferedReader().readText())
            val f = modelFile()
            if (!f.exists()) {
                post { status.text = "Model not found.\n\nPush it from the PC:\nadb push anulm_omni_8da8w.pte ${f.absolutePath}\n\nthen reopen the app." }
                return
            }
            File(f.parentFile, "anulm.json").takeIf { it.exists() }?.let {
                val t = JSONObject(it.readText()).getJSONObject("templates")
                templates = mapOf("en" to t.getString("en"), "hi" to t.getString("hi"))
            }
            val t0 = System.currentTimeMillis()
            engine = AnuLMEngine(f.absolutePath, tok)
            val ms = System.currentTimeMillis() - t0
            post {
                status.text = "AnuLM-Omni-400M (4/8-bit) loaded in ${ms} ms \u00B7 ${f.length() / 1_000_000} MB \u00B7 " +
                    "${kb?.passages?.size ?: 0} checked passages \u00B7 offline"
                setBusy(false)
            }
        } catch (e: Throwable) {
            post { status.text = "Load failed: $e" }
        }
    }

    private fun isHindi(s: String) = s.any { it in '\u0900'..'\u097F' }

    private fun ask() {
        val q = input.text.toString().trim()
        val eng = engine ?: return
        if (q.isEmpty() || busy) return
        input.setText("")
        bubble(q, user = true)
        val answer = bubble("\u2026", user = false)
        val meta = small("")
        setBusy(true)
        val k = kb
        val plan = k?.plan(q)
        if (k != null && plan != null && plan.mode == "card") {
            // A safety topic (PIN/OTP, emergencies, first aid...): show the checked text itself.
            val lab = k.labels.getJSONObject(plan.lang)
            answer.text = lab.getString("card") + "\n\n" + plan.hits.joinToString("\n\n") { it.text }
            meta.text = "checked passage: " + plan.hits.joinToString(", ") { it.id } + " \u00B7 nothing generated"
            setBusy(false); scrollDown()
            return
        }
        if (k != null && plan != null && plan.mode == "read") {
            worker.execute { readAnswer(eng, k, plan, answer, meta) }
            return
        }
        worker.execute {
            try {
                val prompt = templates[if (isHindi(q)) "hi" else "en"]!!.replace("{q}", q)
                val ids = eng.tok.encode(prompt)
                var lastUi = 0L
                val (out, st) = eng.generate(ids, maxNew = 256) { gen ->
                    val now = System.currentTimeMillis()
                    // Decode once per token; the UI refresh is throttled to ~12 Hz.
                    val txt = eng.tok.bytesToText(eng.tok.bytes(gen))
                    if (now - lastUi > 80) {
                        lastUi = now
                        val shown = txt.trimStart()
                        post { answer.text = shown; scrollDown() }
                    }
                    // A tuned model ends with EOS; if it runs on into a new question, stop there.
                    txt.endsWith("Question:") || txt.endsWith("\u092A\u094D\u0930\u0936\u094D\u0928:")
                }
                var txt = eng.tok.bytesToText(eng.tok.bytes(out))
                txt = txt.substringBefore("\nQuestion:").substringBefore("\n\u092A\u094D\u0930\u0936\u094D\u0928:").trim()
                val warn = kb?.labels?.getJSONObject(if (isHindi(q)) "hi" else "en")?.getString("free")
                post {
                    answer.text = if (warn != null) "$txt\n\n\u26A0 $warn" else txt
                    meta.text = "prompt ${st.promptTokens} tok in ${st.prefillMs} ms \u00B7 " +
                        "%d tok at %.1f tok/s".format(st.genTokens, st.tokPerSec)
                    setBusy(false); scrollDown()
                }
            } catch (e: Throwable) {
                post { answer.text = "Error: $e"; setBusy(false) }
            }
        }
    }

    /** Read mode: the model reads three passages (greedy, no repetition penalty: the answer is
     *  copied from the prompt). Its short answer is shown only if grounded in the matched
     *  passage; the passage itself is always shown under it. */
    private fun readAnswer(eng: AnuLMEngine, k: Knowledge, plan: Knowledge.Plan, answer: TextView, meta: TextView) {
        try {
            val right = plan.hits[0]
            val ids = eng.tok.encode(k.readPrompt(plan.question, k.readerPassages(plan)))
            val (out, st) = eng.generate(ids, maxNew = 48, temperature = 0f, repPenalty = 1f) { gen ->
                eng.tok.bytesToText(eng.tok.bytes(gen)).contains("\n")
            }
            val txt = eng.tok.bytesToText(eng.tok.bytes(out)).substringBefore("\n").trim()
            val ok = k.grounded(txt, right)
            val lab = k.labels.getJSONObject(plan.lang)
            val src = lab.getString("source") + ": " + right.title + ". " + right.text
            post {
                answer.text = if (ok) "$txt\n\n$src" else src
                meta.text = "passage ${right.id} \u00B7 model answer " + (if (ok) "grounded" else "dropped: \"$txt\"") +
                    " \u00B7 prompt ${st.promptTokens} tok in ${st.prefillMs} ms \u00B7 %d tok at %.1f tok/s".format(st.genTokens, st.tokPerSec)
                setBusy(false); scrollDown()
            }
        } catch (e: Throwable) {
            post { answer.text = "Error: $e"; setBusy(false) }
        }
    }

    /** Checks the tokenizer and the whole .pte on this phone's CPU against the PC
     *  (golden.json, made by mobile/check_pte.py --golden): fed the PC's greedy answer,
     *  the phone must pick the same next word at every step where the PC's top-2 margin
     *  is at least NEAR_TIE. */
    private val NEAR_TIE = 0.5
    private fun selfTest() {
        val eng = engine ?: return
        if (busy) return
        setBusy(true)
        val line = small("Self-test running\u2026")
        worker.execute {
            val sb = StringBuilder()
            var pass = 0
            val cases = JSONArray(assets.open("golden.json").bufferedReader().readText())
            for (i in 0 until cases.length()) {
                val c = cases.getJSONObject(i)
                val want = c.getJSONArray("prompt_ids").let { a -> IntArray(a.length()) { a.getInt(it) } }
                val got = eng.tok.encode(c.getString("prompt"))
                val tokOk = want.contentEquals(got)
                val gold = c.getJSONArray("greedy_ids").let { a -> List(a.length()) { a.getInt(it) } }
                val margins = c.optJSONArray("margins")
                val (picks, tps) = eng.argmaxUnderTeacher(got, gold)
                // The phone's int8 kernels round differently from the PC's simulation, so a
                // different pick is allowed only where the PC was nearly undecided.
                var same = 0; var badFlips = 0
                for (j in gold.indices) {
                    if (picks[j] == gold[j]) same++
                    else if (margins == null || margins.getDouble(j) >= NEAR_TIE) badFlips++
                }
                val genOk = badFlips == 0
                if (tokOk && genOk) pass++
                sb.append("${i + 1}. tokenizer ${if (tokOk) "OK" else "DIFFERS"}, " +
                    "same next word ${same}/${gold.size}" +
                    (if (badFlips > 0) ", $badFlips CLEAR DISAGREEMENTS" else "") +
                    "  (%.1f tok/s)\n".format(tps))
            }
            kb?.selfTest()?.let { (ok, total, fail) ->
                sb.append("Knowledge pack: $ok/$total plans match the PC" + (if (fail.isNotEmpty()) " (first miss: $fail)" else "") + "\n")
            }
            post { line.text = "Self-test $pass/${cases.length()} passed\n$sb"; setBusy(false); scrollDown() }
        }
    }

    // ---------------------------------------------------------------- UI plumbing
    private fun buildUi() {
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 48, 24, 24) }
        root.addView(TextView(this).apply {
            text = "AnuLM \u00B7 India-first, on-device"; textSize = 20f; setTypeface(null, Typeface.BOLD)
        })
        status = TextView(this).apply { text = "Loading model\u2026"; textSize = 13f; setTextColor(Color.DKGRAY) }
        root.addView(status)
        log = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll = ScrollView(this).apply { addView(log) }
        root.addView(scroll, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        input = EditText(this).apply { hint = "Ask in English or \u0939\u093F\u0902\u0926\u0940\u2026"; maxLines = 4 }
        send = Button(this).apply { text = "Ask"; setOnClickListener { ask() } }
        test = Button(this).apply { text = "Test"; setOnClickListener { selfTest() } }
        row.addView(input, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        row.addView(send); row.addView(test)
        root.addView(row)
        setContentView(root)
    }

    private fun bubble(text: String, user: Boolean): TextView {
        val tv = TextView(this).apply {
            this.text = text; textSize = 16f; setPadding(24, 16, 24, 16)
            setBackgroundColor(if (user) Color.rgb(225, 236, 255) else Color.rgb(240, 240, 240))
            setTextIsSelectable(true)
        }
        val lp = LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply {
            topMargin = 16; gravity = if (user) Gravity.END else Gravity.START
        }
        log.addView(tv, lp); scrollDown()
        return tv
    }

    private fun small(text: String) = TextView(this).apply {
        this.text = text; textSize = 12f; setTextColor(Color.GRAY)
        log.addView(this)
    }

    private fun setBusy(b: Boolean) {
        busy = b; send.isEnabled = !b && engine != null; test.isEnabled = !b && engine != null
    }

    private fun scrollDown() = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
    private fun post(r: () -> Unit) { ui.post(r) }

    override fun onDestroy() { engine?.close(); super.onDestroy() }
}
