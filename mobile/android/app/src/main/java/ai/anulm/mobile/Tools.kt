package ai.anulm.mobile

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.Uri
import android.provider.AlarmClock
import android.provider.CalendarContract
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

/**
 * Runs one [Agent.Step]. Two kinds of tool:
 *
 *  - Hand-off tools (alarm, timer, reminder, call, SMS) open Android's own screen, filled in; the
 *    person checks it and taps there. The app holds no CALL_PHONE or SEND_SMS permission, so it
 *    cannot place a call or send a message itself, whatever the model or a prompt says.
 *  - Local tools (torch, volume, time, calculator, notes) change nothing outside this phone and
 *    nothing that cannot be undone; they run at once. A saved note has an Undo.
 */
object Tools {
    /** Past chats as diary lines (StudyMemory, set by the app): search_chats reads them first. */
    @Volatile var chatMemory: StudyMemory? = null

    val HANDOFF = setOf("set_alarm", "set_timer", "set_reminder", "call", "send_sms", "send_email")

    data class Result(val ok: Boolean, val text: String, val value: String? = null)

    private fun hi(lang: String) = lang == "hi"

    fun timeText(t: Agent.Time?, lang: String): String {
        if (t == null) return ""
        t.inSec?.let { return if (hi(lang)) duration(it, lang) + " बाद" else "in " + duration(it, lang) }
        val day = if (t.day == 1) (if (hi(lang)) "कल " else "tomorrow ") else ""
        return if (t.h == null) day.trim() else day + "%d:%02d".format(t.h, t.m)
    }

    /** What the action card says before anything runs. */
    /** The person named, when the model copied one ("call सुनीता"): the dialler still needs the number. */
    private fun who(a: Map<String, Any?>): String = (a["contact"] as String?)?.takeIf { it.isNotBlank() }?.let { "$it " } ?: ""

    fun describe(s: Agent.Step, lang: String): String {
        val a = s.args
        val h = hi(lang)
        // Never the bare label: a lone unsupported step became the whole reply and was read aloud as "unsupported".
        if (s.kind == "unsupported" || s.tool == "unsupported")
            return if (s.why == "conditional") (if (h) "शर्त पर काम नहीं हो सकता: ${s.q}" else "Can't wait for a condition: ${s.q}")
                   else if (h) "यह ऑफ़लाइन नहीं हो सकता: ${s.q}" else "Can't do this offline: ${s.q}"
        return when (s.tool) {
            "set_alarm" -> (if (h) "अलार्म " else "Alarm ") + timeText(a["time"] as Agent.Time?, lang).ifEmpty { if (h) "(समय चुनें)" else "(choose a time)" }
            "set_timer" -> (if (h) "टाइमर " else "Timer ") + ((a["seconds"] as Int?)?.let { duration(it, lang) } ?: if (h) "(समय चुनें)" else "(choose a length)")
            "set_reminder" -> (if (h) "याद दिलाना: " else "Reminder: ") + (a["text"] as String).ifEmpty { "…" } +
                timeText(a["when"] as Agent.Time?, lang).let { if (it.isEmpty()) "" else " · $it" }
            "call" -> (if (h) "कॉल " else "Call ") + who(a) + ((a["number"] as String?) ?: if (h) "(नंबर डालें)" else "(enter the number)")
            "send_sms" -> (if (h) "मैसेज " else "Message ") + who(a) + ((a["number"] as String?) ?: "…") + ": " +
                ((a["text"] as String?) ?: "").ifEmpty { "…" }
            "send_email" -> (if (h) "ईमेल " else "Email ") + (a["to"] as String).ifEmpty { (a["contact"] as? String).orEmpty().ifEmpty { if (h) "(पता चुनें)" else "(choose who)" } } +
                listOf(a["subject"] as String, a["text"] as String).filter { it.isNotEmpty() }.joinToString(" · ").let { if (it.isEmpty()) "" else ": $it" }
            "flashlight" -> if (a["on"] == true) (if (h) "टॉर्च चालू" else "Torch on") else (if (h) "टॉर्च बंद" else "Torch off")
            "volume" -> when (a["direction"]) { "mute" -> if (h) "आवाज़ बंद" else "Mute"; "down" -> if (h) "आवाज़ कम" else "Volume down"; else -> if (h) "आवाज़ ज़्यादा" else "Volume up" }
            "datetime" -> if (h) "समय और तारीख" else "Time and date"
            "calculator" -> if (h) "हिसाब" else "Calculate"
            "add_note" -> (a["text"] as String).let { t -> if (t.isEmpty()) (if (h) "नोट" else "Note") else (if (h) "नोट: " else "Note: ") + t }
            "show_notes" -> (a["query"] as? String).orEmpty().let { q -> if (q.isEmpty()) (if (h) "आपके नोट्स" else "Your notes")
                else if (h) "\"$q\" वाले नोट्स" else "Notes about \"$q\"" }
            "save_contact" -> (if (h) "नंबर याद रखना: " else "Keep the number: ") + listOf(a["name"] as String, a["number"] as String).filter { it.isNotEmpty() }.joinToString(" · ")
            "search_chats" -> (a["query"] as? String).orEmpty().let { q -> if (q.isEmpty()) (if (h) "पिछली बातचीत" else "Past chats")
                else if (h) "पिछली बातचीत में \"$q\"" else "Past chats about \"$q\"" }
            else -> s.tool ?: ""
        }
    }

    /** What a step changes and whether it can be taken back, in plain words, for a plan shown before it runs. */
    fun undoNote(s: Agent.Step, lang: String): String {
        val h = hi(lang)
        return when (s.tool) {
            "add_note" -> if (h) "फ़ोन पर नोट सेव होगा · वापस ले सकते हैं" else "Saves a note on this phone · can undo"
            "save_contact" -> if (h) "नाम और नंबर सिर्फ़ इसी फ़ोन पर रहेंगे · वापस ले सकते हैं" else "Keeps the name and number on this phone only · can undo"
            "set_reminder" -> if (h) "याद दिलाना लगेगा · बाद में रद्द कर सकते हैं" else "Sets a reminder · can cancel later"
            "set_alarm", "set_timer" -> if (h) "घड़ी ऐप खुलेगा · वहीं बदल या हटा सकते हैं" else "Opens the Clock app · change or delete it there"
            "call" -> if (h) "डायलर खुलेगा · कॉल आप खुद लगाएँगे" else "Opens the dialler · you place the call"
            "send_sms", "send_email" -> if (h) "ड्राफ़्ट खुलेगा · भेजना आपके हाथ में" else "Opens a draft · you decide to send"
            "flashlight", "volume" -> if (h) "तुरंत होगा · फिर से बदल सकते हैं" else "Happens at once · can switch back"
            else -> if (h) "सिर्फ़ जानकारी दिखाएगा" else "Only shows information"
        }
    }

    /** The button on a hand-off card. */
    fun button(s: Agent.Step, lang: String): String = if (hi(lang)) when (s.tool) {
        "set_alarm" -> "घड़ी में लगाएँ"; "set_timer" -> "टाइमर खोलें"; "set_reminder" -> "रिमाइंडर लगाएँ"
        "call" -> "डायलर खोलें"; "send_sms" -> "मैसेज ऐप खोलें"; "send_email" -> "ईमेल ऐप खोलें"; else -> "करें"
    } else when (s.tool) {
        "set_alarm" -> "Set in Clock"; "set_timer" -> "Open timer"; "set_reminder" -> "Set reminder"
        "call" -> "Open dialler"; "send_sms" -> "Open Messages"; "send_email" -> "Open mail app"; else -> "Do it"
    }

    fun duration(sec: Int, lang: String): String {
        val h = sec / 3600; val m = sec % 3600 / 60; val s = sec % 60
        val parts = ArrayList<String>()
        if (h > 0) parts += if (hi(lang)) "$h घंटे" else "$h h"
        if (m > 0) parts += if (hi(lang)) "$m मिनट" else "$m min"
        if (s > 0) parts += if (hi(lang)) "$s सेकंड" else "$s s"
        return parts.joinToString(" ")
    }

    /** The Intent a hand-off tool opens. Never ACTION_CALL: the dialler waits for the person. */
    fun intentFor(s: Agent.Step, now: Calendar = Calendar.getInstance()): Intent {
        val a = s.args
        return when (s.tool) {
            "set_alarm" -> Intent(AlarmClock.ACTION_SET_ALARM).apply {
                val t = a["time"] as Agent.Time?
                if (t?.inSec != null) {                    // "in two hours": the clock time then
                    val c = (now.clone() as Calendar).apply { add(Calendar.SECOND, t.inSec) }
                    putExtra(AlarmClock.EXTRA_HOUR, c.get(Calendar.HOUR_OF_DAY)); putExtra(AlarmClock.EXTRA_MINUTES, c.get(Calendar.MINUTE))
                } else t?.h?.let { putExtra(AlarmClock.EXTRA_HOUR, it); putExtra(AlarmClock.EXTRA_MINUTES, t.m) }
                putExtra(AlarmClock.EXTRA_MESSAGE, "AnuLM")
                putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            }
            "set_timer" -> Intent(AlarmClock.ACTION_SET_TIMER).apply {
                (a["seconds"] as Int?)?.let { putExtra(AlarmClock.EXTRA_LENGTH, it) }
                putExtra(AlarmClock.EXTRA_MESSAGE, "AnuLM")
                putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            }
            "set_reminder" -> Intent(Intent.ACTION_INSERT, CalendarContract.Events.CONTENT_URI).apply {
                putExtra(CalendarContract.Events.TITLE, (a["text"] as String).ifEmpty { "Reminder" })
                val t = a["when"] as Agent.Time?
                if (t != null) {
                    if (t.h == null && t.inSec == null) putExtra(CalendarContract.EXTRA_EVENT_ALL_DAY, true)
                    val at = reminderMillis(t, now)
                    putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, at)
                    putExtra(CalendarContract.EXTRA_EVENT_END_TIME, at + 30 * 60_000L)
                }
            }
            "call" -> Intent(Intent.ACTION_DIAL, Uri.parse("tel:" + ((a["number"] as String?) ?: "")))
            "send_sms" -> Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:" + ((a["number"] as String?) ?: ""))).apply {
                putExtra("sms_body", a["text"] as String)
            }
            // A draft in the person's own mail app: they choose the account, check it and press send.
            "send_email" -> {
                val to = a["to"] as String; val subject = a["subject"] as String; val body = a["text"] as String
                val query = listOf("subject" to subject, "body" to body).filter { it.second.isNotEmpty() }
                    .joinToString("&") { "${it.first}=${Uri.encode(it.second)}" }
                Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:" + Uri.encode(to, "@.+-_") + if (query.isEmpty()) "" else "?$query")).apply {
                    if (to.isNotEmpty()) putExtra(Intent.EXTRA_EMAIL, arrayOf(to))
                    if (subject.isNotEmpty()) putExtra(Intent.EXTRA_SUBJECT, subject)
                    if (body.isNotEmpty()) putExtra(Intent.EXTRA_TEXT, body)
                }
            }
            else -> throw IllegalArgumentException("not a hand-off tool: ${s.tool}")
        }
    }

    /** When a reminder is due: the given day and time; "at 5 pm" said after 5 pm means tomorrow;
     *  a day with no time ("tomorrow") means 9:00 that day. */
    fun reminderMillis(t: Agent.Time, now: Calendar = Calendar.getInstance()): Long {
        t.inSec?.let { return now.timeInMillis / 1000 * 1000 + it * 1000L }
        val c = now.clone() as Calendar
        c.add(Calendar.DAY_OF_YEAR, t.day)
        c.set(Calendar.HOUR_OF_DAY, t.h ?: 9); c.set(Calendar.MINUTE, if (t.h == null) 0 else t.m)
        c.set(Calendar.SECOND, 0); c.set(Calendar.MILLISECOND, 0)
        if (t.day == 0 && !c.after(now)) c.add(Calendar.DAY_OF_YEAR, 1)
        return c.timeInMillis
    }

    /** A call or SMS to a name with no number: the number from memory (saved people, then the phone's
     *  contacts if allowed), or the step as it was. */
    fun withNumber(ctx: Context, s: Agent.Step): Pair<Agent.Step, Memory.Person?> {
        if (s.tool !in setOf("call", "send_sms") || !(s.args["number"] as String?).isNullOrEmpty()) return s to null
        val name = (s.args["contact"] as String?).orEmpty()
        if (name.isBlank()) return s to null
        val p = runCatching { Memory.resolve(ctx, name) }.getOrNull() ?: return s to null
        return s.copy(args = s.args + ("number" to p.number)) to p
    }

    fun open(ctx: Context, s0: Agent.Step, lang: String): Result = try {
        val (s, found) = withNumber(ctx, s0)
        ctx.startActivity(intentFor(s).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        val who = found?.let { " (${it.name}: ${it.number})" } ?: ""
        Result(true, (if (hi(lang)) "खोला — वहाँ जाँचकर पूरा करें" else "Opened — check it there and finish") + who)
    } catch (e: ActivityNotFoundException) {
        if (s0.tool == "set_reminder") remindInApp(ctx, s0, lang)     // no calendar app: the app's own reminder
        else Result(false, if (hi(lang)) "इस फ़ोन पर इसके लिए कोई ऐप नहीं मिला" else "No app on this phone can do this")
    } catch (e: SecurityException) {
        Result(false, if (hi(lang)) "फ़ोन ने अनुमति नहीं दी" else "The phone did not allow it")
    }

    private fun remindInApp(ctx: Context, s: Agent.Step, lang: String): Result {
        val h = hi(lang)
        val t = s.args["when"] as Agent.Time?
            ?: return Result(false, if (h) "समय नहीं बताया — जैसे \"शाम 5 बजे याद दिलाना…\"" else "No time given — say e.g. \"remind me at 5 pm to…\"")
        val text = (s.args["text"] as String).ifEmpty { if (h) "याद दिलाना" else "Reminder" }
        val at = reminderMillis(t)
        val item = Reminders.add(ctx, text, at)
        val whenText = SimpleDateFormat("EEE d MMM, h:mm a", if (h) Locale.forLanguageTag("hi-IN") else Locale.forLanguageTag("en-IN")).format(Date(at))
        return Result(true, (if (h) "याद दिलाऊँगा: $whenText (10 मिनट तक बाद में भी आ सकता है)"
                             else "I'll remind you: $whenText (may arrive up to 10 minutes late)"), item.id.toString())
    }

    /** A local tool, run at once. [input] is the previous step's value, for "add it to my notes". */
    fun runLocal(ctx: Context, s: Agent.Step, lang: String, input: String? = null): Result {
        val h = hi(lang)
        return try { when (s.tool) {
            "flashlight" -> {
                val cm = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
                val id = cm.cameraIdList.firstOrNull { cm.getCameraCharacteristics(it).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true }
                    ?: return Result(false, if (h) "इस फ़ोन में टॉर्च नहीं मिली" else "This phone has no torch")
                cm.setTorchMode(id, s.args["on"] == true)
                Result(true, if (s.args["on"] == true) (if (h) "टॉर्च चालू है" else "Torch is on") else (if (h) "टॉर्च बंद है" else "Torch is off"))
            }
            "volume" -> {
                val am = ctx.getSystemService(Context.AUDIO_SERVICE) as AudioManager
                val dir = when (s.args["direction"]) { "mute" -> AudioManager.ADJUST_MUTE; "down" -> AudioManager.ADJUST_LOWER; else -> AudioManager.ADJUST_RAISE }
                am.adjustStreamVolume(AudioManager.STREAM_MUSIC, dir, AudioManager.FLAG_SHOW_UI)
                Result(true, describe(s, lang))
            }
            "datetime" -> {
                val loc = if (h) Locale.forLanguageTag("hi-IN") else Locale.forLanguageTag("en-IN")
                val t = SimpleDateFormat(if (h) "h:mm a, EEEE, d MMMM yyyy" else "h:mm a, EEEE d MMMM yyyy", loc).format(Date())
                Result(true, t, t)
            }
            "calculator" -> {
                val r = Calc.solve(s.args["expr"] as String)
                if (r == null) Result(false, if (h) "हिसाब समझ नहीं आया" else "Could not read the sum")
                else Result(true, r, r.substringAfterLast("= ").trim())
            }
            "add_note" -> {
                val text = (s.args["text"] as String).ifEmpty { input ?: "" }.trim()
                if (text.isEmpty()) Result(false, if (h) "क्या लिखूँ? नोट खाली है" else "What should the note say? It is empty")
                else { Notes(ctx).add(text); Result(true, (if (h) "नोट सेव हुआ: " else "Saved to notes: ") + text, text) }
            }
            "show_notes" -> {
                val n = Notes(ctx).all()
                val q = (s.args["query"] as? String).orEmpty()
                if (n.isEmpty()) Result(true, if (h) "अभी कोई नोट नहीं है" else "No notes yet")
                else if (q.isNotEmpty()) {                 // a search: the matching notes, best first
                    val hits = NotesSearch.search(n, q)
                    if (hits.isEmpty()) Result(true, if (h) "\"$q\" वाला कोई नोट नहीं मिला" else "No note about \"$q\"")
                    else Result(true, hits.joinToString("\n") { "• " + it.text }, hits.first().text)
                }
                else Result(true, n.takeLast(20).reversed().joinToString("\n") { "• " + it.text })
            }
            "save_contact" -> {
                val name = (s.args["name"] as String?).orEmpty().trim(); val number = (s.args["number"] as String?).orEmpty()
                if (name.isEmpty() || number.isEmpty()) Result(false, if (h) "नाम और नंबर दोनों बताइए" else "Say both the name and the number")
                else { People(ctx).add(name, number); Result(true, (if (h) "याद रखा: " else "Kept: ") + "$name · $number", "$name\t$number") }
            }
            "search_chats" -> {
                val q = (s.args["query"] as? String).orEmpty()
                // Past chats in the phone's memory: by date ("yesterday") and by meaning; the chat files otherwise.
                val byMemory = chatMemory?.let { m -> runCatching {
                    m.pastChats(s.q, q.split(' ').filter { it.isNotBlank() }.ifEmpty { Memory.chatQuery(s.q) }, h) }.getOrNull() }
                if (byMemory != null) return Result(true, byMemory, byMemory.lineSequence().drop(1).firstOrNull()?.substringAfter(": ")?.trim())
                val hits = Memory.searchChats(Memory.savedChats(ctx), q.ifEmpty { s.q })
                val fmt = SimpleDateFormat("d MMM", if (h) Locale.forLanguageTag("hi-IN") else Locale.forLanguageTag("en-IN"))
                if (hits.isEmpty()) Result(true, if (q.isEmpty()) (if (h) "अभी कोई पुरानी बातचीत नहीं है" else "No past chats yet")
                    else if (h) "पिछली बातचीत में \"$q\" नहीं मिला" else "Nothing about \"$q\" in past chats")
                else Result(true, hits.joinToString("\n") { "• " + fmt.format(Date(it.at)) + ": " + it.question +
                    (if (it.answer.isNotBlank()) " — " + it.answer.replace(Regex("""\s+"""), " ").take(90) else "") }, hits.first().question)
            }
            else -> Result(false, "unknown tool ${s.tool}")
        } } catch (e: Exception) {
            Result(false, (if (h) "नहीं हो पाया: " else "Could not do it: ") + (e.message ?: e.javaClass.simpleName))
        }
    }
}

/** Notes kept in the app's private storage (not shared, removed with the app). */
class Notes(ctx: Context) {
    data class Note(val text: String, val at: Long)

    private val f = File(ctx.filesDir, "notes.json")

    @Synchronized fun all(): List<Note> = try {
        val a = JSONArray(f.readText())
        List(a.length()) { a.getJSONObject(it).let { o -> Note(o.getString("text"), o.getLong("at")) } }
    } catch (_: Exception) { emptyList() }

    @Synchronized fun add(text: String) = save(all() + Note(text, System.currentTimeMillis()))

    /** Undo: removes the most recent note with this text. */
    @Synchronized fun removeLast(text: String) {
        val n = all().toMutableList()
        val i = n.indexOfLast { it.text == text }
        if (i >= 0) { n.removeAt(i); save(n) }
    }

    private fun save(n: List<Note>) {
        val a = JSONArray()
        n.forEach { a.put(JSONObject().put("text", it.text).put("at", it.at)) }
        val tmp = File(f.parentFile, "notes.json.tmp")
        tmp.writeText(a.toString())
        tmp.renameTo(f)                            // atomic: a crash never leaves half a file
    }
}
