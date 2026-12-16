package ai.anulm.mobile

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.provider.ContactsContract
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Memory of contacts, facts and past chats (memory audit 2026-12-15). The same rules as
 * mobile/agent/memory.py; MemoryTest.kt and tests/test_memory.py check the same cases.
 *
 * Everything stays on the phone (the internet is used only for the model download). Saved people are in the app's
 * private people.json; the phone's own contacts are read only, and only after the person allows it.
 *
 * - save_contact {name, number}: "remember Ravi's number is 98765 43210", "रवि का नंबर 9876543210 सेव करो".
 * - "remember that X" / "याद रखना कि X": a note with X (notes search finds it later).
 * - search_chats {query}: "what did I ask about the PAN card last time", "पिछली बातचीत में बिजली बिल ढूँढो".
 * - resolve(name): a call or SMS to a name without a number finds it: saved people first, then the
 *   phone's contacts ("रवि" ~ "Ravi Kumar", "मम्मी" ~ "Maa").
 */
object Memory {
    private const val NUM = """(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}"""

    val SAVE_CONTACT = Regex("""^(?=.*(?:\bnumber\b|नंबर|\bno\.?\s))(?=.*$NUM)""" +
        """(?=.*(?:\b(?:remember|save|store)\b|सेव|सहेज|याद\s*(?:रख|कर)|\byaad\s*(?:rakh|kar)))""" +
        """|\bsave\s+$NUM\s+as\s+\w+""")
    val REMEMBER = Regex("""\bremember\s+(that|this)\b|\bremember\s*:|\bkeep\s+in\s+mind\s+(that\b)?""" +
        """|याद\s*(रखना|रखो|रख\s*लो|रख\s*लेना|रखें)|\byaad\s*(rakhna|rakho|rakh\s*lo|rakh\s*lena|rakhen)\b""")
    val CHATS = Regex("""\bwhat\s+did\s+(i|we)\s+(ask|say|talk|discuss)\w*|\b(did|have)\s+we\s+(talk|discuss|spoke|spoken|talked)\w*""" +
        """|\b(find|search|show)\b.*\b(chats?|conversations?)\b|\blast\s+time\s+(i|we)\s+(asked|talked|discussed)\b""" +
        """|पिछली\s+(बार|बातचीत|चैट)|पुरानी\s+(चैट|बातचीत)|पहले\s.*(पूछा|बात\s+की)\s+थ""" +
        """|\bpichh?li\s+(baar|bar|baatcheet|batcheet|chat)\b|\bpurani\s+(chat|baatcheet|batcheet)\b""" +
        """|\bpehle\b.*\b(pucha|poocha|puchha|puchhaa|baat\s+ki)\s+th""")

    private fun words(s: String) = s.trim().split(Regex("""\s+""")).filter { it.isNotEmpty() }.toSet()
    private val NAME_STOP = words("""remember save store please the my that this is a an and number phone mobile no as of to in
        yaad rakho rakhna rakh lo karo kar do lo mera meri mere ka ki ke hai please zara anulm
        याद रखो रखना रख लो करो कर दो सेव मेरा मेरी मेरे का की के है नंबर फोन मोबाइल कृपया जरा अनुलम""")
    private val CHAT_STOP = words("""ask asked say said talk talked discuss discussed spoke spoken chat chats conversation
        conversations previous past old last time earlier before we us you
        पिछली बार बातचीत पूछा बात की पहले पुरानी चैट था थी थे
        pichhli pichli baar bar baatcheet batcheet pucha poocha puchha baat ki pehle purani chat tha thi""")

    /** Family words: each spelling to one word, so "मम्मी" finds a contact saved as "Mummy" or "Maa". */
    private val FAMILY: Map<String, String> = mapOf(
        "mother" to "mummy mumma mummi mom mommy maa ma mother mata mataji amma ammi मम्मी मम्मा माँ मां माता माताजी अम्मा अम्मी",
        "father" to "papa pappa dad daddy father pita pitaji abba baba पापा पिता पिताजी अब्बा बाबा",
        "brother" to "bhai bhaiya bhaiyya brother bro भाई भैया",
        "sister" to "didi di sister behen bahen behan दीदी बहन",
        "wife" to "wife patni biwi पत्नी बीवी",
        "husband" to "husband pati पति",
        "grandmother" to "dadi nani grandma दादी नानी",
        "grandfather" to "dada nana grandpa दादा नाना",
    ).flatMap { (k, ws) -> words(ws).map { it to k } }.toMap()

    private fun fold(s: String) = Agent.fold(s)
    private fun digits(s: String) = s.replace(Regex("""[\s-]"""), "")

    /** {name, number} of a save_contact request ("" where not found). */
    fun contactArgs(q: String): Map<String, Any?> {
        val f = fold(q)
        val number = Regex(NUM).find(f)?.value?.let(::digits) ?: ""
        var name = ""
        val pats = listOf(
            Regex("""\bsave\s+$NUM\s+as\s+(.+)$""") to false,
            Regex("""(\S+(?:\s+\S+)?)'s\s+(?:phone\s+|mobile\s+)?(?:number|no\b)""") to true,
            Regex("""(\S+(?:\s+\S+)?)\s+(?:का|ka|ki|की)\s+(?:मोबाइल\s+|फोन\s+|mobile\s+|phone\s+)?(?:नंबर|number)""") to true,
            Regex("""\b(?:number|no\.?)\s+of\s+(\S+(?:\s+\S+)?)""") to false)
        for ((rx, last) in pats) {
            val m = rx.find(f) ?: continue
            val ws = Regex("""[\wऀ-ॿ]+""").findAll(m.groupValues[1]).map { it.value }
                .filter { it !in NAME_STOP && !it.all(Char::isDigit) }.toList()
            name = (if (last) ws.takeLast(2) else ws.take(2)).joinToString(" ")
            if (name.isNotEmpty()) break
        }
        if (name.isNotEmpty()) {                       // the name as the person wrote it (their capitals)
            val k = q.lowercase().indexOf(name)
            if (k >= 0) name = q.substring(k, k + name.length)
        }
        return mapOf("name" to name, "number" to number)
    }

    /** The fact of "remember that X" / "याद रखना कि X" / "X yaad rakhna". */
    fun rememberText(q: String): String {
        val m = Regex(REMEMBER.pattern, RegexOption.IGNORE_CASE).find(q) ?: return ""
        val after = q.substring(m.range.last + 1).replace(Regex("""^\s*(?:that|कि|ki)\b\s*|^\s*कि\s*""", RegexOption.IGNORE_CASE), "")
            .trim(' ', ':', ',', '.', '!', '-')
        var before = q.substring(0, m.range.first).replace(Regex("""\b(?:please|zara|anulm)\b|कृपया|जरा|ज़रा""", RegexOption.IGNORE_CASE), "")
            .trim(' ', ':', ',', '.', '!', '-')
        before = before.replace(Regex("""\s*(?:ye|yeh|यह|ये)\s*$"""), "").trim(' ', ':', ',', '.', '!', '-')
        return after.ifEmpty { before }
    }

    fun chatQuery(q: String): List<String> =
        NotesSearch.words(q).filter { it !in NotesSearch.stopWords && it !in CHAT_STOP && it.length >= 2 }.distinct()

    data class ChatHit(val at: Long, val question: String, val answer: String)
    data class Turn(val user: Boolean, val text: String)
    data class Chat(val updated: Long, val turns: List<Turn>)

    /** The past questions that match q, best first, newer first on a tie; the question asked now is left out. */
    fun searchChats(chats: List<Chat>, q: String, limit: Int = 5): List<ChatHit> {
        val qws = chatQuery(q)
        val now = fold(q).trim()
        val hits = ArrayList<Triple<Double, Long, ChatHit>>()
        for (c in chats) for ((i, m) in c.turns.withIndex()) {
            if (!m.user || fold(m.text).trim() == now) continue
            val ans = c.turns.getOrNull(i + 1)?.takeIf { !it.user }?.text ?: ""
            val s = if (qws.isEmpty()) 1.0 else NotesSearch.score(qws, m.text + " " + ans)
            if (s >= 0.5) hits += Triple(s, c.updated, ChatHit(c.updated, m.text, ans))
        }
        return hits.sortedWith(compareBy({ -it.first }, { -it.second })).take(limit).map { it.third }
    }

    data class Person(val name: String, val number: String)

    private fun canon(ws: List<String>) = ws.map { FAMILY[it] ?: it }

    /** Those whose name matches, best first: the whole name, a word of it ("Ravi" ~ "Ravi Kumar"), by
     *  spelling key ("रवि" ~ "Ravi"), family words as one ("मम्मी" ~ "Maa"). */
    fun matchContacts(people: List<Person>, name: String, limit: Int = 3): List<Person> {
        val qws = canon(NotesSearch.words(name).filter { it !in NAME_STOP })
        if (qws.isEmpty()) return emptyList()
        return people.mapIndexedNotNull { i, p ->
            val pws = canon(NotesSearch.words(p.name))
            val s = NotesSearch.score(qws, pws.joinToString(" "))
            if (s >= 0.85) Triple(s + if (pws == qws) 0.1 else 0.0, i, p) else null
        }.sortedWith(compareBy({ -it.first }, { it.second })).take(limit).map { it.third }
    }

    // ---------------------------------------------------------------- on the phone
    fun hasContactsPermission(ctx: Context) =
        ctx.checkSelfPermission(Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED

    /** The phone's contacts (name, number), read only; empty without the permission. */
    fun phoneContacts(ctx: Context): List<Person> {
        if (!hasContactsPermission(ctx)) return emptyList()
        val out = ArrayList<Person>()
        ctx.contentResolver.query(ContactsContract.CommonDataKinds.Phone.CONTENT_URI,
            arrayOf(ContactsContract.CommonDataKinds.Phone.DISPLAY_NAME, ContactsContract.CommonDataKinds.Phone.NUMBER),
            null, null, null)?.use { c ->
            while (c.moveToNext()) {
                val n = c.getString(0) ?: continue; val num = c.getString(1) ?: continue
                out += Person(n, digits(num))
            }
        }
        return out.distinct()
    }

    /** The number for a name: saved people first, then the phone's contacts. Null when none or unsure
     *  (two different numbers match equally well: the dialler lets the person choose). */
    fun resolve(ctx: Context, name: String): Person? {
        val saved = matchContacts(People(ctx).all(), name)
        if (saved.isNotEmpty()) return saved.first()
        val found = matchContacts(phoneContacts(ctx), name)
        if (found.isEmpty()) return null
        val top = found.first()
        val tied = found.drop(1).any { canon(NotesSearch.words(it.name)) == canon(NotesSearch.words(top.name)) && it.number != top.number }
        return if (tied) null else top
    }

    /** Saved chats in the shape searchChats reads. */
    fun savedChats(ctx: Context): List<Chat> = (File(ctx.filesDir, "chats").listFiles { f -> f.name.endsWith(".json") } ?: emptyArray())
        .mapNotNull { f ->
            try {
                val o = JSONObject(f.readText()); val a = o.getJSONArray("messages")
                Chat(o.optLong("updated"), (0 until a.length()).map { a.getJSONObject(it).let { m -> Turn(m.optBoolean("user"), m.optString("text")) } })
            } catch (_: Exception) { null }
        }
}

/** People the person asked the app to keep ("remember Ravi's number is …"), in its private storage. */
class People(ctx: Context) {
    private val f = File(ctx.filesDir, "people.json")

    @Synchronized fun all(): List<Memory.Person> = try {
        val a = JSONArray(f.readText())
        List(a.length()) { a.getJSONObject(it).let { o -> Memory.Person(o.getString("name"), o.getString("number")) } }
    } catch (_: Exception) { emptyList() }

    /** Adds or replaces (same name): the newest number wins. */
    @Synchronized fun add(name: String, number: String) =
        save(all().filter { !it.name.equals(name, ignoreCase = true) } + Memory.Person(name, number))

    /** Undo: removes this name with this number. */
    @Synchronized fun remove(name: String, number: String) = save(all().filter { !(it.name == name && it.number == number) })

    private fun save(p: List<Memory.Person>) {
        val a = JSONArray()
        p.forEach { a.put(JSONObject().put("name", it.name).put("number", it.number)) }
        val tmp = File(f.parentFile, "people.json.tmp")
        tmp.writeText(a.toString())
        tmp.renameTo(f)
    }
}
