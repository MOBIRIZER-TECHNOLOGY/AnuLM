package ai.anulm.mobile

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Past chats, kept only in this app's private storage on the phone (no backup, no cloud: the
 * manifest has allowBackup="false"). One JSON file per chat. Photos are not kept, only their
 * question. A restored answer keeps its kind, text and source passages; an agent step keeps what it
 * showed, but its buttons do not come back (an old "open the dialler" should not fire again).
 */
class ChatStore(ctx: Context) {
    data class Summary(val id: Long, val title: String, val updated: Long, val count: Int)

    private val dir = File(ctx.filesDir, "chats").apply { mkdirs() }

    private fun file(id: Long) = File(dir, "$id.json")

    fun list(): List<Summary> = (dir.listFiles { f -> f.name.endsWith(".json") } ?: emptyArray()).mapNotNull { f ->
        try {
            val o = JSONObject(f.readText())
            Summary(o.getLong("id"), o.optString("title"), o.optLong("updated"), o.optJSONArray("messages")?.length() ?: 0)
        } catch (_: Exception) { null }
    }.sortedByDescending { it.updated }

    fun save(id: Long, messages: List<ChatViewModel.Msg>) {
        val done = messages.filter { it.user || (!it.pending && !it.streaming) }
        if (done.none { it.user }) return
        val title = done.first { it.user }.text.ifBlank { "📷" }.take(80)
        val arr = JSONArray()
        for (m in done) arr.put(toJson(m))
        val o = JSONObject().put("id", id).put("title", title).put("updated", System.currentTimeMillis()).put("messages", arr)
        val tmp = File(dir, "$id.json.part")
        tmp.writeText(o.toString())
        tmp.renameTo(file(id))
    }

    fun load(id: Long, kb: Knowledge?): List<ChatViewModel.Msg> {
        val o = JSONObject(file(id).readText())
        val a = o.getJSONArray("messages")
        return (0 until a.length()).map { fromJson(a.getJSONObject(it), kb) }
    }

    fun delete(id: Long) { file(id).delete() }

    fun deleteAll() { dir.listFiles()?.forEach { it.delete() } }

    private fun toJson(m: ChatViewModel.Msg): JSONObject {
        val o = JSONObject().put("id", m.id).put("user", m.user).put("text", m.text).put("ms", m.ms)
            .put("photo", m.image != null)
        m.answer?.let { a ->
            o.put("kind", a.kind.name).put("lang", a.lang).put("grounded", a.grounded).put("stopped", a.stopped).put("roman", a.roman)
                .put("source", a.source?.id ?: "").put("cards", JSONArray(a.cards.map { it.id }))
        }
        if (m.actions.isNotEmpty()) o.put("actions", JSONArray(m.actions.map { act ->
            val lang = m.answer?.lang ?: "en"
            JSONObject().put("tool", act.step.tool ?: "").put("kind", act.step.kind).put("q", act.step.q)
                .put("desc", act.desc.ifEmpty { runCatching { Tools.describe(act.step, lang) }.getOrDefault(act.step.q) })
                .put("state", act.state).put("result", act.result)
        }))
        return o
    }

    private fun fromJson(o: JSONObject, kb: Knowledge?): ChatViewModel.Msg {
        val byId = kb?.passages?.associateBy { it.id } ?: emptyMap()
        val text = o.getString("text")
        val answer = if (o.has("kind")) {
            val cards = o.optJSONArray("cards")?.let { c -> (0 until c.length()).mapNotNull { byId[c.getString(it)] } } ?: emptyList()
            val kind = Assistant.Kind.valueOf(o.getString("kind"))
            val source = byId[o.optString("source")]
            // A read answer whose passage is gone (a new knowledge pack) is shown as plain text.
            Assistant.Answer(if (kind == Assistant.Kind.READ && source == null) Assistant.Kind.FREE else kind,
                o.optString("lang", "en"), text, source = source, cards = cards,
                grounded = o.optBoolean("grounded"), stopped = o.optBoolean("stopped"), roman = o.optBoolean("roman"))
        } else null
        val actions = o.optJSONArray("actions")?.let { a -> (0 until a.length()).map { i ->
            val x = a.getJSONObject(i)
            val step = Agent.Step(x.optString("kind", "tool"), x.optString("q"), "restored", x.optString("tool").ifEmpty { null })
            // Buttons do not come back: a step that was waiting for a tap is shown as not done.
            val state = when (val s = x.optString("state")) { "ready", "planned" -> "expired"; else -> s }
            ChatViewModel.Action(step, state, x.optString("result"), desc = x.optString("desc"))
        } } ?: emptyList()
        return ChatViewModel.Msg(o.getLong("id"), o.getBoolean("user"),
            if (o.optBoolean("photo") && text.isEmpty()) "📷" else text,
            answer = answer, ms = o.optLong("ms"), actions = actions)
    }
}
