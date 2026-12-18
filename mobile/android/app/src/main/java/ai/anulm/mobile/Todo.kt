package ai.anulm.mobile

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * To-do lists kept on the phone (files/todo.json, private to the app, removed with it). Two lists:
 *  - [MINE] "मेरे काम": the child's own tasks, typed or spoken, plus today's lesson steps (added once a day).
 *  - [TEAM] "AnuLM टीम": the team's work plan, seeded from assets/todo_team_v1.json; shown only in team
 *    (debug) builds, never to children.
 * The list logic is plain functions over [Item]s, so it is tested on the PC; [TodoStore] only reads and writes.
 */
object Todo {
    const val MINE = "mine"
    const val TEAM = "team"

    data class Item(val id: Long, val list: String, val text: String, val done: Boolean = false, val at: Long = 0,
                    val doneAt: Long = 0, val area: String = "", val key: String = "")

    fun parse(json: String): List<Item> = try {
        val a = JSONArray(json)
        List(a.length()) { a.getJSONObject(it) }.map { o ->
            Item(o.getLong("id"), o.optString("list", MINE), o.getString("text"), o.optBoolean("done"), o.optLong("at"),
                o.optLong("doneAt"), o.optString("area"), o.optString("key"))
        }
    } catch (_: Exception) { emptyList() }

    fun write(items: List<Item>): String = JSONArray().apply {
        items.forEach { i -> put(JSONObject().put("id", i.id).put("list", i.list).put("text", i.text).put("done", i.done)
            .put("at", i.at).put("doneAt", i.doneAt).put("area", i.area).put("key", i.key)) }
    }.toString()

    private fun nextId(items: List<Item>) = (items.maxOfOrNull { it.id } ?: 0) + 1

    /** Adds a task (trimmed; blank and exact repeats of an open task are ignored). */
    fun add(items: List<Item>, list: String, text: String, now: Long, area: String = "", key: String = ""): List<Item> {
        val t = text.trim().replace(Regex("\\s+"), " ")
        if (t.isEmpty() || items.any { it.list == list && !it.done && it.text.equals(t, ignoreCase = true) }) return items
        if (key.isNotEmpty() && items.any { it.key == key }) return items
        return items + Item(nextId(items), list, t, at = now, area = area, key = key)
    }

    fun toggle(items: List<Item>, id: Long, now: Long): List<Item> =
        items.map { if (it.id == id) it.copy(done = !it.done, doneAt = if (it.done) 0 else now) else it }

    fun remove(items: List<Item>, id: Long): List<Item> = items.filter { it.id != id }

    /** Marks the task with [key] done (today's lesson steps, ticked when the step is done). */
    fun doneByKey(items: List<Item>, key: String, now: Long): List<Item> =
        items.map { if (it.key == key && !it.done) it.copy(done = true, doneAt = now) else it }

    /** A list for the screen: open tasks first (in the order added), then done ones (latest done first). */
    fun view(items: List<Item>, list: String): List<Item> {
        val l = items.filter { it.list == list }
        return l.filter { !it.done }.sortedBy { it.id } + l.filter { it.done }.sortedByDescending { it.doneAt }
    }

    /** The team plan from assets (areas and tasks), added once per seed version: tasks already there stay as they are. */
    fun seedTeam(items: List<Item>, json: String, now: Long): List<Item> {
        val o = JSONObject(json)
        var out = items
        val areas = o.getJSONArray("areas")
        for (k in 0 until areas.length()) {
            val a = areas.getJSONObject(k)
            val tasks = a.getJSONArray("tasks")
            for (j in 0 until tasks.length()) {
                val t = tasks.getJSONObject(j)
                out = add(out, TEAM, t.getString("text"), now + j, area = a.getString("name"), key = "team:" + t.getString("id"))
                if (t.optBoolean("done")) out = doneByKey(out, "team:" + t.getString("id"), now)
            }
        }
        return out
    }
}

/** Reads and writes the lists (atomic, like Notes). */
class TodoStore(dir: File) {
    private val f = File(dir, "todo.json")
    @Synchronized fun all(): List<Todo.Item> = if (f.exists()) Todo.parse(f.readText()) else emptyList()
    @Synchronized fun save(items: List<Todo.Item>) {
        val tmp = File(f.parentFile, "todo.json.tmp")
        tmp.writeText(Todo.write(items))
        tmp.renameTo(f)
    }
    @Synchronized fun update(change: (List<Todo.Item>) -> List<Todo.Item>): List<Todo.Item> = change(all()).also { save(it) }
}
