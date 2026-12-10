package ai.anulm.mobile

import org.json.JSONArray
import org.json.JSONObject

/**
 * Compares [Agent]'s plans with agent.py's golden plans (assets/agent_golden.jsonl). Each golden row
 * records the label the model gave on the PC for every part it was asked about, so the planner is
 * checked on its own (unit test, self-test) or with the phone's own model labels (DevTools.runAgent).
 * Pure JVM code: AgentTest runs it without a phone.
 */
object AgentCheck {
    /** A step as agent.py writes it, keys that decide what happens: kind, tool, args, missing, uses. */
    fun toJson(s: Agent.Step): JSONObject = JSONObject().apply {
        put("kind", s.kind); put("why", s.why)
        s.tool?.let { put("tool", it) }
        if (s.kind == "tool") put("args", JSONObject().apply {
            for ((k, v) in s.args) put(k, when (v) {
                null -> JSONObject.NULL
                is Agent.Time -> JSONObject().apply { v.h?.let { put("h", it); put("m", v.m) }; put("day", v.day); v.inSec?.let { put("in", it) } }
                else -> v
            })
        })
        if (s.missing.isNotEmpty()) put("missing", JSONArray(s.missing))
        s.uses?.let { put("uses", it) }
    }

    /** Order-free, type-stable text of a JSON value, for comparing. */
    fun canon(v: Any?): String = when (v) {
        null, JSONObject.NULL -> "null"
        is JSONObject -> v.keys().asSequence().sorted().joinToString(",", "{", "}") { "$it:${canon(v.get(it))}" }
        is JSONArray -> (0 until v.length()).joinToString(",", "[", "]") { canon(v.get(it)) }
        is Number -> if (v.toDouble() == Math.rint(v.toDouble())) v.toLong().toString() else v.toString()
        else -> v.toString()
    }

    private val KEYS = listOf("kind", "why", "tool", "args", "missing", "uses")

    fun stepKey(o: JSONObject): String = canon(JSONObject().apply { for (k in KEYS) if (o.has(k)) put(k, o.get(k)) })

    data class Result(val ok: Int, val total: Int, val misses: List<String>)

    /** Replays every golden row. [kbMode] and [calc] are the app's own (Knowledge.plan, Calc.solve);
     *  [intent] null means "use the PC's recorded label". */
    fun run(golden: String, kbMode: (String) -> String, calc: (String) -> String?,
            intent: ((String) -> String)? = null): Result {
        var ok = 0
        val misses = ArrayList<String>()
        val rows = golden.lines().filter { it.isNotBlank() }.map { JSONObject(it) }
        for (r in rows) {
            val rec = r.optJSONObject("intents") ?: JSONObject()
            val agent = Agent(intent ?: { q -> if (rec.has(q)) rec.getString(q) else "UNSEEN:$q" }, kbMode, calc)
            val got = try { agent.plan(r.getString("q")).map { stepKey(toJson(it)) } } catch (e: Exception) { listOf("error $e") }
            val want = r.getJSONArray("plan").let { a -> (0 until a.length()).map { stepKey(a.getJSONObject(it)) } }
            if (got == want) ok++ else misses += "${r.getString("id")} ${r.getString("q")}\n  want $want\n  got  $got"
        }
        return Result(ok, rows.size, misses)
    }
}
