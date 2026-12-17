package ai.anulm.mobile

import java.util.Locale

/**
 * The multi-step loop: a port of mobile/agent/multistep.py, the reference (tests/test_multistep_loop.py;
 * the same cases are in MultiStepTest).
 *
 * A model trained on the multi-step traces (mobile/AGENT_DISTILL_PLAN.md) writes one tool call at a
 * time. After each call the app works out that step's result, adds it to the prompt as
 * "नतीजा i: tool = value" and asks again, until the model says `done` or [MAX_STEPS] calls are written.
 *
 * A result is a fixed string made from the step's own arguments ("torch on", "alarm 20:00",
 * "sms draft opened", or the sum's value from the person's message), exactly the strings the training
 * traces were built with. Working it out does nothing to the phone, so the whole plan is made before
 * anything acts and the person sees it first; Tools.kt still hands calls and messages to Android.
 *
 * [choose] decides which plan the app shows: the phone's own (Agent.plan's rules) when it splits a
 * command into tool steps that use no earlier result and compute nothing, else the loop's, and the
 * loop's only when it has two or more steps, so single commands and questions are planned as before.
 * On that phone route the loop's plan is still taken when it has exactly the phone plan's tools
 * ([sameToolsLoop]).
 */
object MultiStep {
    const val TOOL_Q = "फ़ोन टूल कॉल: "
    const val DONE = "done"
    const val MAX_STEPS = 3

    data class LoopStep(val tool: String, val spans: Map<String, String>, val result: String, val uses: Int? = null)
    data class Loop(val ok: Boolean, val steps: List<LoopStep>, val why: String)

    /** The value of the message's [k]-th sum (0 = the first calculator step), from that sum's own part of the
     *  message (split as the rules split it, after wordsToOps so "sum of 5 and 7" stays whole); a message
     *  no part of which computes is read whole (multistep.calc_value). */
    fun calcValue(msg: String, k: Int = 0): String? {
        val ops = Agent.wordsToOps(Spoken.spoken(msg))
        val vals = Agent.SPLIT.split(ops).mapNotNull { Calc.solve(it) }
        val shown = if (k < vals.size) vals[k] else if (vals.isEmpty()) Calc.solve(ops) ?: return null else return null
        return format(shown)
    }

    /** The sum's value as the training traces wrote it: whole numbers bare, else up to 2 decimals. */
    private fun format(shown: String): String? {
        val v = shown.substringAfterLast("= ").trim().toDoubleOrNull() ?: return null
        return if (v == Math.rint(v) && kotlin.math.abs(v) < 1e15) v.toLong().toString()
               else String.format(Locale.ROOT, "%.2f", v).trimEnd('0').trimEnd('.')
    }

    /** The result line's value for one step, or null when the phone's parsers cannot use the step. */
    fun stepResult(tool: String, spans: Map<String, String>, msg: String, k: Int = 0): String? {
        fun s(k: String) = Spoken.spoken(spans[k].orEmpty())
        fun has(k: String) = !spans[k].isNullOrEmpty()
        return when (tool) {
            "calculator" -> calcValue(msg, k)
            "set_alarm", "set_reminder" -> {
                if (!has("time") && tool == "set_alarm") return null
                val t = if (has("time")) Agent.findTime(s("time") + " " + s("date")) else null
                if (has("time") && t == null) return null
                val whenText = if (t == null) "" else
                    (if (t.inSec != null) "in ${t.inSec} s" else String.format(Locale.ROOT, "%02d:%02d", t.h, t.m)) +
                    (if (t.day != 0) " tomorrow" else "")
                if (tool == "set_alarm") "alarm $whenText" else "reminder saved" + (if (whenText.isNotEmpty()) " $whenText" else "")
            }
            "set_timer" -> Agent.findSeconds(s("duration"))?.takeIf { it != 0 }?.let { "timer $it s" }
            "call" -> if (has("number") && Agent.findNumber(s("number")) == null) null else "dialler opened"
            "send_sms" -> if (has("number") && Agent.findNumber(s("number")) == null) null else "sms draft opened"
            "add_note" -> "note saved"
            "flashlight" -> spans["state"]?.let { "torch $it" }
            "volume" -> spans["direction"]?.let { "volume $it" }
            else -> null
        }
    }

    /** decode(question, msg, results) -> the model's answer for the next step. ok only when the model
     *  wrote at least one call, every call could run, and it ended with `done` within [maxSteps]. A step is a
     *  call only when the tool grammar accepts it whole (ToolCall.call), as multistep.run_loop. */
    fun runLoop(msg: String, decode: (String, String, List<String>) -> String, maxSteps: Int = MAX_STEPS): Loop {
        val lines = mutableListOf(TOOL_Q + msg)
        val results = mutableListOf<String>()
        val steps = mutableListOf<LoopStep>()
        for (k in 0..maxSteps) {
            val ans = decode(lines.joinToString("\n"), msg, results.toList()).trim()
            if (ans == DONE) return Loop(steps.isNotEmpty(), steps, if (steps.isEmpty()) "done before any step" else "")
            if (k == maxSteps) break
            val p = ToolCall.call(ans, msg, results)     // a whole call the grammar accepts, whoever decoded it
            if (p == null || p.first !in Agent.TOOLS)
                return Loop(false, steps, "step ${k + 1} is not a tool call: ${ans.take(40)}")
            val (tool, spans) = p
            val res = stepResult(tool, spans, msg, steps.count { it.tool == "calculator" })
                ?: return Loop(false, steps, "step ${k + 1} cannot run: ${ans.take(60)}")
            val text = spans["text"].orEmpty().trim()
            val uses = if (text.isNotEmpty() && text in results) results.indexOf(text) else null
            steps += LoopStep(tool, spans, res, uses)
            results += res
            lines += "नतीजा ${k + 1}: $tool = $res"
        }
        return Loop(false, steps, "no done after $maxSteps steps")
    }

    /** "phone" when the phone split the command into two or more tool steps that use no earlier result
     *  and include no calculator step, else "model". Never sees a gold trace (multistep.mixed_route). */
    fun mixedRoute(plan: List<Agent.Step>): String =
        if (plan.size > 1 && plan.all { it.kind == "tool" } && plan.none { it.uses != null } &&
            plan.none { it.tool == "calculator" }) "phone" else "model"

    /** The loop's steps as the Agent steps Tools.kt runs: arguments through ToolCall.args, the same
     *  parsers a single-step model call uses; a value copied from a result keeps its link ([uses]). */
    fun toSteps(q: String, loop: List<LoopStep>): List<Agent.Step> = loop.map { ls ->
        val args = ToolCall.args(ls.tool, ls.spans, q)
        Agent.Step("tool", q, "model", ls.tool, args, null, Agent.missing(ls.tool, args), ls.uses)
    }

    /** False when a step names nothing to act on: a call or message with no contact and no number, a
     *  note or reminder with no text. [stepResult] lets these run (the app asks later); on the phone
     *  route the rules' plan had one, so the loop's plan is not taken there (multistep.filled). */
    fun filled(tool: String, spans: Map<String, String>): Boolean {
        fun v(k: String) = spans[k].orEmpty().trim()
        return when (tool) {
            "call", "send_sms" -> v("contact").isNotEmpty() || v("number").isNotEmpty()
            "add_note", "set_reminder" -> v("text").isNotEmpty()
            else -> true
        }
    }

    /** The phone route's one exception (multistep.same_tools_loop): the loop finished (every step through
     *  [stepResult], the phone's own parsers, then `done`), wrote exactly the phone plan's tools in the
     *  same order, repeats no step ([repeats]), links no step to an earlier result, and leaves nothing empty ([filled]).
     *  The rules split such commands well but extract weaker arguments (reminder text keeping the time,
     *  "a note saying ...", a lost contact): logs/agent_distill/v6_miss_analysis.md. */
    /** True when a step's tool and arguments (case and spacing aside) equal an earlier step's: the old failure
     *  ("call Papa" -> call, call). The same tool with other arguments is a plan (P1; multistep.repeats). */
    fun repeats(steps: List<LoopStep>): Boolean {
        val keys = steps.map { s -> s.tool to s.spans.mapValues { it.value.lowercase().trim().split(Regex("""\s+""")).joinToString(" ") }.toSortedMap() }
        return keys.toSet().size != keys.size
    }

    // Words that are never a person: a contact made of them, or with a digit, is the model copying the wrong
    // words ("9 times 1500", "आज की"). multistep.odd_contact.
    private val NOT_A_PERSON = setOf("today", "tomorrow", "time", "date", "day", "alarm", "timer", "answer", "result",
        "aaj", "kal", "din", "baje", "tarikh", "आज", "कल", "दिन", "समय", "तारीख", "बजे", "अलार्म", "टाइमर", "जवाब", "नतीजा",
        "दो", "की", "का", "के", "do")
    private val PARTICLES = setOf("की", "का", "के", "do", "दो")

    fun oddContact(steps: List<LoopStep>): Boolean = steps.any { st ->
        val c = st.spans["contact"].orEmpty().trim()
        val w = c.split(Regex("""\s+""")).filter { it.isNotEmpty() }.map { it.lowercase() }
        st.tool in setOf("call", "send_sms") && c.isNotEmpty() &&
            (c.any { it.isDigit() } || w.all { it in NOT_A_PERSON } || w.any { it in NOT_A_PERSON - PARTICLES })
    }

    fun sameToolsLoop(phonePlan: List<Agent.Step>, out: Loop): Boolean {
        val tools = out.steps.map { it.tool }
        return out.ok && tools == phonePlan.map { it.tool } && !repeats(out.steps) &&
            out.steps.none { it.uses != null } && out.steps.all { filled(it.tool, it.spans) }
    }

    /** The plan the app shows (multistep.choose). When [mixedRoute] says "phone", the loop's plan is
     *  taken only when [sameToolsLoop] holds, else the phone's plan stands. Otherwise the loop's plan is
     *  taken only with two or more steps, so single commands and questions are planned as before. */
    fun choose(q: String, phonePlan: List<Agent.Step>, loop: () -> Loop): Pair<String, List<Agent.Step>> {
        // A conditional never asks the loop: nothing may run (P5; multistep.choose).
        if (phonePlan.any { it.why == "conditional" } || Agent.conditional(q)) return "phone" to phonePlan
        if (mixedRoute(phonePlan) == "phone") {
            val out = loop()
            return if (sameToolsLoop(phonePlan, out)) "loop" to toSteps(q, out.steps) else "phone" to phonePlan
        }
        val out = loop()
        val tools = out.steps.map { it.tool }
        // A step repeated with the same arguments is the model failing to stop after one step ("call
        // Papa" -> call, call), so the rules' plan stands; the same tool with other arguments is a plan (P1).
        // A list is one note: when the rules made one note, notes the loop split it into stay one ("find all
        // names starting with A and make a list" -> note, note; phone model_tools m10). multistep.choose.
        val oneNote = phonePlan.map { it.tool } == listOf("add_note") && tools.toSet() == setOf("add_note")
        return if (out.ok && tools.size >= 2 && !repeats(out.steps) && !oneNote && !oddContact(out.steps)) "loop" to toSteps(q, out.steps)
               else "phone" to phonePlan
    }
}
