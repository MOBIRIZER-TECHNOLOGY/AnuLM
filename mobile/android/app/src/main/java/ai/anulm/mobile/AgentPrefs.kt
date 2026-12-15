package ai.anulm.mobile

import android.content.Context
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.setValue

/**
 * The person's own rules for the agent, kept on the phone: for each tool Allow (runs as before:
 * phone tasks at once, calls and messages still open for the person to finish), Ask (the plan is
 * shown first, even for one step) or Off; and the most steps one request may hold.
 * The calculator is not here: it changes nothing on the phone.
 */
class AgentPrefs(ctx: Context) {
    enum class Mode { ALLOW, ASK, OFF }

    private val sp = ctx.getSharedPreferences("agent", Context.MODE_PRIVATE)
    private val modes = mutableStateMapOf<String, Mode>().apply {
        for (t in TOOLS) put(t, runCatching { Mode.valueOf(sp.getString("t_$t", null) ?: "ALLOW") }.getOrDefault(Mode.ALLOW))
    }
    private var maxState by mutableIntStateOf(sp.getInt("max_steps", 5))

    fun mode(tool: String?): Mode = if (tool == null) Mode.ALLOW else modes[tool] ?: Mode.ALLOW

    fun set(tool: String, m: Mode) { modes[tool] = m; sp.edit().putString("t_$tool", m.name).apply() }

    var maxSteps: Int
        get() = maxState
        set(v) { maxState = v.coerceIn(1, MAX_LIMIT); sp.edit().putInt("max_steps", maxState).apply() }

    /** Assistant: every tool allowed. Tutor: answers only, no phone tasks. Null when the rules are mixed. */
    val template: String? get() = when {
        TOOLS.all { mode(it) == Mode.ALLOW } -> "assistant"
        TOOLS.all { mode(it) == Mode.OFF } -> "tutor"
        else -> null
    }

    fun apply(template: String) { for (t in TOOLS) set(t, if (template == "tutor") Mode.OFF else Mode.ALLOW) }

    companion object {
        const val MAX_LIMIT = 8
        val TOOLS = listOf("set_alarm", "set_timer", "set_reminder", "call", "send_sms", "send_email",
            "flashlight", "volume", "add_note", "show_notes", "datetime", "save_contact", "search_chats")
    }
}
