package ai.anulm.mobile

/**
 * The switch of a one-file model with an adapter (anulm.json "adapter": true; export_omni.py
 * --adapter). Its text_decoder takes a third input g, (1,) float: every adapted layer computes
 * W x + g * s * B (A x), so g = 0 is the base model (chat, reading, speech, photos, intent labels)
 * and g = 1 the adapter's (the model's own tool calls and the multi-step steps).
 *
 * Off unless a call asks for it with [with]. A model without the adapter gets no extra input at
 * all ([input] is null), so it runs exactly as before.
 */
class AdapterGate(val present: Boolean) {
    var on: Boolean = false
        private set

    /** The extra text_decoder input for this call, or null: no adapter, nothing extra is passed. */
    fun input(): FloatArray? = if (present) floatArrayOf(if (on) 1f else 0f) else null

    /** Runs [block] with the adapter [on] (or off), then puts back what was set before, also when
     *  [block] throws. Every engine call starts a fresh cache at position 0, so the whole call,
     *  prompt included, runs under one setting. */
    fun <T> with(on: Boolean, block: () -> T): T {
        val before = this.on
        this.on = on
        try {
            return block()
        } finally {
            this.on = before
        }
    }
}
