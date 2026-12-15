package ai.anulm.mobile

import kotlin.math.log10

/**
 * Streaming voice activity detection for the hands-free voice loop (LiveVoice): fed 16 kHz audio in any
 * chunk size, it says when someone starts speaking and hands over each finished utterance.
 *
 * Loudness every 20 ms against a noise floor that follows the room: the floor drops at once to a quieter
 * frame and rises slowly (0.5 dB a frame) only while nobody speaks, so a fan or traffic does not count as
 * speech for long, and a voice does not raise the floor. A frame is speech when it is [margin] dB above the
 * floor and above -55 dBFS. Speech starts after [startMs] of speech frames within the last 300 ms, and ends
 * after [endMs] of quiet; the utterance carries [preMs] of audio from before the start, so first sounds are
 * not cut. An utterance is cut at [maxMs].
 *
 * A sound that stays level for a second (a fan switched on, a pressure cooker, a TV hum) is no voice: speech
 * rises and falls with its syllables. The utterance is dropped and the floor moves up to that sound.
 *
 * [strict] (set while the phone itself is talking): the echo the canceller leaves must not interrupt the
 * answer, so a barge-in needs 6 dB more and a longer stretch of speech.
 */
class Vad(
    private val startMs: Int = 200, private val endMs: Int = 700, private val preMs: Int = 300,
    private val maxMs: Int = 15_000, private val margin: Double = 10.0,
) {
    sealed class Event {
        object Start : Event()
        class End(val audio: FloatArray) : Event()
    }

    @Volatile var strict = false
    var level = 0f; private set                    // 0..1, for the wave on screen

    private val frame = FRAME
    private val pending = FloatArray(frame)
    private var fill = 0
    private var floor = Double.NaN
    private val recent = ArrayDeque<Boolean>()      // speech flags of the last 300 ms
    private val pre = ArrayDeque<FloatArray>()
    private val utter = ArrayList<FloatArray>()
    private var talking = false
    private val lastDb = ArrayDeque<Double>()       // loudness of the last second while talking
    private var quiet = 0
    var frames = 0L; private set

    fun reset() {
        fill = 0; recent.clear(); pre.clear(); utter.clear(); talking = false; quiet = 0; lastDb.clear()
    }

    /** Feeds samples in [-1, 1]; returns the events this chunk caused, in order. */
    fun feed(x: FloatArray, n: Int = x.size): List<Event> {
        val out = ArrayList<Event>(1)
        var i = 0
        while (i < n) {
            val take = minOf(frame - fill, n - i)
            System.arraycopy(x, i, pending, fill, take)
            fill += take; i += take
            if (fill == frame) { fill = 0; step(pending.copyOf(), out) }
        }
        return out
    }

    private fun step(f: FloatArray, out: MutableList<Event>) {
        frames++
        var e = 0.0
        for (v in f) e += v.toDouble() * v
        val db = 10 * log10(e / f.size + 1e-10)
        level = ((db + 60) / 50).coerceIn(0.0, 1.0).toFloat()
        if (floor.isNaN()) floor = db
        val need = margin + if (strict && !talking) 6.0 else 0.0
        val speech = db > floor + need && db > -55
        if (db < floor) floor = db else if (!talking && !speech) floor = minOf(db, floor + 0.5)

        val win = 300 / MS
        recent.addLast(speech); if (recent.size > win) recent.removeFirst()
        if (!talking) {
            pre.addLast(f); if (pre.size > preMs / MS) pre.removeFirst()
            val start = (if (strict) startMs + 100 else startMs) / MS
            if (recent.count { it } >= start) {
                talking = true; quiet = 0
                utter.clear(); utter.addAll(pre); pre.clear()
                out.add(Event.Start)
            }
            return
        }
        utter.add(f)
        lastDb.addLast(db); if (lastDb.size > 1000 / MS) lastDb.removeFirst()
        if (lastDb.size == 1000 / MS && lastDb.max() - lastDb.min() < STEADY_DB) {
            floor = lastDb.sorted()[lastDb.size / 2]
            talking = false; quiet = 0; utter.clear(); recent.clear(); lastDb.clear()
            return
        }
        quiet = if (speech) 0 else quiet + 1
        if (quiet >= endMs / MS || utter.size >= maxMs / MS) {
            // The trailing quiet is kept short: 200 ms after the last speech.
            val keep = utter.size - maxOf(0, quiet - 200 / MS)
            val audio = FloatArray(keep * frame)
            for (k in 0 until keep) System.arraycopy(utter[k], 0, audio, k * frame, frame)
            talking = false; quiet = 0; utter.clear(); recent.clear(); lastDb.clear()
            out.add(Event.End(audio))
        }
    }

    val speaking: Boolean get() = talking

    companion object {
        const val FRAME = 320                       // 20 ms at 16 kHz
        const val MS = 20
        const val STEADY_DB = 6.0
    }
}
