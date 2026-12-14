package ai.anulm.mobile

/**
 * Ends a decode loop that has started repeating itself: the phone's copy of serve.py's `RepeatGuard`,
 * the same two rules with the same defaults, so a reply stops at the same token here and on the PC
 * (tests/test_repeat_guard.py and RepeatGuardTest.kt run the same streams). Greedy decoding of a
 * small model, even with a repetition penalty, falls into two loops the penalty does not break: one
 * id over and over (every digit is a token, so a number can run away as "000000…") and a sentence
 * said again and again. The decode loop hands the guard each id as it is sampled and stops when told.
 *
 *  * [maxSameRun]: stop once the same id has come more than this many times in a row. Runs of
 *    identical ids only; "0 1 0 1" is not a run. 0 (or less) switches the rule off.
 *  * [maxRepeatNgram]: (n, times): stop once the same n-token window has appeared `times` times in
 *    the generated text. Copies are counted without overlap, so a run of identical ids is the first
 *    rule's business (ten zeros hold three overlapping 8-windows but are one copy) and a sentence that
 *    loops is cut in the copy that makes `times`. null, or a pair with a zero, switches the rule off.
 *
 * A legitimate repeat stays well under both: "no no no" is a run of 3, ten billion is nine zeros, a
 * sentence said twice is allowed and only the third copy is cut. [push] is O(1) per token: one
 * counter for the run and one map update keyed by the current window. The tripping token is kept:
 * the loop appends it, asks, and stops.
 */
class RepeatGuard(maxSameRun: Int = MAX_SAME_RUN, maxRepeatNgram: Pair<Int, Int>? = MAX_REPEAT_NGRAM) {
    val maxSameRun: Int = maxOf(0, maxSameRun)
    /** The n-gram rule's window and copy count; both 0 when the rule is off. */
    val n: Int
    val times: Int

    init {
        val (n0, t0) = maxRepeatNgram ?: (0 to 0)
        if (n0 > 0 && t0 > 0) { n = n0; times = t0 } else { n = 0; times = 0 }
    }

    /** "same_run" or "ngram" once the guard has stopped a reply, else null. */
    var tripped: String? = null
        private set

    /** Ids seen so far, the tripping one included. */
    var pushed = 0
        private set

    /** False with both rules off: the loop then runs exactly as it did without a guard. */
    val enabled: Boolean get() = maxSameRun > 0 || n > 0

    private var last = 0
    private var run = 0
    private val window = ArrayDeque<Int>()
    private val seen = HashMap<List<Int>, Copies>()          // window -> copies counted, where the last one ended
    private class Copies(var count: Int, var end: Int)

    /** Record one generated id; true means stop here, this id included. */
    fun push(tokenId: Int): Boolean {
        pushed++
        if (maxSameRun > 0) {
            if (run > 0 && tokenId == last) run++ else { last = tokenId; run = 1 }
            if (run > maxSameRun) { tripped = "same_run"; return true }
        }
        if (n > 0) {
            window.addLast(tokenId)
            if (window.size > n) window.removeFirst()
            if (window.size == n) {
                val c = seen.getOrPut(window.toList()) { Copies(0, 0) }
                if (pushed - n >= c.end) {                       // a fresh copy, not one overlapping the last
                    c.count++; c.end = pushed
                    if (c.count >= times) { tripped = "ngram"; return true }
                }
            }
        }
        return false
    }

    companion object {
        /** serve.py's MAX_SAME_RUN and MAX_REPEAT_NGRAM: change them together. */
        const val MAX_SAME_RUN = 12
        val MAX_REPEAT_NGRAM: Pair<Int, Int> = 8 to 3
    }
}
