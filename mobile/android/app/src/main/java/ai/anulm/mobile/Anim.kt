package ai.anulm.mobile

import org.json.JSONArray
import org.json.JSONObject

/**
 * Live animation for a question: a small JSON scene ({"t": template, "p": params, "lang"}) that the JS engine
 * (assets/anim/engine.html) plays on a canvas, step by step with a narration line. This first version picks
 * the template and its numbers from the question by rules; the plan is for AnuLM to write the same JSON
 * (template + params + Hindi narration), checked against [TEMPLATES] before it plays. All maths is done by
 * the engine, never by the model. Null when no template fits.
 */
object Anim {
    val TEMPLATES = setOf("line_graph", "quadratic_graph", "right_triangle", "unit_circle", "ap_bars", "number_line", "ohm", "fraction")

    private fun rx(p: String) = Regex(p, RegexOption.IGNORE_CASE)
    private val TRIG = rx("""\b(sin|cos|tan)\s*\(?\s*(\d{1,3})\s*°?""")
    private val PYTH = rx("""pythagor|पाइथागोरस|पायथागोरस|hypotenuse|कर्ण|right[- ]angled|समकोण""")
    private val AP = rx("""\bA\.?P\.?\b|arithmetic progression|समांतर श्रेढ़ी|समान्तर श्रेढ़ी|समांतर श्रेणी""")
    private val SEQ = Regex("""(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)""")
    private val OHM = rx("""ohm|ओम|\d\s*Ω|resist|प्रतिरोध""")
    private val VOLT = rx("""(\d+(?:\.\d+)?)\s*(?:V\b|volt|वोल्ट)""")
    private val RES = rx("""(\d+(?:\.\d+)?)\s*(?:Ω|ohm|ओम)""")
    private val FRAC = rx("""fraction|भिन्न""")
    private val FRAC_NUM = Regex("""(\d{1,2})\s*/\s*(\d{1,2})""")
    private val NUMLINE = rx("""number line|संख्या रेखा""")
    private val GRAPH = rx("""graph|ग्राफ|आलेख|zeroes|zeros|शून्यक|roots|मूल|हल""")
    private val EXPR = Regex("""[0-9xX²³().+\-−×*/^\s]*[xX][0-9xX²³().+\-−×*/^\s]*""")

    private fun nums(s: String) = Regex("""\d+(?:\.\d+)?""").findAll(s).map { it.value.toDouble() }.toList()

    /** The scene JSON for [q], or null. */
    fun forQuestion(q: String, lang: String): String? {
        fun scene(t: String, p: JSONObject) = JSONObject().put("t", t).put("p", p).put("lang", lang).toString()
        TRIG.find(q)?.let { m ->
            val d = m.groupValues[2].toInt()
            if (d in 0..90) return scene("unit_circle", JSONObject().put("deg", d))
        }
        if (PYTH.containsMatchIn(q)) {
            val n = nums(q).filter { it in 1.0..50.0 }
            val (a, b) = if (n.size >= 2) n[0] to n[1] else 3.0 to 4.0
            return scene("right_triangle", JSONObject().put("a", a).put("b", b))
        }
        if (AP.containsMatchIn(q)) SEQ.find(q)?.let { m ->
            val a = m.groupValues[1].toInt(); val d = m.groupValues[2].toInt() - a
            if (m.groupValues[3].toInt() - m.groupValues[2].toInt() == d)
                return scene("ap_bars", JSONObject().put("a", a).put("d", d).put("n", 6))
        }
        if (OHM.containsMatchIn(q)) {
            val v = VOLT.find(q)?.groupValues?.get(1)?.toDouble(); val r = RES.find(q)?.groupValues?.get(1)?.toDouble()
            if (v != null && r != null && r > 0) return scene("ohm", JSONObject().put("V", v).put("R", r))
        }
        if (FRAC.containsMatchIn(q)) FRAC_NUM.find(q)?.let { m ->
            val n = m.groupValues[1].toInt(); val d = m.groupValues[2].toInt()
            if (d in 1..12 && n in 0..d) return scene("fraction", JSONObject().put("n", n).put("d", d))
        }
        if (NUMLINE.containsMatchIn(q)) {
            val n = Regex("""-?\d+""").findAll(q).map { it.value.toInt() }.filter { it in -10..10 }.toList()
            val p = JSONObject().put("from", -6).put("to", 6).put("mark", JSONArray().put(n.getOrElse(0) { 2 }))
            if (n.size >= 2) p.put("jump", n[1])
            return scene("number_line", p)
        }
        // A polynomial in x: "y = 2x + 1", "x² − 5x + 6 के शून्यक", "graph of 3x - 2".
        if (GRAPH.containsMatchIn(q) || q.contains("y =") || q.contains("y=")) {
            val e = EXPR.findAll(q.substringAfter("y =").substringAfter("y=")).map { it.value.trim() }
                .filter { it.any { c -> c.isDigit() } || it.length > 1 }.maxByOrNull { it.length } ?: return null
            val f = { x: Double -> CopyCheck.value(e.substringBefore('='), x) }
            val f0 = f(0.0) ?: return null; val f1 = f(1.0) ?: return null; val fm = f(-1.0) ?: return null
            val a = (f1 + fm) / 2 - f0; val b = (f1 - fm) / 2
            val f2 = f(2.0) ?: return null
            if (kotlin.math.abs(a * 4 + b * 2 + f0 - f2) > 1e-6) return null          // not a polynomial of degree ≤ 2
            if (kotlin.math.abs(a) > 1e-9) return scene("quadratic_graph", JSONObject().put("a", a).put("b", b).put("c", f0))
            if (kotlin.math.abs(b) > 1e-9) return scene("line_graph", JSONObject().put("m", b).put("c", f0))
        }
        return null
    }

    private val CURRENT = rx("""\bcurrent\b|धारा|\bampere|ऐम्पियर|एम्पियर""")
    private val ZEROES = rx("""zeroe?s|roots|solve|शून्यक|मूल|हल""")
    private val EXACT = mapOf(
        "sin" to mapOf(0 to "0", 30 to "1/2", 45 to "1/√2", 60 to "√3/2", 90 to "1"),
        "cos" to mapOf(0 to "1", 30 to "√3/2", 45 to "1/√2", 60 to "1/2", 90 to "0"),
        "tan" to mapOf(0 to "0", 30 to "1/√3", 45 to "1", 60 to "√3"))

    private fun num(v: Double): String = if (kotlin.math.abs(v - kotlin.math.round(v)) < 1e-9) kotlin.math.round(v).toLong().toString()
        else "%.2f".format(v).trimEnd('0').trimEnd('.')

    /**
     * The answer worked out in code for the three kinds whose numbers the scene already holds: a trig ratio of
     * one angle ("sin 30 का मान"), the current from V and R, the zeroes of a quadratic. Null for anything else
     * (the normal answer runs). The model said "30" for sin 30 and "4 Ω" for a current: these are sums, not
     * questions for a language model.
     */
    fun solved(q: String, lang: String): String? {
        val hi = lang == "hi"
        val trig = TRIG.findAll(q).toList()
        if (trig.size == 1 && nums(q).size == 1) {
            val f = trig[0].groupValues[1].lowercase(); val d = trig[0].groupValues[2].toInt()
            if (d in 0..90 && !(f == "tan" && d == 90)) {
                val r = Math.toRadians(d.toDouble())
                val v = when (f) { "sin" -> Math.sin(r); "cos" -> Math.cos(r); else -> Math.tan(r) }
                val exact = EXACT[f]?.get(d)
                return "$f $d° = " + (if (exact != null && exact != num(v)) "$exact ≈ ${num(v)}" else num(v))
            }
        }
        if (OHM.containsMatchIn(q) && CURRENT.containsMatchIn(q)) {
            val v = VOLT.find(q)?.groupValues?.get(1)?.toDouble(); val r = RES.find(q)?.groupValues?.get(1)?.toDouble()
            if (v != null && r != null && r > 0)
                return (if (hi) "धारा I = V ÷ R = ${num(v)} ÷ ${num(r)} = ${num(v / r)} ऐम्पियर (A)"
                        else "Current I = V ÷ R = ${num(v)} ÷ ${num(r)} = ${num(v / r)} A (ampere)")
        }
        if (ZEROES.containsMatchIn(q)) {
            val o = forQuestion(q, lang)?.let { JSONObject(it) } ?: return null
            if (o.getString("t") != "quadratic_graph") return null
            val p = o.getJSONObject("p"); val a = p.getDouble("a"); val b = p.getDouble("b"); val c = p.getDouble("c")
            val disc = b * b - 4 * a * c
            if (disc < -1e-9) return if (hi) "इसके कोई वास्तविक शून्यक नहीं हैं (b² − 4ac = ${num(disc)} < 0)।"
                else "It has no real zeroes (b² − 4ac = ${num(disc)} < 0)."
            val s = Math.sqrt(maxOf(0.0, disc))
            val roots = listOf((-b - s) / (2 * a), (-b + s) / (2 * a)).sorted().map { num(it) }.distinct()
            return if (hi) "शून्यक: x = ${roots.joinToString(" और ")}" else "Zeroes: x = ${roots.joinToString(" and ")}"
        }
        return null
    }

    /** A scene the model wrote is played only when it names a known template with numeric params. */
    fun valid(json: String): Boolean = try {
        val o = JSONObject(json)
        o.getString("t") in TEMPLATES && o.optJSONObject("p")?.let { p -> p.keys().asSequence().all { k ->
            val v = p.get(k); v is Number || (v is JSONArray && (0 until v.length()).all { v.get(it) is Number }) } } ?: true
    } catch (_: Exception) { false }
}
