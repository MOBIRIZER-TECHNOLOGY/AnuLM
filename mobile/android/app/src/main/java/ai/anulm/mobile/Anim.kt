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
    val TEMPLATES = setOf("line_graph", "quadratic_graph", "right_triangle", "unit_circle", "ap_bars", "number_line", "ohm", "fraction",
        // Class 6 (see it move): docs/ANIM_SCENES.md
        "fraction_pizza", "fraction_equiv", "fraction_add", "water_cycle", "angle_types", "perimeter_walk", "magnets", "day_night",
        "dot_patterns", "factor_rect", "tally_bars", "symmetry_fold", "thermometer", "timeline")

    /** The drawing pieces a free scene ({"t": "items"}) may use: the engine's primitives (window.primitives). */
    val PRIMITIVES = setOf("axes", "plot", "line", "arrow", "poly", "rect", "circle", "sector", "dot", "arc", "text", "emoji", "bar",
        "angle", "sun", "cloud", "sea", "rise", "drops", "flow", "walker", "magnet", "earth")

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

    private val WATER_CYCLE = rx("""water cycle|जल[ -]?चक्र|evaporat\w* .*condens|वाष्पन.*संघनन""")
    private val MAGNET = rx("""magnet|चुंबक|चुम्बक""")
    private val POLES = rx("""pole|ध्रुव|attract|repel|आकर्ष|प्रतिकर्ष""")
    private val DAY_NIGHT = rx("""day and night|night and day|दिन और रात|दिन-रात|रात और दिन|rotation of the earth|पृथ्वी का घूर्णन|पृथ्वी के घूर्णन""")
    private val ANGLE_KINDS = rx("""(types|kinds) of angles?|acute|obtuse|कोण के प्रकार|न्यून कोण|अधिक कोण|ऋजु कोण""")
    private val PERIMETER = rx("""perimeter|परिमाप""")
    private val FRAC_ADD = Regex("""(\d{1,2})\s*/\s*(\d{1,2})\s*\+\s*(\d{1,2})\s*/\s*(\d{1,2})""")
    private val EQUIV = rx("""equivalent fraction|तुल्य भिन्न|समतुल्य भिन्न""")
    private val PIZZA = rx("""pizza|पिज़्ज़ा|पिज्जा|roti|रोटी""")
    private val DOTS = rx("""triangular numbers?|त्रिकोणीय संख्या|square numbers?|वर्ग संख्या""")
    private val TALLY = rx("""tally|मिलान चिह्न|टैली""")
    private val SYMMETRY = rx("""symmetr|सममित|सममिति""")
    private val THERMO = rx("""thermometer|तापमापी|body temperature|शरीर का (सामान्य )?ताप""")
    private val BCE = rx("""\bBCE\b|ई\.\s?पू\.|ईसा पूर्व|timeline|समय-?रेखा""")
    private val FACTORS = rx("""(?:factors of|factor of)\s*(\d{1,2})\b|(\d{1,2})\s*के\s*(?:सभी\s*)?गुणनखंड""")

    private fun nums(s: String) = Regex("""\d+(?:\.\d+)?""").findAll(s).map { it.value.toDouble() }.toList()

    /** The scene JSON for [q], or null. */
    fun forQuestion(q: String, lang: String): String? {
        fun scene(t: String, p: JSONObject) = JSONObject().put("t", t).put("p", p).put("lang", lang).toString()
        // Class 6 scenes first: words that only these questions use.
        if (WATER_CYCLE.containsMatchIn(q)) return scene("water_cycle", JSONObject())
        if (MAGNET.containsMatchIn(q) && POLES.containsMatchIn(q)) return scene("magnets", JSONObject())
        if (DAY_NIGHT.containsMatchIn(q)) return scene("day_night", JSONObject())
        if (ANGLE_KINDS.containsMatchIn(q)) return scene("angle_types", JSONObject())
        if (DOTS.containsMatchIn(q)) return scene("dot_patterns", JSONObject())
        if (TALLY.containsMatchIn(q)) return scene("tally_bars", JSONObject())
        if (SYMMETRY.containsMatchIn(q)) return scene("symmetry_fold", JSONObject())
        if (THERMO.containsMatchIn(q)) return scene("thermometer", JSONObject())
        if (BCE.containsMatchIn(q)) return scene("timeline", JSONObject())
        FACTORS.find(q)?.let { m ->
            val n = (m.groupValues[1].ifEmpty { m.groupValues[2] }).toInt()
            if (n in 4..24) return scene("factor_rect", JSONObject().put("n", n).put("p", 7))
        }
        if (PERIMETER.containsMatchIn(q)) {
            val n = nums(q).filter { it >= 1 && it <= 30 && it == Math.floor(it) }
            if (n.size >= 2 && !q.contains("square", true) && !q.contains("वर्ग")) return scene("perimeter_walk", JSONObject().put("l", n[0].toInt()).put("b", n[1].toInt()))
        }
        FRAC_ADD.find(q)?.let { m ->
            val (a, d1, b, d2) = m.destructured
            if (d1 == d2 && d1.toInt() in 2..12 && a.toInt() + b.toInt() <= d1.toInt())
                return scene("fraction_add", JSONObject().put("a", a.toInt()).put("b", b.toInt()).put("d", d1.toInt()))
        }
        if (EQUIV.containsMatchIn(q)) {
            val m = FRAC_NUM.find(q)
            val n = m?.groupValues?.get(1)?.toInt() ?: 1; val d = m?.groupValues?.get(2)?.toInt() ?: 2
            if (d in 1..6 && n in 0..d) return scene("fraction_equiv", JSONObject().put("n", n).put("d", d).put("times", JSONArray().put(2).put(if (d <= 3) 4 else 3)))
        }
        if (PIZZA.containsMatchIn(q)) {
            val m = FRAC_NUM.find(q)
            val n = m?.groupValues?.get(1)?.toInt() ?: 3; val d = m?.groupValues?.get(2)?.toInt() ?: 8
            if (d in 2..12 && n in 0..d) return scene("fraction_pizza", JSONObject().put("n", n).put("d", d))
        }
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

    /**
     * A scene the model wrote is played only when it is safe and small: a known template with numeric params
     * (numbers or lists of numbers), or a free scene ({"t": "items"}) made only of [PRIMITIVES] whose fields are
     * numbers, short texts ({"hi","en"} or a string), true/false, points or lists of points. Never code: the
     * engine has no eval except its own little x-expression for "plot", which it checks itself.
     */
    fun valid(json: String): Boolean = try {
        val o = JSONObject(json)
        val t = o.getString("t")
        if (o.has("lang") && o.optString("lang") !in setOf("hi", "en")) false
        else if (t == "items") validItems(o)
        else t in TEMPLATES && o.optJSONObject("p")?.let { p -> p.keys().asSequence().all { k ->
            val v = p.get(k); v is Number || (v is JSONArray && (0 until v.length()).all { v.get(it) is Number }) } } ?: true
    } catch (_: Exception) { false }

    const val MAX_STEPS = 12
    const val MAX_ITEMS = 120
    const val MAX_TEXT = 80

    private fun validItems(o: JSONObject): Boolean {
        o.optJSONArray("view")?.let { v -> if (v.length() != 4 || (0 until 4).any { v.get(it) !is Number }) return false
            if (v.getDouble(1) <= v.getDouble(0) || v.getDouble(3) <= v.getDouble(2)) return false }
        val steps = o.optJSONArray("steps") ?: JSONArray().put(JSONObject().put("items", o.optJSONArray("items") ?: return false))
        if (steps.length() !in 1..MAX_STEPS) return false
        var items = 0
        for (i in 0 until steps.length()) {
            val st = steps.optJSONObject(i) ?: return false
            st.optJSONObject("say")?.let { if (!textOk(it)) return false }
            val its = st.optJSONArray("items") ?: JSONArray()
            items += its.length()
            if (items > MAX_ITEMS) return false
            for (j in 0 until its.length()) if (!itemOk(its.optJSONObject(j) ?: return false)) return false
        }
        return true
    }

    private fun textOk(v: Any?): Boolean = when (v) {
        is String -> v.length <= MAX_TEXT * 3 && '<' !in v
        is JSONObject -> v.keys().asSequence().all { it in setOf("hi", "en") && textOk(v.get(it)) }
        else -> false
    }

    private fun itemOk(it: JSONObject): Boolean {
        if (it.optString("t") !in PRIMITIVES) return false
        for (k in it.keys()) {
            val v = it.get(k)
            val ok = when (k) {
                "t" -> true
                "f" -> v is String && v.length <= 40 && Regex("""[-+*/^().\dx ]*""").matches(v.replace(Regex("sin|cos|tan|sqrt|abs"), ""))
                "text", "label", "mark" -> (v is String && v.length <= MAX_TEXT && '<' !in v) || (v is JSONObject && textOk(v)) || v is Number
                "c", "edge", "lc" -> v is String && (v.matches(Regex("[a-z]{1,8}")) || v.matches(Regex("#[0-9a-fA-F]{6}")))
                "align" -> v in setOf("left", "center", "right")
                else -> v is Number || v is Boolean || numbers(v)
            }
            if (!ok) return false
        }
        return true
    }

    /** A list of numbers, or a list of such lists (points). */
    private fun numbers(v: Any?): Boolean = v is JSONArray && v.length() <= 200 &&
        (0 until v.length()).all { v.get(it) is Number || (v.get(it) as? JSONArray)?.let { a -> a.length() <= 4 && (0 until a.length()).all { k -> a.get(k) is Number } } == true }

    // ---------------------------------------------------------------- "See it move" for a chapter
    /** A ready scene for a chapter screen: its name in both languages and the scene JSON (without "lang"). */
    data class Scene(val id: String, val en: String, val hi: String, val emoji: String, val spec: String) {
        fun title(lang: String) = if (lang == "hi") hi else en
        /** The scene to play, in [lang]. */
        fun json(lang: String): String = JSONObject(spec).put("lang", if (lang == "hi") "hi" else "en").toString()
    }

    private fun sc(id: String, en: String, hi: String, emoji: String, t: String, p: JSONObject = JSONObject()) =
        Scene(id, en, hi, emoji, JSONObject().put("t", t).put("p", p).toString())

    /** The chapters of the Class 6 packs that have live animations ("packId|chapter_no"). */
    val CHAPTER_SCENES: Map<String, List<Scene>> = mapOf(
        "class6_maths|7" to listOf(
            sc("pizza", "Pizza fractions", "पिज़्ज़ा से भिन्न", "🍕", "fraction_pizza", JSONObject().put("n", 3).put("d", 8)),
            sc("equiv", "Equivalent fractions", "तुल्य भिन्न", "🍫", "fraction_equiv", JSONObject().put("n", 1).put("d", 2).put("times", JSONArray().put(2).put(4))),
            sc("add", "Adding like fractions", "समान भिन्नों का जोड़", "🧮", "fraction_add", JSONObject().put("a", 1).put("b", 2).put("d", 5))),
        "class6_maths|2" to listOf(sc("angles", "Kinds of angles", "कोण के प्रकार", "📐", "angle_types")),
        "class6_maths|1" to listOf(sc("dots", "Triangle and square numbers", "त्रिकोणीय और वर्ग संख्याएँ", "🔺", "dot_patterns")),
        "class6_maths|4" to listOf(sc("tally", "Tally marks to a bar graph", "मिलान चिह्न से दंड आलेख", "📊", "tally_bars")),
        "class6_maths|5" to listOf(sc("factors", "Factors with counters", "गोटियों से गुणनखंड", "🔵", "factor_rect", JSONObject().put("n", 12).put("p", 7))),
        "class6_maths|9" to listOf(sc("fold", "Fold and match", "मोड़ो और मिलाओ", "🦋", "symmetry_fold")),
        "class6_maths|6" to listOf(sc("perimeter", "Walk round a rectangle", "आयत के चारों ओर", "🐜", "perimeter_walk", JSONObject().put("l", 6).put("b", 4))),
        "class6_maths|10" to listOf(sc("numline", "Jumps on the number line", "संख्या रेखा पर छलाँग", "🦘", "number_line",
            JSONObject().put("from", -6).put("to", 6).put("mark", JSONArray().put(2)).put("jump", -5))),
        "class6_science|8" to listOf(sc("water", "The water cycle", "जल चक्र", "💧", "water_cycle")),
        "class6_science|4" to listOf(sc("magnets", "Magnets attract and repel", "चुंबक: आकर्षण और प्रतिकर्षण", "🧲", "magnets")),
        "class6_science|12" to listOf(sc("daynight", "Day and night", "दिन और रात", "🌍", "day_night")),
        "class6_science|7" to listOf(sc("thermo", "Reading a thermometer", "तापमापी पढ़ो", "🌡️", "thermometer", JSONObject().put("t", 37).put("fever", 39))),
        "class6_social|4" to listOf(sc("timeline", "BCE and CE on a timeline", "समय-रेखा पर ई.पू. और ईसवी", "⏳", "timeline", JSONObject().put("a", 300).put("b", 100))),
    )

    fun forChapter(packId: String, chapterNo: Int): List<Scene> = CHAPTER_SCENES["$packId|$chapterNo"].orEmpty()
}
