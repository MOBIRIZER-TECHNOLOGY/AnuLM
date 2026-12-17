package ai.anulm.mobile

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign

/**
 * Our own subject pictures, drawn in code (no image files, no emoji): crisp at any size, one colour, the same on
 * every phone. Emoji looked different from phone to phone and the maths one (➗) came out grey on purple.
 * Maths: + − × ÷; science: a flask with bubbles; English: "Aa"; Hindi: अ; social science: a globe; other: a book.
 * [color] is the line colour (white on a subject's gradient; the subject colour on a light chip).
 */
@Composable
fun SubjectIcon(key: String, modifier: Modifier, color: Color = Color.White) {
    if (key == "hindi") {
        // A letter is best drawn by the font: the bundled Noto Sans Devanagari.
        BoxWithConstraints(modifier, contentAlignment = Alignment.Center) {
            val px = with(LocalDensity.current) { (minOf(maxWidth, maxHeight) * 0.78f).toSp() }
            Text("अ", color = color, fontSize = px, fontFamily = Devanagari, fontWeight = FontWeight.SemiBold, textAlign = TextAlign.Center,
                lineHeight = px, modifier = Modifier.offset(0f, -0.06f))
        }
        return
    }
    Box(modifier) {
        Canvas(Modifier.fillMaxSize()) {
            val u = minOf(size.width, size.height) / 24f          // drawn on a 24 x 24 grid, centred
            val ox = (size.width - 24f * u) / 2f; val oy = (size.height - 24f * u) / 2f
            fun p(x: Float, y: Float) = Offset(ox + x * u, oy + y * u)
            val line = Stroke(width = 2.2f * u, cap = StrokeCap.Round, join = StrokeJoin.Round)
            fun seg(x0: Float, y0: Float, x1: Float, y1: Float, w: Float = 2.2f) =
                drawLine(color, p(x0, y0), p(x1, y1), strokeWidth = w * u, cap = StrokeCap.Round)
            when (key) {
                "maths" -> {
                    val w = 2.6f
                    seg(6.5f, 3f, 6.5f, 10f, w); seg(3f, 6.5f, 10f, 6.5f, w)                     // +
                    seg(14f, 6.5f, 21f, 6.5f, w)                                                // −
                    seg(3.9f, 14.4f, 9.1f, 19.6f, w); seg(9.1f, 14.4f, 3.9f, 19.6f, w)         // ×
                    seg(14f, 17f, 21f, 17f, w)                                                  // ÷
                    drawCircle(color, 1.5f * u, p(17.5f, 13.4f)); drawCircle(color, 1.5f * u, p(17.5f, 20.6f))
                }
                "science" -> science(color, u, ::p, line)
                "english" -> {
                    // "A": two legs and a bar
                    seg(2.5f, 19f, 7.5f, 5f); seg(7.5f, 5f, 12.5f, 19f); seg(4.6f, 14f, 10.4f, 14f)
                    // "a": a bowl and its stem
                    drawCircle(color, 3.4f * u, p(17.4f, 15.4f), style = line)
                    seg(20.8f, 11.4f, 20.8f, 19f)
                }
                "social" -> {
                    val c = p(12f, 11f); val r = 8.2f * u
                    drawCircle(color, r, c, style = line)
                    // two meridians and the equator, two latitude lines
                    drawOval(color, Offset(c.x - r * 0.42f, c.y - r), Size(r * 0.84f, 2 * r), style = Stroke(1.6f * u))
                    seg(12f, 2.8f, 12f, 19.2f, 1.6f)
                    seg(3.8f, 11f, 20.2f, 11f, 1.6f)
                    seg(5.4f, 6.8f, 18.6f, 6.8f, 1.4f); seg(5.4f, 15.2f, 18.6f, 15.2f, 1.4f)
                    // the stand
                    seg(12f, 19.2f, 12f, 21.6f); seg(8f, 21.8f, 16f, 21.8f)
                }
                else -> {
                    // an open book
                    val l = Path().apply { moveTo(p(12f, 7f).x, p(12f, 7f).y); quadraticTo(p(7f, 4.5f).x, p(7f, 4.5f).y, p(2.5f, 5.5f).x, p(2.5f, 5.5f).y)
                        lineTo(p(2.5f, 19f).x, p(2.5f, 19f).y); quadraticTo(p(7f, 18f).x, p(7f, 18f).y, p(12f, 20.5f).x, p(12f, 20.5f).y)
                        quadraticTo(p(17f, 18f).x, p(17f, 18f).y, p(21.5f, 19f).x, p(21.5f, 19f).y); lineTo(p(21.5f, 5.5f).x, p(21.5f, 5.5f).y)
                        quadraticTo(p(17f, 4.5f).x, p(17f, 4.5f).y, p(12f, 7f).x, p(12f, 7f).y); close() }
                    drawPath(l, color, style = line)
                    seg(12f, 7f, 12f, 20.5f, 1.8f)
                }
            }
        }
    }
}

/** Moves a laid-out child up or down by a share of its own height (a font's letter box is not its ink box). */
private fun Modifier.offset(x: Float, yFraction: Float): Modifier = this.then(
    Modifier.layout { m, c ->
        val pl = m.measure(c)
        layout(pl.width, pl.height) { pl.place((pl.width * x).toInt(), (pl.height * yFraction).toInt()) }
    })

/** A conical flask, half full, with two bubbles. */
private fun DrawScope.science(color: Color, u: Float, p: (Float, Float) -> Offset, line: Stroke) {
    fun P(x: Float, y: Float) = p(x, y)
    val outline = Path().apply {
        moveTo(P(9.5f, 3f).x, P(9.5f, 3f).y); lineTo(P(9.5f, 9.5f).x, P(9.5f, 9.5f).y)
        lineTo(P(4f, 18.6f).x, P(4f, 18.6f).y)
        quadraticTo(P(3f, 21f).x, P(3f, 21f).y, P(5.8f, 21f).x, P(5.8f, 21f).y)
        lineTo(P(18.2f, 21f).x, P(18.2f, 21f).y)
        quadraticTo(P(21f, 21f).x, P(21f, 21f).y, P(20f, 18.6f).x, P(20f, 18.6f).y)
        lineTo(P(14.5f, 9.5f).x, P(14.5f, 9.5f).y); lineTo(P(14.5f, 3f).x, P(14.5f, 3f).y)
    }
    // the liquid: the flask below y = 14, filled softly
    val liquid = Path().apply {
        moveTo(P(6.7f, 14f).x, P(6.7f, 14f).y); lineTo(P(4f, 18.6f).x, P(4f, 18.6f).y)
        quadraticTo(P(3f, 21f).x, P(3f, 21f).y, P(5.8f, 21f).x, P(5.8f, 21f).y)
        lineTo(P(18.2f, 21f).x, P(18.2f, 21f).y)
        quadraticTo(P(21f, 21f).x, P(21f, 21f).y, P(20f, 18.6f).x, P(20f, 18.6f).y)
        lineTo(P(17.3f, 14f).x, P(17.3f, 14f).y); close()
    }
    drawPath(liquid, color.copy(alpha = color.alpha * 0.45f))
    drawPath(outline, color, style = line)
    drawLine(color, P(8f, 3f), P(16f, 3f), strokeWidth = 2.2f * u, cap = StrokeCap.Round)   // the rim
    drawCircle(color, 1.3f * u, P(10.5f, 17.5f)); drawCircle(color, 0.9f * u, P(13.8f, 16f))
    drawCircle(color, 0.8f * u, P(12.2f, 11.6f), style = Stroke(1.2f * u))
}
