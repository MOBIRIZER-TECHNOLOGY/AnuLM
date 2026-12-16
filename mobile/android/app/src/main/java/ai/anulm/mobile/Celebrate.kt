package ai.anulm.mobile

import android.view.HapticFeedbackConstants
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Celebrations, drawn on a Canvas (no images, no libraries): light enough for a mid phone.
 *
 *  - [CelebrateKind.STAR]     a right answer: a star pops in the middle and small stars fly out (~1.2 s).
 *  - [CelebrateKind.CONFETTI] a good practice score: confetti falls across the screen (~2.2 s).
 *  - [CelebrateKind.PARTY]    a chapter finished: confetti, a star burst and a big message card; a tap closes it.
 *
 * Use it from any screen in two lines:
 * ```
 * val party = rememberCelebrator()
 * Box { ...screen...; CelebrationHost(party) }     // on top of the screen
 * party.fire(CelebrateKind.STAR)                    // or fire(CelebrateKind.PARTY, "अध्याय पूरा!")
 * ```
 * Or put [Celebrate] in a Box yourself and drop it in [onDone]. STAR and CONFETTI never take touches.
 */
enum class CelebrateKind(val ms: Int) { STAR(1200), CONFETTI(2200), PARTY(3600) }

/** Holds the celebration on screen now; [fire] starts one (a new one replaces the old). */
class Celebrator {
    internal var now by mutableStateOf<Shown?>(null)
    private var n = 0
    internal class Shown(val id: Int, val kind: CelebrateKind, val message: String?)
    fun fire(kind: CelebrateKind = CelebrateKind.STAR, message: String? = null) { now = Shown(++n, kind, message) }
    fun clear() { now = null }
}

@Composable fun rememberCelebrator(): Celebrator = remember { Celebrator() }

/** Draws [c]'s celebration over whatever is under it in the parent Box. */
@Composable
fun CelebrationHost(c: Celebrator, modifier: Modifier = Modifier) {
    val s = c.now ?: return
    androidx.compose.runtime.key(s.id) { Celebrate(s.kind, s.message, modifier) { if (c.now?.id == s.id) c.clear() } }
}

/** One celebration that fills its parent and calls [onDone] when it has finished. */
@Composable
fun Celebrate(kind: CelebrateKind = CelebrateKind.STAR, message: String? = null, modifier: Modifier = Modifier, onDone: () -> Unit = {}) {
    val t = remember { Animatable(0f) }
    val pop = remember { Animatable(0f) }
    val view = LocalView.current
    var closing by remember { mutableStateOf(false) }
    val confetti = remember(kind) { if (kind == CelebrateKind.STAR) emptyList() else Confetti.make(if (kind == CelebrateKind.PARTY) 90 else 60, seed = kind.ordinal + 7) }
    val sparks = remember(kind) { if (kind == CelebrateKind.CONFETTI) emptyList() else Confetti.sparks(12) }
    LaunchedEffect(Unit) {
        view.performHapticFeedback(if (kind == CelebrateKind.STAR) HapticFeedbackConstants.CONTEXT_CLICK else HapticFeedbackConstants.LONG_PRESS)
        launch { pop.animateTo(1f, tween(420, easing = FastOutSlowInEasing)) }
        t.animateTo(1f, tween(kind.ms, easing = LinearEasing))
        onDone()
    }
    LaunchedEffect(closing) { if (closing) onDone() }
    Box(modifier.fillMaxSize()
        .then(if (kind == CelebrateKind.PARTY) Modifier.clickable(remember { MutableInteractionSource() }, null) { closing = true } else Modifier),
        contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val k = t.value
            if (confetti.isNotEmpty()) drawConfetti(confetti, k * kind.ms / 1000f, alpha = if (k > 0.8f) (1f - k) / 0.2f else 1f)
            if (sparks.isNotEmpty()) drawSparks(sparks, k.coerceAtMost(0.6f) / 0.6f)
        }
        if (kind != CelebrateKind.CONFETTI) {
            val p = pop.value
            val fade = if (t.value > 0.75f) (1f - t.value) / 0.25f else 1f
            Text("⭐", fontSize = 84.sp, modifier = Modifier.graphicsLayer {
                val s = Confetti.overshoot(p); scaleX = s; scaleY = s; alpha = fade.coerceIn(0f, 1f)
                rotationZ = (1f - p) * -40f
                translationY = if (kind == CelebrateKind.PARTY) -120.dp.toPx() else 0f
            })
        }
        if (kind == CelebrateKind.PARTY && message != null) {
            val fade = if (t.value > 0.85f) (1f - t.value) / 0.15f else 1f
            Surface(shape = RoundedCornerShape(28.dp), color = MaterialTheme.colorScheme.primaryContainer, shadowElevation = 8.dp,
                modifier = Modifier.padding(32.dp).graphicsLayer { val s = 0.6f + 0.4f * Confetti.overshoot(pop.value); scaleX = s; scaleY = s; alpha = fade.coerceIn(0f, 1f) }
                    .semantics { liveRegion = LiveRegionMode.Polite }) {
                Column(Modifier.padding(horizontal = 28.dp, vertical = 22.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("🎉", fontSize = 40.sp)
                    Text(message, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, textAlign = TextAlign.Center,
                        color = MaterialTheme.colorScheme.onPrimaryContainer, modifier = Modifier.padding(top = 6.dp))
                }
            }
        }
    }
}

/** A small burst of stars around a point, for inline use (a correct option, a star chip). Re-plays when [key] changes. */
@Composable
fun StarBurst(key: Any?, modifier: Modifier = Modifier) {
    val t = remember { Animatable(1f) }
    val sparks = remember { Confetti.sparks(8) }
    LaunchedEffect(key) { if (key != null) { t.snapTo(0f); t.animateTo(1f, tween(700, easing = FastOutSlowInEasing)) } }
    Canvas(modifier) { if (t.value < 1f) drawSparks(sparks, t.value) }
}

// ---------------------------------------------------------------- the maths (pure, tested in CelebrateTest)
object Confetti {
    val COLORS = listOf(0xFFFF5252, 0xFFFFC400, 0xFF00C853, 0xFF2979FF, 0xFFD500F9, 0xFFFF6D00, 0xFF00B8D4)
    /** One piece: start x (0..1 of the width), start y (fraction of height, above the top), speeds in heights per
     *  second, spin in degrees per second, colour, shape 0 = strip, 1 = dot, 2 = little star. */
    data class Piece(val x: Float, val y: Float, val vx: Float, val vy: Float, val spin: Float, val color: Long, val shape: Int, val size: Float)
    data class Spark(val angle: Float, val dist: Float, val color: Long, val size: Float)

    fun make(n: Int, seed: Int): List<Piece> {
        val r = java.util.Random(seed.toLong())
        return List(n) {
            Piece(r.nextFloat(), -0.05f - r.nextFloat() * 0.35f, (r.nextFloat() - 0.5f) * 0.25f, 0.25f + r.nextFloat() * 0.35f,
                (r.nextFloat() - 0.5f) * 720f, COLORS[r.nextInt(COLORS.size)], r.nextInt(3), 6f + r.nextFloat() * 6f)
        }
    }

    fun sparks(n: Int): List<Spark> = List(n) { i ->
        Spark((2 * PI * i / n).toFloat(), if (i % 2 == 0) 1f else 0.7f, COLORS[i % COLORS.size], if (i % 2 == 0) 9f else 6f)
    }

    /** Where a piece is after [sec] seconds, as fractions of the width and height (gravity adds a little speed, the
     *  sideways drift sways). */
    fun at(p: Piece, sec: Float): Pair<Float, Float> {
        val y = p.y + p.vy * sec + 0.12f * sec * sec
        val x = p.x + p.vx * sec + 0.02f * sin(sec * 4f + p.spin)
        return x to y
    }

    /** 0 → 1 with a little bounce past 1 (a pop). */
    fun overshoot(k: Float): Float {
        val c = 1.70158f + 1f
        val x = k.coerceIn(0f, 1f) - 1f
        return 1f + c * x * x * x + 1.70158f * x * x
    }
}

private fun DrawScope.drawConfetti(pieces: List<Confetti.Piece>, sec: Float, alpha: Float) {
    val a = alpha.coerceIn(0f, 1f)
    for (p in pieces) {
        val (fx, fy) = Confetti.at(p, sec)
        if (fy < -0.1f || fy > 1.1f) continue
        val c = Color(p.color).copy(alpha = a)
        val o = Offset(fx * size.width, fy * size.height)
        val s = p.size * density / 2.2f
        when (p.shape) {
            0 -> rotate(p.spin * sec, o) { drawRect(c, Offset(o.x - s, o.y - s / 2.5f), Size(s * 2, s / 1.25f)) }
            1 -> drawCircle(c, s / 1.5f, o)
            else -> rotate(p.spin * sec, o) { drawPath(star(o, s), c) }
        }
    }
}

private fun DrawScope.drawSparks(sparks: List<Confetti.Spark>, k: Float) {
    val e = 1f - (1f - k) * (1f - k)
    val r = size.minDimension * 0.32f
    val alpha = if (k > 0.6f) (1f - k) / 0.4f else 1f
    for (s in sparks) {
        val o = Offset(center.x + cos(s.angle) * r * s.dist * e, center.y + sin(s.angle) * r * s.dist * e)
        drawPath(star(o, s.size * density * (0.5f + e)), Color(s.color).copy(alpha = alpha.coerceIn(0f, 1f)))
    }
}

private fun star(c: Offset, r: Float): Path = Path().apply {
    for (i in 0 until 10) {
        val rr = if (i % 2 == 0) r else r * 0.45f
        val a = -PI / 2 + i * PI / 5
        val x = c.x + (cos(a) * rr).toFloat(); val y = c.y + (sin(a) * rr).toFloat()
        if (i == 0) moveTo(x, y) else lineTo(x, y)
    }
    close()
}
