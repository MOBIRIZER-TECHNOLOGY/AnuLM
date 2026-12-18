package ai.anulm.mobile

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF

/**
 * UI point 30: the copy check's marks drawn on the photo itself, on the lines the child wrote: a green box and ✓ on a
 * right line, a red box and ✗ on a wrong one, an orange ? where the photo was hard to read (never marked down).
 * The question copied at the top and lines with nothing to check get no mark.
 */
object PhotoMarks {
    enum class Kind { RIGHT, WRONG, UNSURE }
    class Box(val left: Int, val top: Int, val right: Int, val bottom: Int, val kind: Kind)

    /** Boxes for the OCR [lines] and the check's marks: CopyCheck judged the non-blank lines, in the same order. */
    fun boxes(lines: List<Ocr.Line>, marks: List<CopyCheck.Mark>): List<Box> {
        val kept = lines.filter { it.text.isNotBlank() }
        return kept.zip(marks).mapNotNull { (l, m) ->
            val kind = when (m) {
                CopyCheck.Mark.RIGHT -> Kind.RIGHT
                CopyCheck.Mark.WRONG -> Kind.WRONG
                CopyCheck.Mark.UNCLEAR -> Kind.UNSURE
                else -> return@mapNotNull null
            }
            if (l.width <= 0 || l.height <= 0) null
            else Box(l.left, l.top, l.left + l.width, l.top + l.height, kind)
        }
    }

    /** A copy of [src] with [boxes] drawn on it. */
    fun draw(src: Bitmap, boxes: List<Box>): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val stroke = (out.width / 250f).coerceAtLeast(3f)
        for (b in boxes) {
            val col = when (b.kind) { Kind.RIGHT -> 0xFF2E7D32.toInt(); Kind.WRONG -> 0xFFD32F2F.toInt(); Kind.UNSURE -> 0xFFEF6C00.toInt() }
            val pad = stroke * 2
            val r = RectF(b.left - pad, b.top - pad, b.right + pad, b.bottom + pad)
            c.drawRoundRect(r, pad * 2, pad * 2, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = col; alpha = 40; style = Paint.Style.FILL })
            c.drawRoundRect(r, pad * 2, pad * 2, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = col; style = Paint.Style.STROKE; strokeWidth = stroke })
            // the sign in a filled circle just right of the line (inside the photo)
            val h = (b.bottom - b.top).toFloat().coerceAtLeast(24f)
            val rad = h * 0.6f
            val cx = (r.right + rad + stroke).coerceAtMost(out.width - rad - 1)
            val cy = (b.top + b.bottom) / 2f
            c.drawCircle(cx, cy, rad, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = col })
            val sign = when (b.kind) { Kind.RIGHT -> "✓"; Kind.WRONG -> "✗"; Kind.UNSURE -> "?" }
            val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = rad * 1.3f; textAlign = Paint.Align.CENTER; isFakeBoldText = true }
            c.drawText(sign, cx, cy - (tp.descent() + tp.ascent()) / 2, tp)
        }
        return out
    }
}
