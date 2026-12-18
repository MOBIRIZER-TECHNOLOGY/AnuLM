package ai.anulm.mobile

import android.graphics.Bitmap
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.devanagari.DevanagariTextRecognizerOptions

/** Printed text in a photo, on the phone: ML Kit's bundled Devanagari recognizer (it reads Latin letters
 *  and digits too). Offline; the photo goes nowhere. Call off the main thread. */
object Ocr {
    private val recognizer by lazy { TextRecognition.getClient(DevanagariTextRecognizerOptions.Builder().build()) }

    /** [width]: the line's box width in photo pixels (for marks drawn on the photo, PhotoMarks.kt). */
    class Line(val text: String, val top: Int, val left: Int, val height: Int, val confidence: Float, val width: Int = 0)

    /** Lines in reading order: top to bottom, then left to right within a band of one line height. */
    fun lines(bmp: Bitmap): List<Line> {
        val r = Tasks.await(recognizer.process(InputImage.fromBitmap(bmp, 0)))
        val out = r.textBlocks.flatMap { b -> b.lines.map { l ->
            val box = l.boundingBox
            Line(l.text, box?.top ?: 0, box?.left ?: 0, box?.height() ?: 0, l.confidence, box?.width() ?: 0)
        } }
        val h = out.map { it.height }.sorted().getOrElse(out.size / 2) { 20 }.coerceAtLeast(1)
        return out.sortedWith(compareBy<Line> { it.top / h }.thenBy { it.left })
    }
}
