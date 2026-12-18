package ai.anulm.mobile

import android.graphics.Bitmap

/**
 * Why a photo could not be read (UI points 26/27, the part that needs no in-app camera): too dark, or shaken
 * (blurry). Used only after the text reader found nothing, so it never stops a photo that worked; it turns
 * "could not read" into the one thing to change.
 */
object PhotoQuality {
    enum class Problem { DARK, BLURRY }

    /** [gray]: brightness 0..255 of a [w] x [h] picture, row by row. */
    fun problem(gray: IntArray, w: Int, h: Int): Problem? {
        if (w < 3 || h < 3 || gray.size < w * h) return null
        val mean = gray.average()
        if (mean < 55) return Problem.DARK
        // variance of the Laplacian: sharp writing has strong local edges, a shaken photo has almost none
        var sum = 0.0; var sum2 = 0.0; var n = 0
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            val i = y * w + x
            val l = (4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - w] - gray[i + w]).toDouble()
            sum += l; sum2 += l * l; n++
        }
        val v = sum2 / n - (sum / n) * (sum / n)
        return if (v < BLUR_VAR) Problem.BLURRY else null
    }

    const val BLUR_VAR = 25.0

    fun problem(bmp: Bitmap): Problem? {
        val w = 320.coerceAtMost(bmp.width); val h = (bmp.height.toLong() * w / bmp.width).toInt().coerceAtLeast(3)
        val s = Bitmap.createScaledBitmap(bmp, w, h, true)
        val px = IntArray(w * h); s.getPixels(px, 0, w, 0, 0, w, h)
        val g = IntArray(px.size) { val c = px[it]; ((c shr 16 and 255) * 299 + (c shr 8 and 255) * 587 + (c and 255) * 114) / 1000 }
        return problem(g, w, h)
    }

    fun advice(p: Problem?, lang: String): String? = when (p) {
        Problem.DARK -> tr(lang, "The photo is too dark. Go near a window or light and take it again.", "फ़ोटो बहुत अँधेरी है। खिड़की या रोशनी के पास जाकर फिर से लो।")
        Problem.BLURRY -> tr(lang, "The photo is blurry. Hold the phone still for a moment, then take it again.", "फ़ोटो धुँधली है। फ़ोन को एक पल स्थिर रखकर फिर से लो।")
        null -> null
    }

    /** Spoken as the camera opens. */
    fun guide(copy: Boolean, lang: String) = if (copy)
        tr(lang, "Keep your copy flat, in good light, with the whole answer in the frame.", "कॉपी सीधी रखो, रोशनी में, और पूरा उत्तर फ़्रेम में दिखे।")
    else tr(lang, "Keep the page flat, in good light, with the whole page in the frame.", "पेज सीधा रखो, रोशनी में, और पूरा पेज फ़्रेम में दिखे।")
}
