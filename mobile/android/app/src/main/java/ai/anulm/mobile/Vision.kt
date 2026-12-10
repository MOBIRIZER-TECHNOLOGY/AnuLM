package ai.anulm.mobile

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.content.ContentResolver
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The image input SigLIP was trained with (timm's eval transform for vit_base_patch16_siglip_224):
 * short side to 248 with PIL's bicubic filter (antialiased: the filter widens when shrinking),
 * centre crop 224, then (x/255 - 0.5) / 0.5, as (3, 224, 224) channel-major floats.
 *
 * The resize follows Pillow's ImagingResample: horizontal pass, then vertical, each rounded back
 * to 8 bits, cubic a = -0.5, support 2 x scale. Android's own scaling is bilinear and aliased, and
 * would give the model a different picture from the one the PC tests.
 */
object Vision {
    const val SIDE = 224
    private const val SHORT = 248

    /** Short side kept when decoding: twice the model's 248, so the bicubic resize still has detail. */
    private const val KEEP = 448

    /** Halvings that keep the short side at least [KEEP]: a 50 MP photo decoded whole needs 200 MB,
     *  more than an app may use on a 4 GB phone (it failed with OutOfMemoryError). */
    fun sampleSize(w: Int, h: Int): Int {
        var s = 1
        while (min(w, h) / (s * 2) >= KEEP) s *= 2
        return s
    }

    fun load(file: File): Bitmap =
        if (Build.VERSION.SDK_INT >= 28) decode(ImageDecoder.createSource(file))
        else legacy { BitmapFactory.decodeFile(file.absolutePath, it) } ?: error("cannot decode ${file.name}")

    /** A photo from the picker. Call off the main thread: decoding takes up to a second. */
    fun load(cr: ContentResolver, uri: Uri): Bitmap =
        if (Build.VERSION.SDK_INT >= 28) decode(ImageDecoder.createSource(cr, uri))
        else legacy { o -> cr.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, o) } } ?: error("cannot decode photo")

    private fun decode(src: ImageDecoder.Source): Bitmap =
        ImageDecoder.decodeBitmap(src) { d, info, _ ->
            d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE                   // also applies EXIF rotation
            d.setTargetSampleSize(sampleSize(info.size.width, info.size.height))
        }

    private fun legacy(read: (BitmapFactory.Options) -> Bitmap?): Bitmap? {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        read(o)
        return read(BitmapFactory.Options().apply { inSampleSize = sampleSize(o.outWidth, o.outHeight) })
    }

    /** Returns 3 x 224 x 224 floats in [-1, 1]. */
    fun pixels(src: Bitmap): FloatArray {
        val bmp = if (src.config == Bitmap.Config.ARGB_8888) src else src.copy(Bitmap.Config.ARGB_8888, false)
        val w = bmp.width; val h = bmp.height
        val s = SHORT.toDouble() / min(w, h)
        val nw = if (w <= h) SHORT else (w * s).toInt()               // torchvision truncates
        val nh = if (w <= h) (h * s).toInt() else SHORT
        val argb = IntArray(w * h); bmp.getPixels(argb, 0, w, 0, 0, w, h)
        val rgb = Array(3) { c -> IntArray(w * h) { (argb[it] shr (16 - 8 * c)) and 0xFF } }
        val left = ((nw - SIDE) / 2.0).roundToInt(); val top = ((nh - SIDE) / 2.0).roundToInt()
        val out = FloatArray(3 * SIDE * SIDE)
        for (c in 0 until 3) {
            val horiz = resample(rgb[c], w, h, nw, horizontal = true)          // nw x h
            val both = resample(horiz, nw, h, nh, horizontal = false)          // nw x nh
            for (y in 0 until SIDE) for (x in 0 until SIDE)
                out[c * SIDE * SIDE + y * SIDE + x] = (both[(y + top) * nw + x + left] / 255f - 0.5f) / 0.5f
        }
        return out
    }

    private fun cubic(x0: Double): Double {
        val a = -0.5
        val x = abs(x0)
        return when {
            x < 1.0 -> ((a + 2.0) * x - (a + 3.0)) * x * x + 1
            x < 2.0 -> (((x - 5) * x + 8) * x - 4) * a
            else -> 0.0
        }
    }

    /** One Pillow resampling pass along x (horizontal) or y, 8-bit in and out. */
    private fun resample(src: IntArray, w: Int, h: Int, outLen: Int, horizontal: Boolean): IntArray {
        val inLen = if (horizontal) w else h
        val scale = inLen.toDouble() / outLen
        val fs = max(scale, 1.0)
        val support = 2.0 * fs
        val ow = if (horizontal) outLen else w
        val oh = if (horizontal) h else outLen
        val dst = IntArray(ow * oh)
        for (i in 0 until outLen) {
            val center = (i + 0.5) * scale
            val lo = max((center - support + 0.5).toInt(), 0)
            val hi = min((center + support + 0.5).toInt(), inLen)
            val wt = DoubleArray(hi - lo) { cubic((it + lo - center + 0.5) / fs) }
            val sum = wt.sum()
            if (sum != 0.0) for (k in wt.indices) wt[k] /= sum
            val lines = if (horizontal) h else w
            for (l in 0 until lines) {
                var acc = 0.0
                for (k in wt.indices) {
                    val j = lo + k
                    acc += wt[k] * (if (horizontal) src[l * w + j] else src[j * w + l])
                }
                val v = acc.roundToInt().coerceIn(0, 255)
                if (horizontal) dst[l * ow + i] = v else dst[i * ow + l] = v
            }
        }
        return dst
    }
}
