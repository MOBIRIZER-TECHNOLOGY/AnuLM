package ai.anulm.mobile

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * AnuLM's brand colours (docs/BRANDING.md). The app icon is option B, "Speaking अ": a white speech
 * bubble with an indigo अ on an indigo-to-saffron tile, the same tile as the header logo.
 * The same values are in res/values/colors.xml (brand_*) for the icon, splash and window.
 */
object Brand {
    val Indigo = Color(0xFF26337A)      // primary; icon gradient start
    val IndigoDeep = Color(0xFF1A2360)
    val Saffron = Color(0xFFD9730D)     // icon gradient end (white text on it is too faint: use for shapes only)
    val SaffronText = Color(0xFFB35A00) // saffron dark enough for white text (4.8:1)
    val Marigold = Color(0xFFFFB627)    // bright accent: sparks, stars
    val Leaf = Color(0xFF1E9E6A)        // "checked" green accent
    val Sky = Color(0xFF7CC6FF)         // small sky accent
    val Cream = Color(0xFFFFF9F1)       // light background, light splash
    val Night = Color(0xFF12141C)       // dark background, dark splash
}

/**
 * The little AnuLM mark that shows where the model is answering: the round app icon and the
 * "AnuLM" wordmark, or only the icon when [small]. It follows the icon option chosen in
 * res/values/brand_icon.xml (drawable ic_anu_mark).
 */
@Composable
fun AnuBadge(modifier: Modifier = Modifier, small: Boolean = false) {
    if (small) {
        Image(painterResource(R.drawable.ic_anu_mark), contentDescription = "AnuLM", modifier = modifier.size(20.dp))
        return
    }
    Row(modifier.semantics(mergeDescendants = true) { contentDescription = "AnuLM" },
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        Image(painterResource(R.drawable.ic_anu_mark), contentDescription = null, modifier = Modifier.size(20.dp))
        // The wordmark is Latin letters in every language, so it keeps the default font and size.
        Text("AnuLM", color = MaterialTheme.colorScheme.primary,
            style = TextStyle(fontSize = 13.sp, lineHeight = 16.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 0.3.sp))
    }
}
