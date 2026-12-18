package ai.anulm.mobile

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.sp

/** The brand palette (Brand.kt, docs/BRANDING.md): indigo, saffron, leaf green and warm cream, with
 *  marigold-tinted containers. Every text colour here is at least 4.5:1 on what it sits on (most 7:1+),
 *  for small Hindi text too; docs/BRANDING.md has the numbers. */
private val Light = lightColorScheme(
    primary = Brand.Indigo, onPrimary = Color.White,
    primaryContainer = Color(0xFFDFE3FF), onPrimaryContainer = Color(0xFF0D1850),
    secondary = Brand.SaffronText, onSecondary = Color.White,
    secondaryContainer = Color(0xFFFFE6C4), onSecondaryContainer = Color(0xFF4A2500),
    tertiary = Color(0xFF0E7A50), onTertiary = Color.White,
    tertiaryContainer = Color(0xFFD3F4E3), onTertiaryContainer = Color(0xFF00301D),
    background = Brand.Cream, onBackground = Color(0xFF1B1C20),
    surface = Brand.Cream, onSurface = Color(0xFF1B1C20),
    surfaceVariant = Color(0xFFE9E7F0), onSurfaceVariant = Color(0xFF46464F),
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color(0xFFF8F3EC),
    surfaceContainer = Color(0xFFF3EEE7), surfaceContainerHigh = Color(0xFFEDE8E1),
    outline = Color(0xFF777680), outlineVariant = Color(0xFFD3D1DA),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFBAC3FF), onPrimary = Color(0xFF0F1D63),
    primaryContainer = Color(0xFF2E3B82), onPrimaryContainer = Color(0xFFDFE3FF),
    secondary = Color(0xFFFFB877), onSecondary = Color(0xFF4A2500),
    secondaryContainer = Color(0xFF8A4B00), onSecondaryContainer = Color(0xFFFFEBD6),   // saffron, not a muddy brown (about 6:1)
    tertiary = Color(0xFF7FD8AA), onTertiary = Color(0xFF003822),
    tertiaryContainer = Color(0xFF0B4A31), onTertiaryContainer = Color(0xFFD5F3E4),
    background = Brand.Night, onBackground = Color(0xFFE4E1E8),
    surface = Brand.Night, onSurface = Color(0xFFE4E1E8),
    surfaceVariant = Color(0xFF2A2B33), onSurfaceVariant = Color(0xFFC7C5D0),
    surfaceContainerLowest = Color(0xFF0D0F15), surfaceContainerLow = Color(0xFF1A1C23),
    surfaceContainer = Color(0xFF1F2128), surfaceContainerHigh = Color(0xFF292B33),
    outline = Color(0xFF91909A), outlineVariant = Color(0xFF46464F),
)

@Immutable
data class Extra(val caution: Color, val onCaution: Color, val brandEnd: Color)

val LocalExtra = staticCompositionLocalOf { Extra(Color(0xFFFFF3D6), Color(0xFF6B4A00), Brand.Saffron) }

private val Type = Typography().run {
    copy(
        // UI point 66: reading text 17-18 sp for children on cheap screens (UX4G asks 16 px at least)
        bodyLarge = bodyLarge.copy(fontSize = 17.sp, lineHeight = 25.sp),
        bodyMedium = bodyMedium.copy(fontSize = 15.sp, lineHeight = 22.sp),
        titleLarge = titleLarge.copy(fontWeight = FontWeight.SemiBold),
        headlineMedium = headlineMedium.copy(fontWeight = FontWeight.SemiBold),
        labelLarge = labelLarge.copy(fontWeight = FontWeight.SemiBold),
    )
}

/** Noto Sans Devanagari, shipped in the app (OFL, assets/licenses): every phone's own Hindi font
 *  looks different, and the app cannot download one. Bold falls to SemiBold, the heaviest included. */
val Devanagari = FontFamily(
    Font(R.font.noto_sans_devanagari_regular, FontWeight.Normal),
    Font(R.font.noto_sans_devanagari_medium, FontWeight.Medium),
    Font(R.font.noto_sans_devanagari_semibold, FontWeight.SemiBold),
    Font(R.font.noto_sans_devanagari_semibold, FontWeight.Bold),
)

/** Devanagari needs room above and below the line for its matras (UX4G: line height 1.8); nothing under 13 sp. */
private val TypeHi = Type.run {
    fun TextStyle.hi(size: TextUnit = fontSize, line: TextUnit) = copy(fontFamily = Devanagari, fontSize = size, lineHeight = line)
    copy(
        displayLarge = displayLarge.copy(fontFamily = Devanagari), displayMedium = displayMedium.copy(fontFamily = Devanagari),
        displaySmall = displaySmall.copy(fontFamily = Devanagari), headlineLarge = headlineLarge.copy(fontFamily = Devanagari),
        headlineMedium = headlineMedium.hi(line = 44.sp),
        headlineSmall = headlineSmall.copy(fontFamily = Devanagari),
        titleLarge = titleLarge.hi(line = 36.sp),
        titleMedium = titleMedium.hi(line = 28.sp),
        titleSmall = titleSmall.hi(line = 26.sp),
        bodyLarge = bodyLarge.hi(18.sp, 32.sp),          // UI point 66: 18 sp, line 1.8 (matras and halant not cut)
        bodyMedium = bodyMedium.hi(16.sp, 28.sp),
        bodySmall = bodySmall.hi(13.sp, 23.sp),
        labelLarge = labelLarge.hi(line = 24.sp),
        labelMedium = labelMedium.hi(13.sp, 22.sp),
        labelSmall = labelSmall.hi(13.sp, 22.sp),
    )
}

/** True inside text that is in Hindi (the UI language, or an answer in Hindi). */
val LocalHindi = staticCompositionLocalOf { false }

/** [look]: Profile.LOOK_BRIGHT, LOOK_DARK or LOOK_PHONE (the phone's own setting). */
@Composable
fun AnuTheme(lang: String = "en", look: String = Profile.LOOK_PHONE, content: @Composable () -> Unit) {
    val dark = when (look) { Profile.LOOK_BRIGHT -> false; Profile.LOOK_DARK -> true; else -> isSystemInDarkTheme() }
    // Status and navigation bar icons dark on the bright look, light on the dark one.
    val view = androidx.compose.ui.platform.LocalView.current
    if (!view.isInEditMode) androidx.compose.runtime.SideEffect {
        (view.context as? android.app.Activity)?.window?.let { w ->
            androidx.core.view.WindowCompat.getInsetsController(w, view).apply {
                isAppearanceLightStatusBars = !dark; isAppearanceLightNavigationBars = !dark
            }
        }
    }
    val extra = if (dark) Extra(Color(0xFF3D3000), Color(0xFFFFE08A), Color(0xFFFFB877))
                else Extra(Color(0xFFFFF3D6), Color(0xFF6B4A00), Brand.Saffron)
    androidx.compose.runtime.CompositionLocalProvider(LocalExtra provides extra, LocalHindi provides (lang == "hi")) {
        MaterialTheme(colorScheme = if (dark) Dark else Light, typography = if (lang == "hi") TypeHi else Type, content = content)
    }
}

/** Text in [lang] inside a screen in another language: an English answer on the Hindi screen, or the reverse. */
@Composable
fun LangText(lang: String, content: @Composable () -> Unit) {
    androidx.compose.runtime.CompositionLocalProvider(LocalHindi provides (lang == "hi")) {
        MaterialTheme(colorScheme = MaterialTheme.colorScheme, typography = if (lang == "hi") TypeHi else Type, content = content)
    }
}

/** Small print: 12 sp in English, 13 sp with a taller line in Hindi. */
val Caption: TextStyle
    @Composable @ReadOnlyComposable get() =
        if (LocalHindi.current) TextStyle(fontFamily = Devanagari, fontSize = 13.sp, lineHeight = 21.sp) else TextStyle(fontSize = 12.sp, lineHeight = 16.sp)

/** "ANSWER"-style labels: capitals and spacing suit Latin letters only; Hindi labels stay as written. */
@Composable @ReadOnlyComposable
fun labelCase(text: String): String = if (LocalHindi.current) text else text.uppercase()

val labelSpacing: TextUnit
    @Composable @ReadOnlyComposable get() = if (LocalHindi.current) TextUnit.Unspecified else 1.sp
