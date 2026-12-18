package ai.anulm.mobile

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

/**
 * UI point 3: before Android's own permission box, the app says in its own words why it needs the microphone (or
 * notifications, or contacts), with one button. When the child said "don't allow" twice, Android no longer shows its
 * box at all, so the same screen then offers "open settings" instead of a button that does nothing.
 */
class Explained(val emoji: String, val title: String, val why: String)

object PermissionText {
    fun mic(lang: String) = Explained("🎤", tr(lang, "May I hear you?", "क्या मैं तुम्हारी आवाज़ सुन सकता हूँ?"),
        tr(lang, "To hear your question or your reading, the app needs the microphone. Your voice stays on this phone: nothing is sent anywhere.",
            "तुम्हारा सवाल या पढ़ना सुनने के लिए माइक चाहिए। तुम्हारी आवाज़ इसी फ़ोन पर रहती है, कहीं नहीं भेजी जाती।"))
    fun notify(lang: String) = Explained("🔔", tr(lang, "Reminders", "याद दिलाना"),
        tr(lang, "To remind you of your tasks at the time you chose, the app needs to show notifications.",
            "तुम्हारे काम सही समय पर याद दिलाने के लिए ऐप को सूचना दिखाने की अनुमति चाहिए।"))
    fun contacts(lang: String) = Explained("👥", tr(lang, "Your contacts", "तुम्हारे संपर्क"),
        tr(lang, "To find the person you named, the app reads your contacts on this phone. They are not sent anywhere.",
            "जिसका नाम तुमने लिया, उसे ढूँढने के लिए ऐप फ़ोन के संपर्क पढ़ता है। वे कहीं नहीं भेजे जाते।"))
}

/** A function that runs [onGranted] at once when [permission] is held, and otherwise first shows the explainer. */
@Composable
fun rememberExplainedPermission(permission: String, lang: String, text: Explained, onDenied: () -> Unit = {},
                                onGranted: () -> Unit): () -> Unit {
    val ctx = androidx.compose.ui.platform.LocalContext.current
    val prefs = remember { ctx.getSharedPreferences("permission_asked", Context.MODE_PRIVATE) }
    var show by remember { mutableStateOf(false) }
    val granted by rememberUpdatedState(onGranted)
    val denied by rememberUpdatedState(onDenied)
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        prefs.edit().putBoolean(permission, true).apply()
        if (ok) granted() else denied()
    }
    if (show) {
        val act = ctx.findActivity()
        // asked before, and Android will not ask again: only the settings can turn it on now
        val blocked = prefs.getBoolean(permission, false) && act != null &&
            !ActivityCompat.shouldShowRequestPermissionRationale(act, permission)
        AlertDialog(onDismissRequest = { show = false },
            icon = { Text(text.emoji, fontSize = 40.sp) },
            title = { Text(text.title, textAlign = TextAlign.Center, fontWeight = FontWeight.Bold) },
            text = {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(text.why, style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center)
                    if (blocked) {
                        Spacer(Modifier.height(10.dp))
                        Text(tr(lang, "It is turned off. Open settings › Permissions and turn it on.",
                            "यह बंद है। सेटिंग › अनुमतियाँ खोलकर इसे चालू करो।"), style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
                    }
                }
            },
            confirmButton = {
                Button(onClick = {
                    show = false
                    if (blocked) runCatching { ctx.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", ctx.packageName, null)).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
                    else launcher.launch(permission)
                }, Modifier.heightIn(min = 52.dp).fillMaxWidth(), shape = RoundedCornerShape(26.dp)) {
                    Text(if (blocked) tr(lang, "Open settings", "सेटिंग खोलो") else tr(lang, "OK, go on", "ठीक है, आगे"),
                        style = MaterialTheme.typography.titleMedium)
                }
            },
            dismissButton = { TextButton(onClick = { show = false; denied() }) { Text(tr(lang, "Not now", "अभी नहीं")) } })
    }
    return {
        if (ContextCompat.checkSelfPermission(ctx, permission) == PackageManager.PERMISSION_GRANTED) granted() else show = true
    }
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
