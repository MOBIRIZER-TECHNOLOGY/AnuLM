package ai.anulm.mobile

import android.app.AlarmManager
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Reminders the app keeps itself, for phones with no calendar app that takes new events (this
 * OPPO has none). Stored in private storage, shown as a notification at the time, offline.
 *
 * Inexact on purpose: AlarmManager.setWindow needs no exact-alarm permission (restricted since
 * Android 14), and the notification arrives within ten minutes after the time. The card says so.
 * Reminders are scheduled again after a reboot (BOOT_COMPLETED), since Android forgets alarms then.
 */
object Reminders {
    const val CHANNEL = "reminders"
    private const val WINDOW_MS = 10 * 60_000L

    data class Item(val id: Int, val text: String, val at: Long)

    private fun file(ctx: Context) = File(ctx.filesDir, "reminders.json")

    @Synchronized fun all(ctx: Context): List<Item> = try {
        val a = JSONArray(file(ctx).readText())
        List(a.length()) { a.getJSONObject(it).let { o -> Item(o.getInt("id"), o.getString("text"), o.getLong("at")) } }
    } catch (_: Exception) { emptyList() }

    @Synchronized private fun save(ctx: Context, items: List<Item>) {
        val a = JSONArray()
        items.forEach { a.put(JSONObject().put("id", it.id).put("text", it.text).put("at", it.at)) }
        val tmp = File(ctx.filesDir, "reminders.json.tmp")
        tmp.writeText(a.toString()); tmp.renameTo(file(ctx))
    }

    private fun pending(ctx: Context, it: Item): PendingIntent =
        PendingIntent.getBroadcast(ctx, it.id, Intent(ctx, ReminderReceiver::class.java)
            .putExtra("id", it.id).putExtra("text", it.text),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)

    private fun arm(ctx: Context, it: Item) {
        val am = ctx.getSystemService(Context.ALARM_SERVICE) as AlarmManager
        am.setWindow(AlarmManager.RTC_WAKEUP, it.at, WINDOW_MS, pending(ctx, it))
    }

    @Synchronized fun add(ctx: Context, text: String, at: Long): Item {
        val items = all(ctx).filter { it.at > System.currentTimeMillis() - 86_400_000L }   // drop day-old ones
        val it = Item((items.maxOfOrNull { it.id } ?: 0) + 1, text, at)
        save(ctx, items + it)
        arm(ctx, it)
        return it
    }

    @Synchronized fun cancel(ctx: Context, id: Int) {
        val items = all(ctx)
        items.firstOrNull { it.id == id }?.let {
            (ctx.getSystemService(Context.ALARM_SERVICE) as AlarmManager).cancel(pending(ctx, it))
        }
        save(ctx, items.filter { it.id != id })
    }

    fun rearmAll(ctx: Context) = all(ctx).filter { it.at > System.currentTimeMillis() - WINDOW_MS }.forEach { arm(ctx, it) }

    fun channel(ctx: Context) {
        (ctx.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager)
            .createNotificationChannel(NotificationChannel(CHANNEL, "Reminders", NotificationManager.IMPORTANCE_HIGH))
    }
}

class ReminderReceiver : BroadcastReceiver() {
    override fun onReceive(ctx: Context, intent: Intent) {
        if (intent.action == Intent.ACTION_BOOT_COMPLETED) { Reminders.rearmAll(ctx); return }
        Reminders.channel(ctx)
        val open = PendingIntent.getActivity(ctx, 0, Intent(ctx, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val n = android.app.Notification.Builder(ctx, Reminders.CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_anu)          // our own mark, not the system alarm clock
            .setContentTitle("AnuLM reminder")
            .setContentText(intent.getStringExtra("text") ?: "")
            .setContentIntent(open).setAutoCancel(true).build()
        try {
            (ctx.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager).notify(intent.getIntExtra("id", 0), n)
        } catch (_: SecurityException) { }          // notifications turned off: nothing to show
    }
}
