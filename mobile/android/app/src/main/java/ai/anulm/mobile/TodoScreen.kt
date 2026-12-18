package ai.anulm.mobile

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp

/** "मेरे काम": the child's to-do list (Todo.kt), with today's lesson steps on top; in team builds a second tab
 *  holds the AnuLM team's work plan. Everything stays on the phone. */
@Composable
fun TodoScreen(vm: ChatViewModel, kid: KidViewModel) {
    val lang = vm.lang
    val ctx = LocalContext.current
    val store = remember { TodoStore(ctx.filesDir) }
    val team = BuildConfig.DEBUG
    var items by remember {
        mutableStateOf(if (team) store.update { Todo.seedTeam(it, ctx.assets.open("todo_team_v1.json").bufferedReader().readText(), System.currentTimeMillis()) }
                       else store.all())
    }
    var tab by remember { mutableStateOf(Todo.MINE) }
    var draft by remember { mutableStateOf("") }
    val subjects = kid.classSubjects
    val plan = remember(subjects) {
        val last = kid.store.last()?.takeIf { l -> subjects.any { it.packId == l.packId } }
        if (subjects.isEmpty()) null else TodayPlan.today(kid.store.kv, last, subjects)
    }
    val green = 0xFF00A884
    val view = Todo.view(items, tab)
    val open = view.count { !it.done }

    Column(Modifier.fillMaxSize().imePadding()) {
        KidTopBar(tr(lang, "My tasks", "मेरे काम"), lang, { kid.back() }, emoji = "✅",
            say = tr(lang, "My tasks. ", "मेरे काम। ") + view.filter { !it.done }.joinToString(". ") { it.text }.ifEmpty { tr(lang, "Nothing to do.", "कोई काम बाकी नहीं।") })
        if (team) Row(Modifier.padding(horizontal = 18.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            for ((k, label) in listOf(Todo.MINE to tr(lang, "Mine", "मेरे काम"), Todo.TEAM to tr(lang, "AnuLM team", "AnuLM टीम"))) {
                val on = tab == k
                Text(label, Modifier.clip(RoundedCornerShape(50)).background(if (on) Color(green) else soft(green))
                    .clickable { tab = k }.padding(horizontal = 18.dp, vertical = 10.dp),
                    color = if (on) Color.White else onSoft(green), fontWeight = FontWeight.Bold)
            }
        }
        LazyColumn(Modifier.weight(1f), contentPadding = PaddingValues(start = 18.dp, end = 18.dp, top = 12.dp, bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)) {
            item {
                val total = view.size
                val line = if (total == 0) tr(lang, "Write your own tasks below.", "अपने काम नीचे लिखो।")
                    else tr(lang, "${total - open} of $total done", "$total में से ${total - open} पूरे") + if (open == 0) " 🎉" else ""
                Text(line, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                if (total > 0) { Spacer(Modifier.height(8.dp)); Bar((total - open).toFloat() / total, Color(green)) }
            }
            if (tab == Todo.MINE && plan != null) {
                item { SectionTitle(tr(lang, "Today's lesson", "आज का पाठ")) }
                items(plan.steps) { st ->
                    val what = when (st.kind) {
                        TodayPlan.Kind.REVIEW -> tr(lang, "Revise the last lesson", "पिछला पाठ दोहराओ")
                        TodayPlan.Kind.LEARN -> tr(lang, "Learn the new lesson", "नया पाठ पढ़ो")
                        TodayPlan.Kind.QUIZ -> tr(lang, "Questions on the new lesson", "नए पाठ के सवाल")
                    }
                    val ch = kid.subject(st.packId)?.let { s -> s.chapter(st.no)?.let { "${s.name(lang)} · " + it.title(lang) } }.orEmpty()
                    Task(what, ch, st.kind in plan.done, green, onToggle = null, onDelete = null)
                }
                item { SectionTitle(tr(lang, "My own tasks", "मेरे अपने काम")) }
            }
            var area = ""
            items(view, key = { it.id }) { it ->
                Column {
                    if (tab == Todo.TEAM && it.area != area && !it.done) { area = it.area; Text(it.area, style = Caption, color = MaterialTheme.colorScheme.onSurfaceVariant) }
                    Task(it.text, if (tab == Todo.TEAM && it.done) it.area else "", it.done, green,
                        onToggle = { items = store.update { l -> Todo.toggle(l, it.id, System.currentTimeMillis()) } },
                        onDelete = { items = store.update { l -> Todo.remove(l, it.id) } })
                }
            }
        }
        Row(Modifier.fillMaxWidth().navigationBarsPadding().padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            val addIt = { if (draft.isNotBlank()) { items = store.update { l -> Todo.add(l, tab, draft, System.currentTimeMillis()) }; draft = "" } }
            OutlinedTextField(draft, { draft = it }, Modifier.weight(1f), singleLine = true, shape = RoundedCornerShape(18.dp),
                keyboardOptions = androidx.compose.foundation.text.KeyboardOptions(imeAction = androidx.compose.ui.text.input.ImeAction.Done),
                keyboardActions = androidx.compose.foundation.text.KeyboardActions(onDone = { addIt() }),
                placeholder = { Text(tr(lang, "Add a task…", "नया काम लिखो…")) })
            Spacer(Modifier.width(10.dp))
            FilledIconButton(addIt,
                Modifier.size(56.dp)) { Icon(Icons.Rounded.Add, tr(lang, "Add", "जोड़ो")) }
        }
    }
}

@Composable
private fun Task(text: String, sub: String, done: Boolean, tone: Long, onToggle: (() -> Unit)?, onDelete: (() -> Unit)?) {
    val c = MaterialTheme.colorScheme
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).background(if (done) c.surfaceContainer else c.surfaceContainerLowest)
        .border(1.dp, c.outlineVariant, RoundedCornerShape(18.dp))
        .then(if (onToggle != null) Modifier.clickable(onClick = onToggle) else Modifier)
        .heightIn(min = 60.dp).padding(horizontal = 14.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(30.dp).clip(CircleShape).background(if (done) Color(tone) else Color.Transparent)
            .border(2.dp, Color(tone), CircleShape), contentAlignment = Alignment.Center) {
            if (done) Text("✓", color = Color.White, fontWeight = FontWeight.Bold)
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(text, style = MaterialTheme.typography.bodyLarge, color = if (done) c.onSurfaceVariant else c.onSurface,
                textDecoration = if (done) TextDecoration.LineThrough else null)
            if (sub.isNotEmpty()) Text(sub, style = Caption, color = c.onSurfaceVariant)
        }
        if (onDelete != null) IconButton(onDelete) { Icon(Icons.Rounded.Close, null, tint = c.onSurfaceVariant) }
    }
}

@Composable
private fun Bar(f: Float, color: Color) {
    Box(Modifier.fillMaxWidth().height(10.dp).clip(RoundedCornerShape(50)).background(color.copy(alpha = 0.18f))) {
        Box(Modifier.fillMaxWidth(f.coerceIn(0f, 1f)).height(10.dp).clip(RoundedCornerShape(50)).background(color))
    }
}
