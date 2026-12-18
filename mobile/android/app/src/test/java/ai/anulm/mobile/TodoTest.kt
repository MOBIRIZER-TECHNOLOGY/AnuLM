package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class TodoTest {
    private val team = File("src/main/assets/todo_team_v1.json").readText()

    @Test fun addTrimsAndSkipsBlankAndRepeats() {
        var l = Todo.add(emptyList(), Todo.MINE, "  गणित  का   होमवर्क ", 1)
        l = Todo.add(l, Todo.MINE, "   ", 2)
        l = Todo.add(l, Todo.MINE, "गणित का होमवर्क", 3)
        assertEquals(listOf("गणित का होमवर्क"), l.map { it.text })
        l = Todo.add(l, Todo.TEAM, "गणित का होमवर्क", 4)          // the other list is separate
        assertEquals(2, l.size)
        assertEquals(listOf(1L, 2L), l.map { it.id })
    }

    @Test fun toggleMovesATaskBelowTheOpenOnesAndBack() {
        var l = Todo.add(Todo.add(Todo.add(emptyList(), Todo.MINE, "a", 1), Todo.MINE, "b", 2), Todo.MINE, "c", 3)
        l = Todo.toggle(l, 1, 10)
        assertEquals(listOf("b", "c", "a"), Todo.view(l, Todo.MINE).map { it.text })
        assertEquals(10L, l.first { it.id == 1L }.doneAt)
        l = Todo.toggle(l, 1, 11)
        assertEquals(listOf("a", "b", "c"), Todo.view(l, Todo.MINE).map { it.text })
        assertEquals(listOf("a", "c"), Todo.view(Todo.remove(l, 2), Todo.MINE).map { it.text })
    }

    @Test fun aRepeatOfADoneTaskCanBeAddedAgain() {
        val l = Todo.toggle(Todo.add(emptyList(), Todo.MINE, "पढ़ो", 1), 1, 2)
        assertEquals(2, Todo.add(l, Todo.MINE, "पढ़ो", 3).size)
    }

    @Test fun writeAndParseKeepEverything() {
        val l = Todo.toggle(Todo.add(Todo.add(emptyList(), Todo.MINE, "x", 1), Todo.TEAM, "y", 2, area = "A", key = "team:k"), 2, 9)
        assertEquals(l, Todo.parse(Todo.write(l)))
        assertEquals(emptyList<Todo.Item>(), Todo.parse("not json"))
    }

    @Test fun theTeamPlanSeedsOnceAndKeepsTicks() {
        var l = Todo.seedTeam(emptyList(), team, 1)
        val n = l.size
        assertTrue("team plan has tasks", n >= 20)
        assertTrue(l.all { it.list == Todo.TEAM && it.area.isNotEmpty() && it.key.startsWith("team:") })
        assertTrue("some are already done", l.any { it.done } && l.any { !it.done })
        val open = l.first { !it.done }
        l = Todo.toggle(l, open.id, 5)
        l = Todo.seedTeam(l, team, 6)                              // seeding again adds nothing, undoes nothing
        assertEquals(n, l.size)
        assertTrue(l.first { it.id == open.id }.done)
        assertEquals(l.map { it.key }.toSet().size, l.size)       // keys are unique
        // open tasks stay grouped by area: each area appears in one run
        val areas = Todo.view(l, Todo.TEAM).filter { !it.done }.map { it.area }
        val runs = areas.filterIndexed { i, a -> i == 0 || areas[i - 1] != a }
        assertEquals(runs.distinct(), runs)
    }

    @Test fun theStoreWritesAndReadsBack() {
        val dir = Files.createTempDirectory("todo").toFile()
        val s = TodoStore(dir)
        assertEquals(emptyList<Todo.Item>(), s.all())
        s.update { Todo.add(it, Todo.MINE, "kal ka test", 1) }
        assertEquals(listOf("kal ka test"), TodoStore(dir).all().map { it.text })
        dir.deleteRecursively()
    }
}
