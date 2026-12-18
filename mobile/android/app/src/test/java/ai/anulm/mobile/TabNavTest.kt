package ai.anulm.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The bottom tabs (UI point 8): a tab sits on home, back from a tab goes home, tab order sets the slide. */
class TabNavTest {
    private val home = NavState(listOf(Route.Home))

    @Test fun aTabSitsOnHome() {
        val n = home.tab(Route.Check)
        assertEquals(listOf(Route.Home, Route.Check), n.stack)
        assertTrue(n.forward)
        assertEquals(listOf<Route>(Route.Home), n.back()!!.stack)
    }

    @Test fun switchingTabsDoesNotPileUp() {
        val n = home.tab(Route.Me).tab(Route.Check)
        assertEquals(listOf(Route.Home, Route.Check), n.stack)
        assertFalse(n.forward)                       // मेरा → जाँचो slides back
        assertEquals(listOf<Route>(Route.Home), n.tab(Route.Home).stack)
    }

    @Test fun aTabFromADeepScreenDropsIt() {
        val deep = home.go(Route.Subject("p")).go(Route.Chapter("p", 1))
        assertEquals(listOf(Route.Home, Route.English), deep.tab(Route.English).stack)
    }

    @Test fun tabsRoundTripThroughSavedState() {
        for (r in NavState.TABS) assertEquals(r, NavState.route(NavState.spec(r)))
    }
}
