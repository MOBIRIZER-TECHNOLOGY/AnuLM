"""Search of the saved notes (mobile/agent/notes_search.py); NotesSearchTest.kt checks the same cases."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
import agent as A               # noqa: E402
import notes_search as N        # noqa: E402

NOTES = [{"text": t, "at": i} for i, t in enumerate([
    "Car parked on level 2, pillar B7", "दूध और ब्रेड लाना है", "wifi password is mango123", "Ravi ka birthday 12 March",
    "चाबी अलमारी के ऊपर रखी है", "buy medicines for papa", "papa ki dawai khatam", "milk for the weekend"])]

# (request, query words, texts found best first)
CASES = [
    ("find my note about parking", ["parking"], ["Car parked on level 2, pillar B7"]),
    ("notes mein doodh dhundo", ["doodh"], ["दूध और ब्रेड लाना है"]),
    ("मेरे नोट्स में चाबी ढूँढो", ["चाबी"], ["चाबी अलमारी के ऊपर रखी है"]),
    ("वाईफाई पासवर्ड वाला नोट दिखाओ", ["वाईफाई", "पासवर्ड"], ["wifi password is mango123"]),
    ("what did I note about the wifi password", ["wifi", "password"], ["wifi password is mango123"]),
    ("do I have a note about Ravi's birthday", ["ravi", "birthday"], ["Ravi ka birthday 12 March"]),
    ("find notes about medicine", ["medicine"], ["buy medicines for papa"]),
    ("notes mein dawai dhundo", ["dawai"], ["papa ki dawai khatam"]),
    ("search my notes for milk", ["milk"], ["milk for the weekend"]),
    ("find my note about cats", ["cats"], []),
]


class NotesSearchTest(unittest.TestCase):
    def test_key_ignores_script_and_spelling(self):
        for a, b in [("doodh", "दूध"), ("chaabi", "चाबी"), ("parking", "पार्किंग"), ("dawai", "दवाई"),
                     ("kal", "कल"), ("coffee", "कॉफी"), ("sabzi", "सब्ज़ी"), ("main", "मैं")]:
            self.assertEqual(N.key(a), N.key(b), (a, b))
        self.assertNotEqual(N.key("chai"), N.key("kai"))           # ch is not k

    def test_query_and_search(self):
        for q, words, found in CASES:
            self.assertEqual(N.query(q), words, q)
            self.assertEqual([n["text"] for n in N.search(NOTES, q)], found, q)

    def test_newer_first_on_a_tie(self):
        notes = [{"text": "gas bill paid", "at": 1}, {"text": "gas bill due", "at": 2}]
        self.assertEqual([n["text"] for n in N.search(notes, "find my note about the gas bill")], ["gas bill due", "gas bill paid"])

    def test_planner_search_and_plain_show(self):
        plan = lambda q: [(s.get("tool"), s.get("args")) for s in A.plan(q, intent=lambda m: "general_quirky", calc=A.calc)]
        self.assertEqual(plan("find my note about the timer"), [("show_notes", {"query": "timer"})])
        self.assertEqual(plan("पार्किंग वाला नोट दिखाओ"), [("show_notes", {"query": "पार्किंग"})])
        self.assertEqual(plan("notes mein doodh dhundo"), [("show_notes", {"query": "doodh"})])
        self.assertEqual(plan("show my notes"), [("show_notes", {})])
        self.assertEqual(plan("What is on my shopping list?"), [("show_notes", {})])     # a list, not a search
        self.assertEqual(plan("make a note about the meeting")[0][0], "add_note")
        self.assertEqual([t for t, _ in plan("set a timer for 5 minutes and find my note about parking")],
                         ["set_timer", "show_notes"])


if __name__ == "__main__":
    unittest.main()
