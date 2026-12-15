"""Memory of contacts, facts and past chats (mobile/agent/memory.py); MemoryTest.kt checks the same cases."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mobile" / "agent"))
import agent as A               # noqa: E402
import memory as M              # noqa: E402

SAVE = [("remember Ravi's number is 98765 43210", "Ravi", "9876543210"),
        ("रवि का नंबर 9876543210 सेव करो", "रवि", "9876543210"),
        ("mummy ka number 9812345678 yaad rakho", "mummy", "9812345678"),
        ("save 9876543210 as Ravi Kumar", "Ravi Kumar", "9876543210"),
        ("Please save Sunita's mobile number 9988776655", "Sunita", "9988776655"),
        ("मेरी दीदी का नंबर 9123456789 याद रखो", "दीदी", "9123456789")]
FACTS = [("remember that the gas was refilled on the 10th", "the gas was refilled on the 10th"),
         ("याद रखना कि चाबी अलमारी में है", "चाबी अलमारी में है"),
         ("car ki chaabi drawer mein hai, yaad rakhna", "car ki chaabi drawer mein hai"),
         ("keep in mind that papa's BP medicine is at 9 pm", "papa's BP medicine is at 9 pm")]
CHATS = [{"updated": 1, "messages": [{"user": True, "text": "How do I apply for a PAN card?"}, {"user": False, "text": "Apply on the NSDL site."}]},
         {"updated": 2, "messages": [{"user": True, "text": "बिजली बिल कैसे भरें?"}, {"user": False, "text": "ऐप से"}]},
         {"updated": 3, "messages": [{"user": True, "text": "gas cylinder kaise book kare"}, {"user": False, "text": "app se"}]}]
CHAT_Q = [("what did I ask about the PAN card last time", "pan card", ["How do I apply for a PAN card?"]),
          ("पिछली बातचीत में बिजली बिल ढूँढो", "बिजली बिल", ["बिजली बिल कैसे भरें?"]),
          ("pehle maine gas ke baare mein kya pucha tha", "gas", ["gas cylinder kaise book kare"]),
          ("search my chats for passport", "passport", [])]
PEOPLE = [{"name": "Ravi Kumar", "number": "1"}, {"name": "Ravindra", "number": "2"}, {"name": "रवि", "number": "3"},
          {"name": "Maa", "number": "4"}, {"name": "Bhaiya Delhi", "number": "5"}]
MATCH = [("Ravi", ["Ravi Kumar", "रवि"]), ("रवि", ["रवि", "Ravi Kumar"]), ("mummy", ["Maa"]), ("मम्मी", ["Maa"]),
         ("Ravindra", ["Ravindra"]), ("Sunita", []), ("मेरे भाई", ["Bhaiya Delhi"])]


def plan(q):
    return [(s.get("tool") or s["kind"], s.get("args")) for s in A.plan(q, intent=lambda m: "general_quirky", calc=A.calc)]


class MemoryTest(unittest.TestCase):
    def test_save_contact(self):
        for q, name, number in SAVE:
            self.assertEqual(plan(q), [("save_contact", {"name": name, "number": number})], q)

    def test_facts_are_notes(self):
        for q, text in FACTS:
            self.assertEqual(plan(q), [("add_note", {"text": text})], q)
        self.assertEqual(plan("remind me to call mom at 5 pm")[0][0], "set_reminder")

    def test_search_chats(self):
        for q, query, found in CHAT_Q:
            self.assertEqual(plan(q), [("search_chats", {"query": query})], q)
            self.assertEqual([h["question"] for h in M.search_chats(CHATS, q)], found, q)

    def test_the_question_asked_now_is_left_out(self):
        chats = [{"updated": 1, "messages": [{"user": True, "text": "what did I ask about gas"}]}]
        self.assertEqual(M.search_chats(chats, "what did I ask about gas"), [])

    def test_match_contacts(self):
        for name, found in MATCH:
            self.assertEqual([p["name"] for p in M.match_contacts(PEOPLE, name)], found, name)

    def test_plain_commands_unchanged(self):
        self.assertEqual(plan("call 9876543210"), [("call", {"number": "9876543210"})])
        self.assertEqual(plan("How do I apply for a PAN card?")[0][0], "answer")


if __name__ == "__main__":
    unittest.main()
