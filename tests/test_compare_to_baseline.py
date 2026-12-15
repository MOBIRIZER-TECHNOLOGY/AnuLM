"""compare_to_baseline.py: a drop against the baseline fails, the same run passes."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mobile" / "agent" / "distill"))
import compare_to_baseline as C  # noqa: E402


def rows(oks, kind="two-actions", lang="en"):
    return {f"m{i}": {"kind": kind, "lang": lang, "ok": ok} for i, ok in enumerate(oks)}


class CompareTest(unittest.TestCase):
    def test_same_passes(self):
        base = rows([True] * 90 + [False] * 10)
        _, fails, regress = C.compare(base, base, "test")
        self.assertEqual((fails, regress), ([], []))

    def test_drop_fails_and_lists_regressions(self):
        base = rows([True] * 90 + [False] * 10)
        new = rows([True] * 87 + [False] * 13)
        _, fails, regress = C.compare(new, base, "test")
        self.assertTrue(any("-3.0 points" in f for f in fails))
        self.assertEqual(len(regress), 3)

    def test_small_drop_passes(self):
        base = rows([True] * 990 + [False] * 10)
        new = rows([True] * 985 + [False] * 15)
        self.assertEqual(C.compare(new, base, "test")[1], [])

    def test_route_decides_which_plan_counts(self):
        d = {"traces": [{"message": "a", "kind": "k", "lang": "en", "choice": "loop", "loop_full": True, "phone_full": False},
                        {"message": "b", "kind": "k", "lang": "en", "choice": "phone", "loop_full": True, "phone_full": "False"}]}
        r = C.multistep_rows(d)
        self.assertEqual((r["a"]["ok"], r["b"]["ok"]), (True, False))


if __name__ == "__main__":
    unittest.main()
