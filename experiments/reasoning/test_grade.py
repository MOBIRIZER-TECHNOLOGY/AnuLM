"""The script grader: what counts as a right answer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_set import build          # noqa: E402
from run_eval import grade           # noqa: E402


def row(kind, answer, options=None):
    r = {"kind": kind, "answer": answer}
    if options:
        r["options"] = options
    return r


def test_number_is_the_last_one():
    r = row("money", "590")
    assert grade(r, "Ravi had 710 rupees, spent 40 and 80, so 590 rupees are left.")
    assert not grade(r, "590 minus 40 is 550.")
    assert grade(r, "उसके पास ५९० रुपये बचे।")             # Devanagari digits
    assert not grade(r, "He has some money left.")


def test_weekday_is_the_last_day_named():
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    r = row("weekday", "Thursday", days)
    assert grade(r, "Today is Monday, so after 3 days it will be Thursday.")
    assert not grade(r, "It will be Friday.")


def test_names_and_yes_no_take_the_first():
    r = row("order", "Ravi", ["Amit", "Sita", "Ravi"])
    assert grade(r, "Ravi is the shortest, because Amit and Sita are taller.")
    assert not grade(r, "Amit is the shortest.")
    yn = row("compare", "nahi", ["haan", "nahi"])
    assert grade(yn, "Nahi, 120 bada nahi hai.")
    assert not grade(yn, "Haan.")
    hi = row("compare", "हाँ", ["हाँ", "नहीं"])
    assert grade(hi, "हाँ, 500 बड़ा है।")


def test_set_is_fixed_and_answers_are_right():
    a, b = build(), build()
    assert a == b and len(a) == 144
    for r in a:
        if "options" in r:
            assert r["answer"] in r["options"]
    m = next(r for r in a if r["id"] == "money-en-0")
    assert m["answer"] == "590"                          # 710 - 40 - 80


def test_answer_in_another_language_counts():
    hi = row("compare", "हाँ", ["हाँ", "नहीं"])
    assert grade(hi, "yes")
    assert not grade(hi, "no, it is smaller")
    hl = row("weekday", "Guruvar", ["Somvar", "Mangalvar", "Budhvar", "Guruvar", "Shukravar", "Shanivar", "Ravivar"])
    assert grade(hl, "Aaj Monday hai, to teen din baad Thursday hoga.")
