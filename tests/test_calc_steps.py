"""anulm/inference/calc_steps.py: the calculator inside reasoning answers (twin: CalcStepsTest.kt)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anulm.inference import calc_steps as C  # noqa: E402


def test_steps_are_exact():
    assert C.evaluate("710 - 40 - 80") == "590"
    assert C.evaluate("clock(11+3)") == "2" and C.evaluate("clock(2-5)") == "9"
    assert C.evaluate("शुक्रवार + 2") == "रविवार" and C.evaluate("Mangalvar+4") == "Shanivar"
    assert C.evaluate("454 > 902") == "no"


def test_the_models_own_result_is_replaced():
    pieces = iter(["so <<710 - 40 - 80=999>> junk", "590 rupees are left."])
    assert C.generate(lambda t: next(pieces), "Q") == "so <<710 - 40 - 80=590>>590 rupees are left."


def test_training_answers_are_checked():
    assert C.check_steps("<<8 * 11=88>> 88") and not C.check_steps("<<8 * 11=122>> 122")


def test_order_steps_pick_the_end():
    from anulm.inference.calc_steps import evaluate, check_steps
    assert evaluate("last(Ravi > Sita > Rahul)") == "Rahul"
    assert evaluate("first(रवि > मीना > अमित)") == "रवि"
    assert check_steps("<<first(Kavya > Rohan > Imran)=Kavya>> Kavya is the oldest.")
    assert not check_steps("<<first(Kavya > Rohan)=Rohan>> Rohan.")
    for bad in ("first(Ravi > Ravi)", "last(Ravi)", "first(Ravi > )"):
        try:
            evaluate(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


# copy_final: the answer after the last step states the calculator's result (twin: CalcStepsTest.kt).
# Cases are written here, not taken from any eval set.
def test_copy_final_number_retyped():
    assert C.copy_final("<<23 * 37=851>> कुल 891 अंडे हैं।") == "<<23 * 37=851>> कुल 851 अंडे हैं।"


def test_copy_final_keeps_right_answer():
    t = "<<710 - 40 - 80=590>> 590 rupees are left."
    assert C.copy_final(t) == t


def test_copy_final_day_and_name():
    assert C.copy_final("<<Friday + 4=Tuesday>> It is Monday.") == "<<Friday + 4=Tuesday>> It is Tuesday."
    assert C.copy_final("<<last(Ravi > Sita > Rahul)=Rahul>> Sita is the shortest.") == \
        "<<last(Ravi > Sita > Rahul)=Rahul>> Rahul is the shortest."


def test_copy_final_wandering_tail():
    assert C.copy_final("<<Friday + 4=Tuesday>> It is p.m.") == "<<Friday + 4=Tuesday>> Tuesday."
    assert C.copy_final("<<24 / 2=12>> Each gets 12, 13, 14, 16, 16") == "<<24 / 2=12>> Each gets 12."
    assert C.copy_final("<<5 * 6=30>> कुल 30 हैं। कुल 30 हैं। कुल") == "<<5 * 6=30>> कुल 30 हैं।"


def test_copy_final_leaves_yes_no_and_unread():
    for t in ("<<454 > 902=no>> No, it is not.", "<<abc=?>> I am not sure.", "No step here, 5 apples."):
        assert C.copy_final(t) == t
