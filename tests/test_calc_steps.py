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


def test_order_names_reads_the_facts():
    assert C.order_names("किरण, सलमा से भारी है। निधि, किरण से भारी है। सबसे हल्का कौन है?") == ["किरण", "सलमा", "निधि"]
    assert C.order_names("Ravi is taller than Sita. Sita is taller than Mohan. Who is the tallest?") == ["Ravi", "Sita", "Mohan"]
    assert C.order_names("Ravi Sita se lamba hai. Sita Mohan se lamba hai. Sabse lamba kaun hai?") == ["Ravi", "Sita", "Mohan"]
    assert C.order_names("What is 5 + 7?") == []


def test_order_end_same_word_is_first_other_word_is_last():
    assert C.order_end("Ravi is taller than Sita. Sita is taller than Mohan. Who is the tallest?") == "first"
    assert C.order_end("Ravi is taller than Sita. Sita is taller than Mohan. Who is the shortest?") == "last"
    assert C.order_end("रवि, सीता से भारी है। सीता, मोहन से भारी है। सबसे भारी कौन है?") == "first"
    assert C.order_end("रवि, सीता से भारी है। सीता, मोहन से भारी है। सबसे हल्का कौन है?") == "last"
    assert C.order_end("Ravi Sita se chhota hai. Sita Mohan se chhota hai. Sabse chhoti kaun hai?") == "first"
    # facts with two different words: the chain may be built either way, so the model's choice stands
    assert C.order_end("Ravi is taller than Sita. Mohan is shorter than Sita. Who is the tallest?") is None


def test_snap_order_fixes_names_and_end_and_leaves_other_steps():
    q = "भावना, सुरेश से ताकतवर है। सुरेश, दीपक से ताकतवर है। सबसे ताकतवर कौन है?"
    assert C.snap_order("last(भावना > सुरेश > दीपूर्वा)", q) == "first(भावना > सुरेश > दीपक)"
    assert C.snap_order("5 * 4", q) == "5 * 4"
    out = C.generate(lambda t: "<<last(भावना > सुरेश > दीपूर्वा)=x>> भावना" if not t.endswith(">>") else " भावना", "Q: " + q + "\nA:", question=q)
    assert out.startswith("<<first(भावना > सुरेश > दीपक)=भावना>>")


def test_snap_day_puts_back_the_named_day():
    q = "Today is Thursday. What day will it be after 9 days?"
    assert C.snap_day("Wednesday + 9", q) == "Thursday + 9"
    assert C.snap_day("Thursday + 9", q) == "Thursday + 9"
    assert C.snap_day("मंगलवार + 10", "आज सोमवार है। 10 दिन बाद कौन सा दिन होगा?") == "सोमवार + 10"
    assert C.snap_day("Friday - 2", "Monday or Tuesday?") == "Friday - 2"      # two days named: leave it
    assert C.check_step("12 * 4", q) == "12 * 4"


def test_snap_day_misspelt_hinglish_day():
    assert C.snap_day("Gurvar + 20", "Guruvar se 20 din aage kaun sa din hai?") == "Guruvar + 20"
    assert C.snap_day("Shan invoice + 8", "Mera exam Shanivar se 8 din baad hai. Exam kis din hai?") == "Shanivar + 8"
    assert C.snap_day("Monkey + 8", "Mera exam Shanivar se 8 din baad hai.") == "Monkey + 8"      # not like the day


def test_snap_numbers_clock_and_day_use_the_question_numbers():
    assert C.snap_numbers("clock(7 + 2)", "It is 7 o'clock now. What will the clock show 8 hours later?") == "clock(7 + 8)"
    assert C.snap_numbers("clock(10 + 4)", "अभी 10 बजे हैं। 10 घंटे बाद कितने बजेंगे?") == "clock(10 + 10)"
    assert C.snap_numbers("Friday + 2", "Today is Friday. What day is it after 3 days?") == "Friday + 3"
    assert C.snap_numbers("710 - 40 - 80", "She had 710 and spent 40.") == "710 - 40 - 80"           # sums untouched
    assert C.snap_numbers("clock(5 + 2)", "It is 5 o'clock. 8 or 9 hours later?") == "clock(5 + 2)"   # two unused: leave
def test_snap_numbers_replaces_the_later_copy():
    assert C.snap_numbers("clock(2 - 2)", "It is 2 o'clock now. What did the clock show 10 hours ago?") == "clock(2 - 10)"


def test_snap_sum_puts_back_miscopied_numbers():
    q = "Out of 4920 rupees, Komal spent 1255 rupees on a ticket and 1150 rupees on petrol. How many rupees remain?"
    assert C.snap_sum("4920 - 1123 - 1155", q) == "4920 - 1255 - 1150"
    assert C.snap_sum("6 * 120 + 210", "एक कप चाय 140 रुपये की है। किरण 6 कप चाय और 210 रुपये का समोसा लेती है।") == "6 * 140 + 210"
    assert C.snap_sum("2 * 60", "How many minutes are there in 2 hours?") == "2 * 60"           # 60 is the model's own
    assert C.snap_sum("450 - 120 - 75", "Asha has 450 rupees. She spends 120 and 75.") == "450 - 120 - 75"
    assert C.snap_sum("clock(7 + 2)", "7 o'clock, 8 hours later") == "clock(7 + 2)"            # not a sum


def test_generate_snaps_only_the_first_step():
    q = "A box has 140 pens. 6 boxes and 210 more pens. How many pens?"
    pieces = iter(["<<6 * 120=", " <<840 + 210=", " 1050 pens."])
    out = C.generate(lambda t: next(pieces), "Q: " + q + "\nA:", question=q)
    assert out.startswith("<<6 * 140=840>> <<840 + 210=1050>>")


def test_order_chain_from_the_facts():
    q = "Raju is lighter than Suresh. Alok is lighter than Raju. Preeti is lighter than Alok. Who is the heaviest?"
    assert C.order_chain(q) == ["Preeti", "Alok", "Raju", "Suresh"]
    assert C.order_chain("किरण, सलमा से भारी है। निधि, किरण से भारी है। सबसे हल्का कौन है?") == ["निधि", "किरण", "सलमा"]
    assert C.order_chain("Raju Vikram se halka hai. Vikram Nidhi se halka hai. Sabse bhaari kaun hai?") == ["Raju", "Vikram", "Nidhi"]
    assert C.order_chain("A is taller than B. A is taller than C. Who is the tallest?") is None          # branches
    assert C.order_chain("A is taller than B. C is shorter than B. Who is the tallest?") is None         # two words


def test_snap_order_uses_the_solved_chain():
    q = "Preeti is stronger than Nisha. Gurpreet is stronger than Divya. Nisha is stronger than Gurpreet. Who is the strongest?"
    assert C.snap_order("first(Gurpreet > Nisha > Gurpreet > Divya)", q) == "first(Preeti > Nisha > Gurpreet > Divya)"
    assert C.snap_order("last(समीर)", "हरीश, ज़ोया से हल्का है। समीर, हरीश से हल्का है। सबसे भारी कौन है?") == "last(समीर > हरीश > ज़ोया)"


def test_rebuild_broken_weekday_and_clock_steps():
    assert C.rebuild_broken("Rav@gmail(20 - 2)", "Ravivar ke 20 din baad kaun sa vaar hoga?") == "Ravivar + 20"
    assert C.rebuild_broken("Shan invoice 14", "Shanivar ke 14 din pehle kaun sa vaar tha?") == "Shanivar - 14"
    assert C.rebuild_broken("clock(12 - 10:)", "Film 10 ghante chalke 12 baje khatam hui. Kitne baje shuru hui thi?") == "clock(12 - 10)"
    assert C.rebuild_broken("clock3: 9", "It is 3 o'clock now. What will the clock show 9 hours later?") == "clock(3 + 9)"
    assert C.rebuild_broken("Friday + 3", "Today is Friday. What day is it after 3 days?") == "Friday + 3"      # readable: kept
    assert C.rebuild_broken("Mon@ 3", "Today is Friday. What day is it after 3 days?") == "Mon@ 3"            # not like the day


def test_snap_compare_follows_the_question():
    assert C.snap_compare("9559 < 7438", "Kya number 9559, number 7438 se zyada hai? Haan ya nahi batao.") == "9559 > 7438"
    assert C.snap_compare("8319 > 5719", "Kya 1983 5719 se zyada hai?") == "1983 > 5719"
    assert C.snap_compare("1857 > 789", "1857, 789 se chhota hai kya?") == "1857 < 789"
    assert C.snap_compare("1582 > 1877", "Is 1582 larger than 1877?") == "1582 > 1877"
    assert C.snap_compare("5163 > 6325", "5163 and 6325: is 5163 the bigger one?") == "5163 > 6325"   # three numbers: kept
    assert C.snap_compare("710 - 40", "Is 710 more than 40?") == "710 - 40"                        # not a comparison


def test_snap_sum_fixes_a_number_copied_twice():
    rows = "एक कक्षा में 6 कतारें हैं और हर कतार में 8 बच्चे हैं। कुल कितने बच्चे हैं?"
    assert C.check_step("6 * 6", rows, first=True) == "6 * 8"
    assert C.check_step("6 * 6", "A square has a side of 6 m. Find its area.", first=True) == "6 * 6"
    assert C.check_step("6 * 8", rows, first=True) == "6 * 8"


def test_fill_left_takes_away_every_amount():
    q = "Asha has 450 rupees. She spends 120 on a bag and 75 on a book. How many rupees are left?"
    assert C.check_step("450 - 120", q, first=True) == "450 - 120 - 75"
    assert C.check_step("450 - 120 - 75", q, first=True) == "450 - 120 - 75"
    assert C.check_step("330 - 75", q) == "330 - 75"                       # a later step is the model's own
    assert C.check_step("450 - 120", "Asha has 450 rupees. She earns 75 and spends 120. How many are left?", first=True) == "450 - 120"
    assert C.check_step("120 - 75", "A bag costs 120 and a book 75. How much more is the bag?", first=True) == "120 - 75"


def test_generate_writes_a_garbled_order_step_from_the_facts():
    q = "किरण, सलमा से भारी है। सलमा, दीपक से भारी है। सबसे हल्का कौन है?"
    pieces = iter(['<<last(किरण > सलमा > "मैं" और "राम" सबसे हल्के हैं।', " सबसे हल्का दीपक है।"])
    out = C.generate(lambda t: next(pieces), "Q: " + q + "\nA:", question=q)
    assert out.startswith("<<last(किरण > सलमा > दीपक)=दीपक>>"), out
    # not an order question: a step that never closes is left as the model wrote it
    assert C.generate(lambda t: "<<12 + ", "Q", question="Ravi has 12 mangoes.") == "<<12 + "
    # a malformed order step that does reach "=" is replaced too
    assert C.snap_order("first(निसंदेह) > nिसंदेह", q) == "last(किरण > सलमा > दीपक)"


def test_snap_sum_puts_back_a_number_from_nowhere():
    q = "131 people sat in a van. 68 got off. Then 163 more sat in it. How many are in it now?"
    assert C.check_step("131 - 77 + 163", q, first=True) == "131 - 68 + 163"
    trays = "19 stamps fit in one tray. How many trays do 171 stamps need?"
    assert C.check_step("17 / 19", trays, first=True) == "171 / 19"
    hours = "Asha reads 3 hours a day for 5 days. How many minutes a day is that?"
    assert C.check_step("3 * 60", hours, first=True) == "3 * 60"          # minutes in an hour: the model's own
    assert C.check_step("131 - 77", q) == "131 - 77"                      # a later step is the model's own


def test_copy_final_joins_a_split_result():
    assert C.copy_final("5 times 23. <<5 * 23=115>> The answer is 1 15.") == "5 times 23. <<5 * 23=115>> The answer is 115."
    assert C.copy_final("<<200 + 20=220>> Yaani 2 20.") == "<<200 + 20=220>> Yaani 220."
    assert C.copy_final("<<5 * 23=115>> It is 2 15.") == "<<5 * 23=115>> It is 115 15."


def test_a_step_the_calculator_cannot_read_is_a_question_mark():
    for bad in ("5(3)", "(2)(3)", "9**9**9", "7//2", "5 +", "()"):
        pieces = iter([f"<<{bad}=", " done."])
        assert C.generate(lambda t: next(pieces), "Q") == f"<<{bad}=?>> done.", bad
    assert C.evaluate("5 * (3 + 1)") == "20"
