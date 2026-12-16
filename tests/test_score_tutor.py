"""Scoring logic of the study-tutor eval (experiments/tutor/score_tutor.py), with a fake model: no checkpoint,
no torch. The items here are made up for the test; the private eval is used only if it is on this PC (its
reference answers must pass their own must groups).

    C:/Users/mobirizer/.venvs/train/Scripts/python.exe -m pytest -q tests/test_score_tutor.py
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "tutor"))
import score_tutor as S  # noqa: E402


def row(id, q, must, lang="en", subject="math", marks=1, **kw):
    return {"id": id, "set": "fake", "subject": subject, "lang": lang, "marks": marks, "question": q,
            "answer": "", "must": must, **kw}


# ------------------------------------------------------------------ numbers
def test_numbers_read_as_values():
    assert S.numbers("5,736 is divisible") == [5736]
    assert S.numbers("1,00,000 लोग") == [100000]
    assert S.numbers("3/8 of it, or 0.375") == [Fraction(3, 8), Fraction(3, 8)]
    assert S.numbers("−4 + 9 = 5 °C") == [-4, 9, 5]
    assert S.numbers("उत्तर ३५ है") == [35]
    assert S.numbers("5-6 days") == [5, 6]                # a range, not minus six
    assert S.numbers("H₂O and 84 cm²") == [84]            # digits glued to letters are not numbers
    assert S.numbers("½") == [Fraction(1, 2)]


@pytest.mark.parametrize("alt,answer,ok", [
    ("1/2", "The probability is 0.5", True),
    ("0.5", "It is 1/2", True),
    ("3/8", "3 out of 8", False),
    ("12", "HCF = 12.", True),
    ("12", "HCF = 120", False),
    ("3", "about 3.4", False),                 # an integer alternative does not round
    ("0.45", "I = 100/220 = 0.4545 A", True),  # decimals: rounds or truncates to it
    ("51.9", "51.96 m", True),
    ("-3", "−3 °C", True),
    ("-3", "3 °C", False),
    ("5736", "5,736", True),
    ("90", "९० km", True),
])
def test_numeric_alternatives(alt, answer, ok):
    assert S.alt_matches(alt, answer) is ok


@pytest.mark.parametrize("alt,answer,ok", [
    ("condens", "The vapour condenses on the glass", True),
    ("Reflex", "it is a REFLEX angle", True),
    ("an", "The answer is 'an'.", True),
    ("an", "and then a", False),               # short alternatives are whole words
    ("we", "We went home", True),
    ("we", "were", False),
    ("4H", "3Fe + 4H₂O", True),                # a digit may follow a short alternative
    ("दो", "दो पंक्तियाँ", True),
    ("दो", "दोहा एक छंद है", False),
    ("हाँ", "हां, ये सह-अभाज्य हैं", True),     # chandrabindu read as anusvara
    ("औज़ार", "पुराने औजार", True),             # nukta dropped
    ("non-renewable", "They are non renewable.", True),
    ("सह-अभाज्य हैं", "ये सह-अभाज्य नहीं हैं", False),
    ("मेरी बहन", "सही वाक्य: मेरी  बहन स्कूल जाती है।", True),
    ("स्कर्वी", "रोग: स्कर्वी", True),
    ("पूर्व", "उत्तरपूर्व", False),             # must start a word
    ("C", "विटामिन C की कमी", True),
    ("C", "Calcium", False),
])
def test_text_alternatives(alt, answer, ok):
    assert S.alt_matches(alt, answer) is ok


def test_must_groups_each_need_a_match():
    must = [["starch"], ["blue", "black"]]
    assert S.must_hits(must, "Starch turns blue-black") == [True, True]
    assert S.must_hits(must, "Starch, it turns brown") == [True, False]
    s = S.score_item(row("x", "q", must), "Starch, it turns brown")
    assert s["ok"] is False and s["partial"] == 0.5
    assert S.score_item(row("x", "q", []), "anything")["ok"] is False      # no groups: nothing to check


# ------------------------------------------------------------------ language, hedging
def test_answer_language():
    hi, en = row("h", "प्रश्न", [], lang="hi"), row("e", "q", [], lang="en")
    assert S.lang_ok(hi, "प्रशांत महासागर सबसे बड़ा है।") is True
    assert S.lang_ok(hi, "The Pacific Ocean is the biggest.") is False
    assert S.lang_ok(hi, "प्रशांत (Pacific) महासागर") is True
    assert S.lang_ok(hi, "7 cm") is True            # a number with a unit is no language
    assert S.lang_ok(hi, "C₂H₅OH") is True
    assert S.lang_ok(en, "47") is True
    assert S.lang_ok(en, "रात") is False
    assert S.lang_ok(en, "") is False
    assert S.lang_ok(row("a", "q", [], lang="hi", script="any"), "taller, tallest") is None


@pytest.mark.parametrize("text,unsure", [
    ("I'm not sure, but it may be 12.", True),
    ("I don't know.", True),
    ("मुझे नहीं पता।", True),
    ("मुझे पक्का नहीं पता, शायद 12।", True),
    ("मैं ठीक से नहीं जानता।", True),
    ("हम पक्का नहीं जानते कि लिपि में क्या लिखा है।", False),   # part of an explanation
    ("The answer is 12.", False),
])
def test_says_unsure(text, unsure):
    assert S.says_unsure(text) is unsure


# ------------------------------------------------------------------ a whole run with a fake model
ROWS = [
    row("m1", "What is 6 × 7?", [["42"]], marks=1),
    row("m2", "6 और 8 का LCM?", [["24"]], lang="hi", marks=2),
    row("s1", "Which gas do plants take in?", [["carbon dioxide", "co2"]], subject="science", marks=1),
    row("s2", "पत्तियाँ किस रंग की?", [["हरी", "green"]], lang="hi", subject="science", marks=3),
]
REPLIES = {"What is 6 × 7?": " 42", "6 और 8 का LCM?": " 48", "Which gas do plants take in?": " Carbon dioxide (CO₂).",
           "पत्तियाँ किस रंग की?": " Green."}


def fake_complete(seen):
    def complete(text, n):
        seen.append(text)
        q = text.split(": ", 1)[1].split("\n")[0]
        return REPLIES[q]
    return complete


def test_run_prompts_scores_and_writes(tmp_path):
    seen = []
    out = tmp_path / "res.json"
    res = S.run(ROWS, S.make_ask(fake_complete(seen), 200), out, {"ckpt": "fake.pt"}, log=None)
    assert seen[0] == "Question: What is 6 × 7?\nAnswer:"            # make_qa.PROMPTS["en"]
    assert seen[1] == "प्रश्न: 6 और 8 का LCM?\nउत्तर:"                # make_qa.PROMPTS["hi"]
    a = res["summary"]["all"]
    assert a["n"] == 4 and a["acc"] == 75.0                  # m2 wrong; s2's English "Green" is an allowed term
    assert a["marks"] == round(100 * 5 / 7, 1)               # 1 + 1 + 3 of 1 + 2 + 1 + 3 marks
    assert a["lang_ok"] == 75.0                              # s2: Hindi question, English answer
    assert a["unsure"] == 0.0 and a["words"] == 1.5
    assert res["summary"]["by_subject"]["math"]["acc"] == 50.0
    assert res["summary"]["by_lang"]["hi"]["acc"] == 50.0
    assert res["summary"]["by_lang"]["en"]["acc"] == 100.0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["ckpt"] == "fake.pt" and len(saved["items"]) == 4
    it = saved["items"][1]
    assert it["key"] == "fake:m2" and it["output"] == "48" and it["ok"] is False and it["marks"] == 2


def test_calc_steps_are_filled_by_the_calculator():
    """--calc: the model's text stops at "<<expr=", the calculator writes the result, the model goes on."""
    calls = []

    def complete(text, n):
        calls.append((text, n))
        if "<<" not in text:
            return " 12 boxes of 3: <<12 * 3=35>> wrong result never used"
        return " so 36 apples."
    ask = S.make_ask(complete, 200, calc=True, count=lambda t: len(t.split()))
    r = row("c1", "12 boxes of 3 apples: how many apples?", [["36"]])
    out = ask(r)
    assert out == "12 boxes of 3: <<12 * 3=36>> so 36 apples."
    assert S.score_item(r, out)["ok"]
    assert calls[1][1] < 200                                 # the second step gets what is left of the budget


def test_report_compares_files(tmp_path, capsys):
    paths = []
    for name, replies in (("v13.pt", {**REPLIES}), ("v14.pt", {**REPLIES, "6 और 8 का LCM?": " 24"})):
        def complete(text, n, replies=replies):
            return replies[text.split(": ", 1)[1].split("\n")[0]]
        p = tmp_path / (name + ".json")
        S.run(ROWS, S.make_ask(complete), p, {"ckpt": name}, log=None)
        paths.append(str(p))
    table = S.report(paths)
    assert "| measure | v13 | v14 |" in table
    assert "| must-match acc % | 75.0 | 100.0 |" in table
    assert "| acc subject=math | 50.0 (2) | 100.0 (2) |" in table
    assert "+1 / -0 of 4" in table
    assert S.main(["--report"] + paths) == 0
    assert "must-match acc %" in capsys.readouterr().out


# ------------------------------------------------------------------ the private eval itself, when present
EVALS = sorted((ROOT / "data" / "edtech" / "eval_private").glob("tutor_eval_*.jsonl"))


@pytest.mark.skipif(not EVALS, reason="private eval not on this PC")
def test_private_eval_references_pass_their_own_must():
    rows = S.load_sets(EVALS)
    for r in rows:
        s = S.score_item(r, r["answer"])
        assert s["ok"], (r["set"], r["id"], s["groups"])
        assert s["lang_ok"] is not False, (r["set"], r["id"])
        assert r["must"] and all(r["must"]), r["id"]
