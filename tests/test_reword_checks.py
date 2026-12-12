"""The rewording filter (mobile/agent/distill/reword_traces.py) against what a person found.

Two review sheets were marked by a person (REVIEW_train.md: 14 of 100 wrong; REVIEW_train_round2.md:
6 of 100). Each error type became a check. These tests pin that: the rows the person rejected stay
rejected, the rows they accepted stay kept, apart from the few listed with the reason.
See mobile/AGENT_DISTILL_PLAN.md, Phases 2b and 3b.

    python -X utf8 -m tests.test_reword_checks
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISTILL = ROOT / "mobile" / "agent" / "distill"
sys.path.insert(0, str(DISTILL))
sys.path.insert(0, str(DISTILL.parent))
import reword_traces as R  # noqa: E402

# Rows the person rejected that no rule can catch safely (the reason is in the plan).
MISSED = {"REVIEW_train.md": {"12"},                    # the original has no verb either
          "REVIEW_train_round2.md": {"21", "37"}}       # needs understanding, not a rule
# Rows the person accepted that the checks drop: the cost is data, not errors.
OVER_STRICT = {"REVIEW_train.md": {"26", "37", "66"}, "REVIEW_train_round2.md": set()}


def _trace(message, answers, lang="en", src="pair"):
    rows, results = [], []
    for k, a in enumerate(answers, 1):
        q = "फ़ोन टूल कॉल: " + message + "".join(f"\nनतीजा {i}: {t}" for i, t in enumerate(results, 1))
        rows.append({"message": message, "question": q, "answer": a, "step": k, "lang": lang, "src": src})
        if a != "done":
            results.append(a.split(" ")[0] + " = ok")
    return rows


def test_a_span_must_stay_whole_words():
    # "25 min" is inside "25 minutes", but the phone's decoder cannot copy part of a word.
    rows = _trace("Call Lakshmi and set a timer for 25 min",
                  ['call {"contact": "Lakshmi"}', 'set_timer {"duration": "25 min"}', "done"])
    bad = R.verdict(rows, "Call Lakshmi and start a timer for 25 minutes", set())
    assert any("decoder" in p for p in bad), bad


def test_a_good_rewording_is_kept():
    rows = _trace("Call Lakshmi and set a timer for 25 min",
                  ['call {"contact": "Lakshmi"}', 'set_timer {"duration": "25 min"}', "done"])
    assert R.verdict(rows, "Please call Lakshmi, then set a timer for 25 min", set()) == []


def _sheet(name):
    f = DISTILL / name
    by = R.traces("train") if (R.C.OUT / "multistep_train.jsonl").exists() else None
    if by is None:
        print("        (data/omni not here: skipped)")
        return None
    out = []
    for line in open(f, encoding="utf-8"):
        if re.match(r"\| \d+ \|", line):
            n, ok, _lang, was, now = [c.strip() for c in line.strip().strip("|").split("|")]
            out.append((n, ok.startswith("[no"), by[was], now))
    return out


def _check_sheet(name):
    rows = _sheet(name)
    if rows is None:
        return
    for n, rejected, trace, now in rows:
        bad = R.verdict(trace, now, set())
        if rejected and n not in MISSED[name]:
            assert bad, f"{name} #{n}: the person rejected it, the checks keep it"
        if not rejected and n not in OVER_STRICT[name]:
            assert not bad, f"{name} #{n}: the person accepted it, the checks drop it: {bad}"


def test_the_first_review_is_respected():
    _check_sheet("REVIEW_train.md")


def test_the_second_review_is_respected():
    _check_sheet("REVIEW_train_round2.md")


def main():
    import traceback
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}")
            print("        " + "".join(traceback.format_exception_only(type(e), e)).rstrip())
    print(f"\n{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
