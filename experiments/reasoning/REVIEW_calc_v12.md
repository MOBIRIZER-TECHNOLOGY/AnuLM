# Review: reasoning data v12 (calculator steps), 2026-12-16

Built by `python experiments/reasoning/build_calc_train.py` (default `--version v12`), seed 1215,
`--per 400`. Output `data/reasoning/calc_v12/{train,validation}.jsonl` (not in git): 15,494 train,
645 validation. `--version v11` still rebuilds v11's data byte for byte (checked with cmp).

## Why

v11 on the 144-item test set (calculator on): 66% overall; order 29%, weekday 50%, compare 67%,
money 75%. What its wrong answers show:
- order: the chain was right ("Ravi > Sita > Rahul") but the named person was the wrong end or the
  middle, and the trait word was wrong ("in weight" for a height question).
- weekday: the start day miscopied (Thursday -> Wednesday), or the answer sentence ignored the
  calculator's day.
- compare: all 8 misses Hinglish, the step's operator the wrong way round.
- money: numbers miscopied (125 -> 110).

## What changed

- Order is a calculator step now: `<<last(Ravi > Sita > Rahul)=Rahul>> Rahul is the youngest.` The
  model writes the chain in the comparative's direction and only chooses first or last; the calculator
  (calc_steps.py, CalcSteps.kt) names the end. 9 English, 8 Hindi and 8 Hinglish traits, both directions
  (older/younger, heavier/lighter, ...); facts in order half the time, shuffled half the time; 3 or 4 people.
  No taller/shorter (लंबा / lamba): that is the test's own fact sentence.
- Weekday: 2 or 3 more wordings per language, counts up to 20.
- Compare: bigger/greater/larger/more/smaller/less/lower; Hindi ज़्यादा/बड़ा/अधिक/कम/छोटा;
  Hinglish zyada/bada/adhik/kam/chhota in three word orders. Not "Kya a bada hai b se?" (the test's).
- Money: 2 more wordings per language (pays, took to the fair).
- 20 more names, none used by the test set.
- Rows: order x2.5, weekday, compare and money x2 the other kinds.
- The grader (run_eval.grade) now looks for an answer word outside `<<...>>` steps (a chain names every
  person). v11's 144 replies grade the same under it: 95 before and after.

## Checks (all pass)

- No test question; no same numbers / same people / same start day and count (as v11);
  no shared 8-word run (869 dropped); new: no question with a test question's wording once numbers,
  names and days are blanked (`frame()`: 0 generated; it catches the test's own wordings, checked on three).
- Every step's result is the calculator's (`check_steps`) and the test grader accepts every answer.
- No train/validation overlap. first/last 1,459/1,429; yes/no 1,142/1,170; no "taller" anywhere.
- Per kind and language: order ~960, weekday 736-769, compare/money ~770, others ~385.
- Read 20 rows across the four kinds by hand: answers right, Hindi gender agreement right
  (सलमा सबसे छोटी है), Hinglish wording natural.

## Limits

- Still template data for 9 kinds. A gain on the test set is partly the kinds, not general reasoning.
- Order asks only for the top or bottom, not the middle, and never mixes the two directions in one question.
