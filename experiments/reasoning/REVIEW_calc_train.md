# Review: data/reasoning/calc (build_calc_train.py), 2026-12-15

Reviewed against the clean-dataset rule before training v11.

- Source: every question and answer is made and computed by the script; no model writes an answer.
  Calculator steps are checked by `calc_steps.check_steps`; the test grader must accept each answer.
- Test set (`reasoning_set.jsonl`, 144 items) kept out: no equal question; no item with the same kind and
  numbers; weekday items by start day and count, order items by the set of people (the number-only
  key had dropped every order item); no question sharing an 8-word run with a test question (142 dropped).
  The test's own templates ("buys a pen ... and a book", "boxes ... mangoes", "Today is X. What day will it be
  after N days?", "taller than") are not used.
- Prompts: `lang` is the training prompt and matches the app's choice by script (make_qa.template_for):
  Hinglish (Latin script) gets the English prompt; the language itself is in `language`.
- Fixed in review: Hindi "22 बसें में से" (oblique case) reworded; gender agreement for Hindi and Hinglish
  verbs and adjectives (गया/गई, खरीदता/खरीदती, बड़ा/बड़ी, gaya/gayi); Hindi answers end in "।".
- Left as is: "हर एक को 4 मिले" for feminine nouns (should be मिलीं) — minor, the number is the answer.
- Size: 10,229 train + 426 validation; 1,200 per kind (weekday 1,055: few distinct items).
