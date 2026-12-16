# Next training round (after the app redesign): what goes in, what to fix first

Pawan, 2026-12-16: fold the new licence-clean study data into the next training round after the app work.
Local only; open-sourcing waits for his yes.

## New data
- `edtech/qa/class6/*.jsonl`: our own Class 6 Q&A, 5,888 rows (maths 864, hindi 1264, english 1552, science 928,
  social 960, Cambridge-only 320; half Hindi, half English). Spec `edtech/qa/QA_SPEC.md`, checker `edtech/qa/check_qa.py`, reviews
  `edtech/qa/REVIEW_class6_*.md`.
- `data/edtech/open/` (not in git): CC BY / CC BY-SA / public-domain chunks, builders and manifest in `edtech/data/`,
  licences in `edtech/licences.json`. Use as reading / grounded-answer material with attribution kept; CC BY-SA
  (Wikipedia, Wikibooks) is share-alike: note it in the model card when releasing.
- Tool-call mistakes seen with the token grammar (docs/SDK_RAG_SPEC.md, toolbench): volume up/down swapped,
  "open my notes" -> add_note, phone number into answer, "what time is it" -> set_reminder, "tell X" -> set_reminder,
  send_sms number "raha". Write fresh training rows for these patterns (never from eval sets).

## Fix in the training builder before use
- MCQ option position bias: the right option sits first far more often than chance (2026-12-16 count over mcq rows:
  maths 67 first / 38 second / 3 third; hindi 87/69/2; english fixed in its assemble.py). Shuffle options
  deterministically (seed from row id) when the answer text names the option by its words, not by a letter.
- Language-subject rows (hindi 109) keep `\n` inside answers for letter layout; decide single-line vs kept.
- Second reader: a teacher or the data-reviewer agent reads a sample of every subject before training.
- Keep the eval-overlap check (`check_qa.py --full`) and `python -m anulm.data.licences check` on the final mix.
