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

## Status 2026-12-16 evening
- v14 (training now): v13 + `data/edtech/tutor_v14` (5,616 Class 6 Q&A rows; builder experiments/tutor/build_tutor_v14.py,
  which shuffles MCQ options). Scored by logs/agent_multistep/runcopy/v14/score_v14.sh, incl. a new private Class 6 eval.
- Open material ready for a later round: `data/edtech/open/chunks.jsonl`, 22,349 chunks / 6.64 M words (en 15.9k, hi 6.1k;
  77% CC BY-SA). Raw text, not Q&A: turn it into reading-comprehension / grounded-answer rows (questions written by us or
  by a local model with an allowed licence, answer grounded in the chunk, attribution kept), review, overlap-check, then mix.
  DIKSHA licences are the uploader's word: drop by doc_id on any take-down. See edtech/data/REVIEW_open_sources.md.

## Model answer issues (2026-12-16 night)
- App side fixed first (commit b8138b9): answer bank in the Class 6 packs (4,416 own Q&A rows; the commit message
  says 4,688, wrong), best book sentences when the reader's span fails, page-scan sentences as the answer,
  LiveGuard for today's news / scores / weather / prices, date and time from the clock.
- For the model: `experiments/tutor/build_live_refusals.py` -> `data/edtech/live_v1` (52 rows, en+hi, "I can't know
  today's news offline"). Small on purpose; mix at a low weight with the Class 6 Q&A (which has the look-alike
  answerable questions, e.g. "मौसम क्या होता है?") so the model does not learn to refuse every "आज".
- Still open on the model side: the extractive reader runs with the adapter off (base model), so retraining the
  adapter does not change it; "explain"/"example" answers now come from the bank and the book, not the model.

## v14 scores (17 Dec 2026, scored 23:43–01:09)

| Score | v11 | v12 | v13 | v14 |
|---|---|---|---|---|
| Multistep test | 93.2 | 91.8 | 92.8 | 93.5 |
| fresh_s41 | 95.0 | 93.9 | 93.9 | 95.3 |
| Multiquery main (model cols) | 98/98/97/94 | 98/98/97/94 | 98/98/97/94 | 98/98/97/93 |
| Multiquery fresh1215 | 96/96/94/28 | 94/94/92/26 | 96/96/93/26 | 96/96/93/26 |
| Reasoning (calc) | 66.0 | 77.1 | 77.1 | 77.1 |

v12 re-scored in the train venv (v12_venv): same as before (91.8 / 93.9 / 77.1).

Private tutor eval (130 Q, must-match): v11 5.4%, v13 4.6%, v14 7.7%. Read the hits: most are
echoes (the answer word is in the question: 5 of 7, 5 of 6, 8 of 10). Real hits: 2 / 1 / 2.
Looping answers ("एक थर्मामीटर पर एक थर्मामीटर पर …"): 25 / 23 / 58 of 130, so v14 loops
more. No model can tutor free-form; the app's answer bank and book-sentence answers carry it.
Phone model: keep v11 (v14's planner gain is +0.3, within noise, and it loops more).
