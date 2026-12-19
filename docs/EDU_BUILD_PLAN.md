# Study app plan: PC side (19 Dec 2026)

The agreed plan is Pawan's doc: https://claude.ai/artifact/1e1Ft1CwPVdKvrvZm55UrG. It has three phases; a phase starts only when the
gate before it passes. This page tracks the PC's part only.

## Phase 1 (target 22 Dec)

| item | status, 19 Dec |
|---|---|
| v18 trained | done (3,000 steps); validation running |
| Word-problem maths | "45 mangoes, 18 sold" gave 2.5 because the model chose 45 / 18; the calculator was right. Gate set built: 288 questions, 12 stories, 3 languages (`experiments/reasoning/build_wordgate_v1.py`) |
| RAG: chapter filter, score threshold | already in the SDK (`Filter`, `min_cosine`) |
| RAG: "not in the book", page number | added: `RagGraph.book()`. With no match the model is not asked; the page is shown only for a supported answer |
| Tool calls decoded by a grammar | already in the SDK (`ToolCallGrammar`): only declared tools, keys and value types can be written |
| SDK in step with the Mac | done: the Mac's logging changes merged; 110 SDK and 321 app tests pass |

**Gate:** v18 passes the word-problem set; reasoning 90%+ and tool choice 90%+, with Hindi and Hinglish shown separately.
The plan gives no pass mark for the word problems; 90% is assumed here.

## Phase 2, prepared but not started

- `experiments/tutor/gen_topic_kb_v1.py`: six parts per topic (explanation, another way, worked example, mistakes, activity, 4 checks).
- NCERT books for reference: `experiments/tutor/fetch_ncert_private.py`, into `data/edtech/private_ncert/` (git-ignored).

## The line we keep on the books

NCERT's notice allows downloading for reference. It forbids republishing and use in "digital content packages or software".
So the book text is never committed, uploaded, packed, shown, trained on, or put in a prompt that writes our notes. Notes are
written from our own topic list; the books check coverage and facts; any 8-word run shared with a book is dropped.
