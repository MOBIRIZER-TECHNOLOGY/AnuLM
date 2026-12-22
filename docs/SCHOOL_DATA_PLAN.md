# School tests and training data, kindergarten to Class 10

20 Dec 2026. Pawan asked for test cases for every class from kindergarten to Class 10, about 50 times more school training and test data, and then a
new benchmark.

## What the tests cover today

| test | rows | what it covers |
|---|---|---|
| Phase 1 word-problem gate (dev / gate test) | 135 / 288 | one- and two-step sums in stories, about Class 1-5 level; no class label |
| reasoning | 645 | sums, money, clock, weekdays, order; about Class 2-6 level; no class label |
| tool choice, five sets | 1,351 | phone commands (timer, alarm, note ...); not a school subject |
| private tutor test, Class 6 | 80 | maths 20, science 18, social 16, English 13, Hindi 13 |
| private tutor test, Classes 9-10 | 50 | science 26, maths 24 |
| private tutor test, Class 12 | 60 | outside kindergarten to Class 10 |

So the pass marks used so far say nothing about school subjects by class. Kindergarten, Classes 1-5 and Classes 7-8 have no school test at all.

## Sizes

| | today | target (about 50x) | per class level (11 levels) |
|---|---|---|---|
| test questions, kindergarten to Class 10 | 130 | about 6,900 (576 topics x 12: 6 English, 6 Hindi) | about 630 |
| training rows | 19,428 | about 970,000 | about 88,000 |

Where 970,000 training rows can come from, counted honestly:

| source | rows | state |
|---|---|---|
| own exercises with computed answers (maths, science numericals, grammar drills), all levels | about 500,000 | generators exist for 65 topics; the other maths topics need new ones |
| open maths data already on this PC (MIT: Orca-Math English 200,035 and Hindi 200,000; GSM8K 7,473 in English and twice in Hindi) | about 400,000 after cleaning and removing anything near a test | on disk; needs a level for each row |
| questions from the 22,349 open passages (CC BY / CC BY-SA), written by the local model and judged | about 50,000 | 270 checked rows an hour measured on 18-19 Dec, so about 8 days of GPU time |
| own reading, grammar and fact questions | about 20,000 | 823 today |

Rows are not knowledge: half a million computed exercises teach methods, not science or history. The results are therefore always shown by class and
subject, never as one number.

## Order

1. **Test set first** (`schoolbench_v1`), so that nothing later can be written to fit it: computed maths questions, then own questions for the other
   subjects. Half is a development set, half a gate test that is not read. Baseline for v17 and the latest model.
2. **Training data in steps of 10x, 25x, 50x.** Train and benchmark after each step, and go on only while the school scores rise.
3. **New benchmark**, by class, subject and language.

## Rules

- Test questions are our own wording, never in a training set; their hashes go in `edtech/eval_private_keys.txt`.
- NCERT and board books are not trained on, not shown and not used in prompts. Only sources in `edtech/licences.json` marked for training.
- Every set gets a builder, a review and a registry entry, and is checked against every test set.
- One GPU: writing questions with the local model and training cannot run at the same time.

## Time

| step | estimate | basis |
|---|---|---|
| test set, all 576 topics | within a day | about 6,900 questions written by Claude, plus checking and reading them |
| training data 10x | within a day after that | mostly computed exercises and open maths data already on this PC; no GPU |
| passage questions for 50x | about 8 days of GPU time | 50,000 rows at the measured 270 checked rows an hour |
| one training pass over 970,000 rows | about 25 hours | v22 took 12,080 s for 4,000 steps of about 64 rows; school rows at half of the mix |

So 50x takes about 10 days, nearly all of it GPU time. Without the passage questions it is about 2-3 days, but science, social science and reading would
then stay thin.

## Update 22 Dec 2026: what the training rows are for, all classes, and the mix rule

### Why v25 and v26 missed v3val (pass 85; v24 85.3, v25 80.3, v26 79.7)

Saved answers (`logs/reasoning/v2{4,5,6}_v3val.jsonl`, 300 questions) compared item by item:

- v25 lost 25 questions v24 had right and gained 10; v26 lost 28, gained 11; 15 were lost by both.
- Nearly every new miss is the **sign of a step**: "left", "fell into the river", "lent", "sold for" read as *more*, or "came back"
  read as *less* (v25: 21 of 25 wrong operation, 4 wrong number of steps; v26: 24 of 28). Numbers, format and calculator use are fine.
- By kind: two removals (R_R) 100 -> 72 -> 61%; add then remove (A_R) 79 -> 71 -> 56%. One-step, R_A and "groups" kinds held.
- By language: Hindi 85 -> 72% (v25), English 86 -> 71% (v26); Hinglish rose (85 -> 88 -> 89%).

Share of each group in the mix (`experiments/queue/mix_shares.py`; the trainer samples a task with weight / sum of weights):

| | v24 | v25 | v26 |
|---|---|---|---|
| older word problems (`words`, wordproblems_v4) | 12.1% | 10.2% | 9.3% |
| harder stories (words5, words6) | 17.0% | 14.3% | 22.3% |
| reasoning (calc_v12) | 8.7% | 7.4% | 6.7% |
| phone plans (multistep, toolkit) | 20.9% | 17.6% | 16.0% |
| tool choice | 14.6% | 12.3% | 11.2% |
| school sets | 3.9% | 18.9% | 17.1% |
| steps from v24 | - | 8,000 | 16,000 |

**Verdict on the guess:** partly supported. The share of the older, easy two-step stories (the kind v3val tests) fell 12.1 -> 10.2 -> 9.3%
and v3val fell with it, step by step. But "word-problem maths" as a whole is not the explanation: v26 had *more* word stories than v24
(31.6% against 29.1%) and was still worse, because the extra went to the harder words5/6 stories and the easy ones shrank further. The
other change is length: 8,000 and 16,000 steps of drift away from v24 (v24 itself was 1,200 steps). The two cannot be told apart from
these runs. A 5-point drop on 300 questions is about 15 questions; v25's 25 lost against 10 gained is unlikely to be chance (sign test p about 0.02).

v27 (running) uses v25's mix, so expect the same risk on v3val. v29 (queued) adds readbook at 0.20 to v24's weights, so the older stories
fall to 11.1% and tool choice to 13.3%: smaller dilution, still below v24.

### The mix rule from now on

1. The protected groups keep **v24's share**, not v24's weight: older stories 12.1%, words5/6 17.0%, reasoning 8.7%, phone plans 20.9%,
   tool choice 14.6% (73.3% together). New school tasks are paid for only from the other 26.7% (chat, reading, intent, tool-call, speech,
   vision, tutor). In weights: keep v24's protected weights and keep the **sum of all weights at 2.06**.
2. So school data (tutor included) can have at most about 15% of the mix if chat, reading, intent, tool-call, speech and vision keep half their share; above that, lengthen the run instead of
   raising the share. Watch the held loss of asr_hi, caption, vqa, chat: no more than 10% worse than v24's.
3. Before a new mode goes in the queue: `python -X utf8 experiments/queue/mix_shares.py <its train log after the task lines>` must print
   "as v24" (exit 0). A first 50-step dry run is enough to get the task lines.
4. Add a little of the failing kind, from our own generator, not from v3val: two-step stories where the second verb removes
   (left, fell, lent, sold, gave away, ate) in Hindi and English, and "came back / returned" as add. Also the Hinglish "kha liye" sums (HANDOVER item 5).
5. Short runs from the best adapter (v24-style, 1,200 to 2,400 steps) before long ones. A 32,000-step run only when a short run with the
   same mix passed.

### What the training rows teach, kindergarten to Class 10

A 400M model cannot hold the syllabus and should not try: facts of a chapter come from the book search (the app's packs, measured
95% right passage first). The training rows teach the model to *use* a passage and to *do* things:

| row type | share of school rows | what one row looks like | languages |
|---|---|---|---|
| answer from a given passage | 35% | passage + question -> short answer quoted or rephrased from it, or "not in this passage" | hi, en, hinglish |
| explain from a given passage | 15% | passage + "explain simply / give an example / why" -> 2-4 sentences for a child of that class | hi, en |
| method and worked sums | 35% | question -> steps with `<<calc>>`, the rule named in one line | hi, en, hinglish |
| check my answer | 5% | question + a child's wrong answer -> where the mistake is, the right step | hi, en |
| language skills | 10% | grammar drills, word meaning in a sentence, hi <-> en of a simple sentence, letter / paragraph outline | hi, en |

Not trained: closed-book facts ("who wrote ...", "capital of ...", dates, definitions to recite). Existing closed-book rows
(`class1_9_qa_v1`, `class10_12_qa_v1`) are rewritten as passage + question, or dropped.

### Coverage by class and subject (sources: open or our own only)

| classes | maths | science / EVS | social science | English | Hindi |
|---|---|---|---|---|---|
| KG | counting, more/less, shapes, patterns: own generators (`edtech/syllabus/kindergarten.json`) | picture-free talk rows: own | - | letters, words, rhymes from own short passages | वर्ण, मात्रा, शब्द: own |
| 1-2 | number, add/subtract stories, money, time: own generators, IITB Hindi maths (CC0) | own short passages (body, plants, animals) | - | own reading passages, TaleemSquare reading (CC BY) | own passages, grammar drills |
| 3-5 | 4 operations, fractions, measurement, money, time: own generators, Orca-Math (MIT) hi/en, GSM8K (MIT), TaleemSquare maths (CC BY) | EVS passages: Hindi/English Wikipedia (CC BY-SA), DIKSHA CC BY | maps, family, community: Wikipedia passages | reading, grammar: own, TaleemSquare | reading, grammar: own, Hindi Wikipedia |
| 6-8 | integers, ratio, algebra start, geometry by computed answers: own generators, Orca-Math, TaleemSquare | numericals_v18 (own), passages from Wikipedia / DIKSHA; QASC / ARC train splits (check licence per set; test splits for scoring only) | history, geography, civics: passage questions only | grammar, comprehension: own, SQuAD / BoolQ train (share-alike: the derived set is shared alike) | grammar, comprehension: own, indic-squad / boolq-indic (share-alike) |
| 9-10 | algebra, linear equations, quadratics, trigonometry, statistics, mensuration: own generators with computed answers | physics / chemistry numericals (own), passages | passage questions only | as 6-8 plus writing outlines | as 6-8 plus writing outlines |

Passage questions are written by the local model (qwen3) from open passages and judged, as for readbook_v1; never from NCERT or board text,
and never with that text in the prompt. ROPES stays out until its passage source is checked. Benchmarks (IndicQA, XQuAD, Belebele, SVAMP test,
MAWPS test) are scoring only.

### Order of work (CPU while v27 holds the GPU)

1. `schoolbench_v1` part 2 (Classes 6-10 maths, then the other subjects, passage-given questions for science and social science), so the tests
   exist before the data.
2. Clean TaleemSquare maths (27,094 rows) and the share-alike reading sets; tag every row with class, subject, row type, language, `src`.
3. Generators for the missing maths topics; the "sign of the step" stories of rule 4.
4. First school step (10x): about 190,000 rows, row types as in the table above, mix by the rule above. Train a short run from v24, benchmark
   by class and subject and v3val; go on to 25x and 50x only while school scores rise and every pass mark holds.
5. Any new data upload to `toonist/AnuLM-data` waits for Pawan's yes.

### v27 so far (22 Dec, 05:30): the old maths is behind v24 and has stopped improving

Held-out loss on the same validation files (lower is better; v24 = its final adapter, read at the start of v25's log):

| set | v24 | v25 end (v3val 80.3) | v27 @7,600 | v27 @8,000 (saved best) | v27 @9,200 |
|---|---|---|---|---|---|
| words (older stories) | 0.598 | 0.575 | 0.657 | 0.658 | 0.675 |
| words5 | 0.397 | 0.400 | 0.532 | 0.494 | 0.471 |
| words6 | 0.434 | 0.453 | 0.579 | 0.547 | 0.539 |
| reasoning | 0.395 | 0.378 | 0.520 | 0.517 | 0.499 |
| phone plans (multistep) | 0.024 | 0.022 | 0.033 | 0.039 | 0.032 |
| tool choice | 0.021 | 0.042 | 0.036 | 0.024 | 0.080 |

Proposal (not done, v27 untouched): v28 starts from v27 with even more words5/6, which shrinks the older stories further. Instead give v28,
and v29, the protected shares of v24 (rule 1): v28 weights words 0.42, words5 0.34, words6 0.25, reasoning 0.30, multistep 0.68, toolkit 0.05,
tool choice 0.51, the rest as v27; v29 the same scaled by 1.36 over v24's weights. v27's own v3val is measured by the queue; it is not published below 85.

### Structure: the syllabus topic list, our own questions (22 Dec)

Only the syllabus *structure* is used: which chapters and topics each class has, in our own words (`edtech/syllabus/classes.json`, CBSE
ids for Classes 1-10, and `kindergarten.json`). No textbook text or exercises in training rows or in prompts. Topics per class:

| class | KG | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| topics | 27 | 26 | 27 | 43 | 45 | 46 | 68 | 72 | 72 | 67 | 83 | 576 |

(maths, English, Hindi in every class; EVS KG and 3-5; science and social science 6-10.)

Every new school row carries `class`, `subject`, `topic` (the topic id), `type` (passage_answer, passage_explain, method, check, language),
`lang` and `src`. `experiments/tutor/topic_gaps.py <train files>` counts rows per topic and lists the class/subject cells with topics below a
minimum. Today's school sets have no topic id (e.g. primary_maths_v1: 637 rows, all untagged), so the first job is to tag them, then fill the gaps.
Work that needs the GPU (passage questions written by the local model) waits while v27 runs.

**Done 22 Dec (Pawan: yes):** v28 and v29 in the queue now run the new modes `v28s` and `v29s` (same files, learning rate, steps and
starting adapter as before; only the weights changed). Share check (`mix_shares.py mode:v28s mode:v29s`): both "as v24": older stories 12.1%,
words5/6 17.0%, reasoning 8.6 / 8.7%, phone plans 21.0 / 20.9%, tool choice 14.7 / 14.6%. v27 unchanged.

**22 Dec, later:** rule 4 is done as `wordproblems_v7` (1,224 rows, `experiments/reasoning/REVIEW_wordproblems_v7.md`). Correction to rule 4:
"lent" and "returned" are verbs that the builders hold out on purpose so that v3val tests unseen verbs; they are not trained on. The new
stories use other verbs (sold, ate, spent, fell, broke, deleted, came back). Existing school rows now have topic ids (numericals_v18 by a side
file, `experiments/tutor/tag_topics.py`); `docs/topic_gaps_2026-12-22.md`: 128 of 576 topics have no school row, all of KG and Class 10
social science among them, and no topic has 50 rows yet outside a few maths and science numericals topics.

### Proposal (22 Dec, not in the queue): row types aimed at clearing doubts

Suggested by the voice-call session from the research Pawan asked for this morning; for Pawan to decide. The app is there to clear a child's
doubt, and code (the calculator steps) does the arithmetic, so fewer worked-sum rows and more explaining:

| row type | table above | proposal |
|---|---|---|
| answer from a given passage | 35% | 30% |
| explain this passage simply | 15% | 25% |
| method and worked sums | 35% | 20% |
| one hint on a child's given mistake (not the whole answer) | 5% (check my answer) | 15% |
| make one check question on the passage | - | 5% |
| language skills | 10% | 5% |

These shares are inside the school part of the mix only; the protected maths and tool-choice shares (rule 1) do not change. The hint and
check-question rows need new builders (own wording, from open passages and own exercises); until then taleem_maths_v1 and numericals fill
the method share, which is already above 20%.
