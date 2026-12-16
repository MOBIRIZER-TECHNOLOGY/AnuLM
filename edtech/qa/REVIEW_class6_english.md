# Review: Class 6 English Q&A (`edtech/qa/class6/english.jsonl`)

What ran: `check_qa.py edtech/qa/class6/english.jsonl --full` gives **1552 rows, 0 errors, 0 warnings**
(eval overlap and copy guard included). `python -m anulm.data.licences check` gives **1552 rows, 0 problems**.
Checked together with the other subjects' files (`check_qa.py edtech/qa/class6/*.jsonl --no-eval`), there are no
errors either. The 122 warnings there are coverage notes for subjects other helpers are still writing.

## What it is

Original study questions and tutor answers for CBSE Class 6 English (NCERT *Poorvi*, 2024-25 onward), written by
us (Claude, for AnuLM) in our own words from the topic list in `edtech/syllabus/cbse_class6.json`. No book text
was read or used. Every row has `src` `anulm_written`, `class` 6 and `subject` `english`. The row format is in
`edtech/qa/QA_SPEC.md`.

Scope: all 97 English topics. That is the 16 book chapters (64 topics) and the 9 skill strands (chapters
101-109, 33 topics: nouns, pronouns, adjectives and adverbs, verbs and tenses, articles, prepositions and
conjunctions, sentences and punctuation, vocabulary, writing, reading). Every topic has 8 rows per language,
one of each kind:
- `concept` (difficulty 1)
- `mcq` (1)
- `fill` (1)
- `short` (2)
- `long` or `explain` (2)
- `misconception` (2)
- `real_life` (2), in Indian settings such as a haat, Sonepur Mela, a pressure cooker, kho-kho, Makar Sankranti or litti chokha
- `hots` (3)

How the lessons are handled:
- The book lessons are discussed only at the level of the topic description: what the story or poem is about,
  its message and its characters' choices. Lines are never quoted or retold closely.
- Most rows move from the lesson to the skill it carries (vocabulary, adjectives, dialogue punctuation,
  instructions, rhyme and rhythm, sound words, report writing). They use our own short sentences,
  mini-stories, 2-4 line verses and unseen passages.
- Every reading row (chapter 109) carries its own tiny passage or poem, so it can be answered on its own.

Language and board:
- Hindi rows explain in Hindi (with the Hindi-medium term: संज्ञा, सर्वनाम, विशेषण, काल ...). The English words
  and sentences being taught stay in English. The Hindi rows were written separately, not translated line by
  line.
- `board` is `both` on the 53 topics that a Cambridge Lower Secondary Stage 7 English topic maps to
  (`cambridge_stage7.json`), and `cbse` on the other 44. `assemble.py` sets it from the map.

## Counts

| chapter | title | topics | hi | en | all |
|---|---|---|---|---|---|
| 1 | A Bottle of Dew | 4 | 32 | 32 | 64 |
| 2 | The Raven and the Fox | 4 | 32 | 32 | 64 |
| 3 | Rama to the Rescue | 4 | 32 | 32 | 64 |
| 4 | The Unlikely Best Friends | 4 | 32 | 32 | 64 |
| 5 | A Friend's Prayer | 4 | 32 | 32 | 64 |
| 6 | The Chair | 4 | 32 | 32 | 64 |
| 7 | Neem Baba | 4 | 32 | 32 | 64 |
| 8 | What a Bird Thought | 4 | 32 | 32 | 64 |
| 9 | Spices that Heal Us | 4 | 32 | 32 | 64 |
| 10 | Change of Heart | 4 | 32 | 32 | 64 |
| 11 | The Winner | 4 | 32 | 32 | 64 |
| 12 | Yoga - A Way of Life | 4 | 32 | 32 | 64 |
| 13 | Hamara Bharat - Incredible India! | 4 | 32 | 32 | 64 |
| 14 | The Kites | 4 | 32 | 32 | 64 |
| 15 | Ila Sachani | 4 | 32 | 32 | 64 |
| 16 | National War Memorial | 4 | 32 | 32 | 64 |
| 101 | Grammar: Nouns | 4 | 32 | 32 | 64 |
| 102 | Grammar: Pronouns | 3 | 24 | 24 | 48 |
| 103 | Grammar: Adjectives and Adverbs | 3 | 24 | 24 | 48 |
| 104 | Grammar: Verbs and Tenses | 5 | 40 | 40 | 80 |
| 105 | Grammar: Articles, Prepositions, Conjunctions | 3 | 24 | 24 | 48 |
| 106 | Grammar: Sentences and Punctuation | 4 | 32 | 32 | 64 |
| 107 | Vocabulary | 4 | 32 | 32 | 64 |
| 108 | Writing Skills | 4 | 32 | 32 | 64 |
| 109 | Reading Skills | 3 | 24 | 24 | 48 |
| | **total** | **97** | **776** | **776** | **1552** |

```
kind              hi    en   all        difficulty        hi    en   all
concept           97    97   194        1                290   290   580
explain           66    63   129        2                389   389   778
fill              97    97   194        3                 97    97   194
hots              97    97   194
long              31    34    65        board             hi    en   all
mcq               97    97   194        both             424   424   848
misconception     97    97   194        cbse             352   352   704
real_life         97    97   194
short             97    97   194
```

The MCQ key is spread over the options: 61 rows have it first, 67 second and 66 third. `assemble.py` places it
from a hash of the row id, because the writers listed it first.

## What was checked

1. **Format, by the checker.** It checks:
   - schema, ids and topic and chapter ids against the syllabus map
   - the board allowed for each topic
   - the language share: every hi row is at least 15% Devanagari and the en rows have none
   - length limits and `fill` blanks (exactly one `____`)
   - MCQ options are distinct, and the answer starts with exactly one of them
   - no `a = b` arithmetic slips
2. **Duplicates.** There are no exact or near duplicate questions (similarity at least 0.9) in a language. The
   first full assembly found about a dozen "What does X mean? Use it in a sentence" questions that were too alike
   across chapters. Each was rewritten around its own situation.
3. **Eval sets.** No question is in any eval or test set. No question or answer shares an 8-word run with 38,526
   strings from 47 files: the `data/omni` test/eval sets, `experiments/reasoning/reasoning_set.jsonl`,
   `data/edtech/eval_private/`, `mobile/eval/` and `golden/`. The private-eval hash check in `anulm.data.licences`
   passes too.
4. **Copy guard.** No 12-word run is shared with any text under `data/edtech/open/` (7,646 files; 20 non-CC).
5. **Teacher read-back.** A random 10% (156 rows, seed 616, every chapter) was read in full. Each was checked
   for:
   - grammar correctness
   - facts
   - whether the MCQ has exactly one right option
   - whether the misconception is a real child's mistake and is fixed kindly
   - whether the Hindi reads like a Hindi-medium classroom

   Each writer had also re-read their own chapters once before the read-back. Those reads covered all 1552 rows,
   and every chapter was checked after it was written.

## Fixes made during review

- **MCQ giveaways.**
  - In every book chapter (1-16) and chapters 105-109, the right option was always listed first. `assemble.py`
    now moves the key to a fixed position chosen from the row id. No answer refers to an option's position,
    only to "the other two".
  - A script listed MCQs whose right option was much longer than the others (31 rows). In 29 of them the wrong
    options were lengthened so all three look alike, and the answers that quote a wrong option were updated.
    Two were left alone, because the right option is naturally the longest: a predicate ("reads a story every
    day") and the closing line of a short talk ("That day I learned never to give up.").
- **Wording.**
  - The rule "apostrophe s only with nouns" (`eng6_hi_102_02_06`) was softened, since "someone's" also exists.
  - A kabaddi honesty story with the logic backwards was fixed.
  - "under" was wrongly called an adverb of place in a fill row; that row now gives options.
  - A price comparison mixed per-dozen and per-kilo prices; it was rewritten.
  - "cousin brother" became standard English.
  - The rhyme "lane / again" became "lane / rain".
- **Facts kept safe.**
  - A visit report no longer claims what a real museum's galleries hold.
  - A date no longer has a weekday, which could be wrong in some years.
  - Spice and neem health uses are stated as home traditions used in small amounts, "see a doctor" when ill. No
    cure claims.

## Ten samples

1. `eng6_en_01_02_05` (explain, 2)
   - Q: Explain the difference between 'hard work' and 'patience' with one example of each.
   - A: Hard work is the effort you put in, and patience is how calmly you wait and keep going until the result comes. Hard work: Imran practises writing ten new English words every evening. Patience: he keeps doing it for months, even when his marks do not rise in the first test. You need both to succeed.
2. `eng6_hi_02_02_05` (long, 2)
   - Q: सच्ची तारीफ़ और चापलूसी में अंतर कैसे पहचानें? चार-पाँच वाक्यों में लिखिए।
   - A: सच्ची तारीफ़ सच्ची और सीधी होती है, जैसे 'तुम्हारी लिखावट साफ़ है।' वह हमें आगे बढ़ने का हौसला देती है। चापलूसी अक्सर बहुत बढ़ा-चढ़ाकर की जाती है, जैसे 'तुम दुनिया के सबसे होशियार हो।' उसके तुरंत बाद अक्सर कोई माँग आती है। इसलिए देखिए कि तारीफ़ करने वाला बदले में क्या चाहता है। अगर माँग जुड़ी है, तो सावधान हो जाइए।
3. `eng6_en_06_04_06` (misconception, 2)
   - Q: Kunal wrote: "Where are you going". asked Lata. What mistakes did he make?
   - A: The question mark is missing, and the full stop is in the wrong place. A question needs a question mark inside the quotation marks, and no full stop after it. Correct: "Where are you going?" asked Lata.
4. `eng6_hi_07_01_06` (misconception, 2)
   - Q: अमन कहता है, 'Neem Baba में पेड़ बोलता है, इसका मतलब असल में भी पेड़ बोलते हैं।' क्या यह सही है?
   - A: नहीं। पेड़ इंसानों की तरह बोलते नहीं हैं। लेखक ने पेड़ को बोलता हुआ दिखाया ताकि हम उसकी बात ध्यान से सुनें। इसे personification कहते हैं। पर पाठ की बातें, जैसे छाया और पत्तों के उपयोग, सच्ची हैं।
5. `eng6_en_12_04_08` (hots, 3)
   - Q: Instructions for a yoga pose say only: 'Bend.' What important information is missing? Rewrite it as a better instruction.
   - A: It does not say what to bend, which way, how far or how to breathe, and it gives no safety warning. A better version: 'Stand straight with your feet together. Breathe in and raise your arms. Breathe out and bend forward slowly from the waist. Go only as far as is comfortable.' Good instructions answer what, how and how much.
6. `eng6_hi_101_03_06` (misconception, 2)
   - Q: रीना ने लिखा: 'I bought new furnitures for my room.' इसमें क्या ग़लती है?
   - A: 'Furniture' uncountable noun है, इसलिए इसमें -s नहीं लगता। सही वाक्य: I bought new furniture for my room. अगर गिनना हो तो कहिए: I bought two pieces of furniture.
7. `eng6_en_104_04_06` (misconception, 2)
   - Q: Arjun wrote: 'Did you went to the fair?' Correct it and explain.
   - A: In a question with 'did', the past is already shown by 'did', so the main verb goes back to its plain form. Correct: 'Did you go to the fair?' Using 'went' after 'did' shows the past twice, which is wrong.
8. `eng6_hi_105_03_02` (mcq, 1)
   - Q: सही conjunction चुनिए: Hurry up, ____ you will miss the train.
   - Options: and / or / because
   - A: or. यहाँ or का अर्थ है 'वरना'। जल्दी नहीं करोगे तो ट्रेन छूट जाएगी। and और because से यह अर्थ नहीं बनता।
9. `eng6_en_108_02_05` (long, 2)
   - Q: Write a notice for your school notice board about an inter-house quiz. You are Aditi, the quiz club secretary of Sunrise Public School, Gaya.
   - A: Sunrise Public School, Gaya. NOTICE. 12 August. Inter-House Quiz Competition. All students of classes 6 to 8 are informed that an inter-house quiz will be held on 20 August in the school hall from 10 a.m. to 12 noon. Each house will send a team of three students. ... Aditi, Secretary, Quiz Club.
10. `eng6_hi_109_01_06` (misconception, 2)
    - Q: पढ़िए: 'The fair will start on Monday and end on Friday.' प्रश्न: 'When will the fair end?' सोनू ने उत्तर लिखा 'Monday'। ग़लती कहाँ है?
    - A: सोनू ने पहली तारीख़ देखी और जल्दी में उत्तर लिख दिया। प्रश्न मेले के ख़त्म होने के बारे में है, और गद्यांश में 'end on Friday' लिखा है। सही उत्तर: The fair will end on Friday। प्रश्न का मुख्य शब्द (यहाँ end) गद्यांश में ढूँढना चाहिए।

## Doubts and known limits

- **Lesson details from memory.**
  - The NCERT book was not read, by design.
  - Chapters 3, 4, 5, 6, 10, 11 and 16 are marked `verify` in the syllabus. Their rows state no plot details:
    only the topic description, then the theme or skill through our own examples. If a real lesson differs from
    the syllabus description (for example, if The Chair is not about a misunderstanding), the .01 and .02 rows
    of that chapter need adjusting.
  - For chapters 1, 2 and 8, the outline used is: a lazy man who collects dew and learns that work is the
    magic; a fox flattering a raven for its food; a bird whose world grows from egg to nest to sky. These are
    well known, but they come from memory.
- **Key-word topics (.03)** use words that fit each chapter's theme (patience, harvest; flatter, cunning;
  companion, loyal; grind, sprinkle; posture; tribute ...). They are not the book's own glossary.
- **Chapter 16 facts** are kept to what is certain: New Delhi, near India Gate, names of soldiers who gave their
  lives after Independence. The opening year and the ring layout are left out. Ila Sachani is kept to "a woman
  from Gujarat who embroiders with her feet".
- **Soft usage points.** A teacher may want to look at a few:
  - "the taller of the two"
  - "the team are" (said to be possible, singular safer)
  - "most unique" (called awkward)
  - "late" as an adverb of time
  - "Has she a cycle?" (called old-fashioned)
  - "although ... but" (called wrong, as schools teach)
- **Checker behaviour, not a bug.** MCQ options that differ only in capital letters count as the same option,
  because options are compared case-folded. So a capital-letter MCQ cannot offer one sentence with and without
  capitals; those rows were worded another way.
- **Not written.** The two Cambridge-only English topics (`cam7.eng.s2` group discussion, `cam7.eng.s3` drama
  and role play) were out of this scope.
- **More rows.** 8 rows per topic per language is the low end of the spec's 8-12. More `real_life` and reading
  rows would help most next.
- **Writers.** The rows were written by one model in five parallel batches (chapters 1-6, 7-11, 12-16,
  101-104, 105-109) and then reviewed together. A second human reader (an English teacher) should read a
  sample before training.

Rebuild: the rows are hand-written in `edtech/qa/class6/src_english/chNNN.py`.
`python -X utf8 edtech/qa/class6/src_english/assemble.py` writes the JSONL. Then re-check with
`python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/english.jsonl --full`.
