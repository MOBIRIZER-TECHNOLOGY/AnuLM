# Review: class6_english demo pack

## Counts

- `chunks.jsonl`: 20 rows, 10 topics, each once in English (`en`) and once in Hindi (`hi`), 296-419 characters each.
- `questions.jsonl`: 16 questions, 8 `en` and 8 `hi` (Hindi-language questions about English), 2-4 key points each, `marks` = number of points.
- `demo.json`: samples (all 16 ids), page scan per language, copy check per language, voice question per language.

## Topics (chapter_no)

1. Nouns: common and proper
2. Pronouns
3. Adjectives
4. Verbs and simple tenses (present, past, future)
5. Articles a, an, the
6. Prepositions of place
7. Opposites (antonyms) and synonyms
8. Capital letters, full stop, question mark
9. Writing a school notice
10. Reading: "The Red Kite", our own 5-sentence story (Asha's kite stuck in a mango tree, brother Mohan, bamboo stick, blue ribbon)

`hi` rows explain the same point in Hindi for a Hindi-medium child; English example sentences stay in English
(the checker's Devanagari rule is relaxed for this subject). The `hi` story row is a Hindi retelling of the
same story with the key English words in brackets.

## Demo

- Page scan, `en`: "Unit 5: Using a, an and the" (11 lines); asks why we say "an hour", and which article goes before a
  consonant sound. `hi`: "पाठ 6: जगह बताने वाले शब्द" (prepositions, 10 lines); asks the meaning of "under" and the
  difference between on and above.
- Copy check, `en` (q6eng_en_06, parts of a notice): the child writes heading, date, time and place but forgets the
  writer's name and post. Expected 3/4.
- Copy check, `hi` (q6eng_hi_02, pronoun): the child writes "noun की जगह" and the examples he, she, it, they in
  mixed Hindi and English but not why pronouns are used (to avoid repeating a noun). Expected 2/3.

## How it was checked

- Grammar facts are standard school grammar (a/an by sound: "an hour", "a uniform"; on = touching, above = not touching;
  regular past -ed and the irregular went, wrote). I re-read every example sentence for spelling and capitals.
- Each question is answered by a chunk on the same chapter; every answer_text contains all of its points (checked by
  the same matcher the app uses).
- The two copy checks were run through the checker's copy of PointCheck: exactly one point missing in each.
- `python -X utf8 edtech/packs/class6_check.py english`: 0 problems.

## Licence

Everything here (explanations, example sentences, the story "The Red Kite", questions, page-scan text) is our own
writing, `"src": "anulm_written"`. Nothing was copied, translated or paraphrased from the NCERT "Poorvi" book or any
other book or website; only topic names follow the CBSE Class 6 syllabus.

## Unsure

- The key-point matcher is word based, so punctuation itself cannot be marked; the punctuation question asks about
  where capitals and question marks go instead of asking the child to punctuate a sentence.
- The matcher allows one-letter differences for words of 5+ letters, so "write" and "wrote" match each other. The
  tense questions use "plant/planted" and "cook/cooked" to avoid that, but a child's wrong verb form could still be
  accepted in other questions.
- Short points such as "it", "in" and "she" match any occurrence of the word, so a child gets those points even if
  the word is used in the wrong place.
- The Hindi chapter name for prepositions ("संबंध बताने वाले शब्द") is our own wording; Hindi grammar books call them
  संबंधबोधक, which is in the keys.

## Learn steps

- `learn.jsonl`: 82 steps, 41 `en` and 41 `hi`, covering all 10 chapters in both languages: 4 steps per chapter,
  5 for chapter 10 (the story, with a last step that finds the verb in a story sentence). Per language: 24 `mcq`,
  13 `blank`, 4 `short`. Each step's `chunk` is that chapter's chunk in the same language.
- Steps go easy to harder: recognise the word class first, then use it in a sentence (fill the pronoun, article,
  tense or preposition), then choose the correct sentence or rewrite one (e.g. "They missed the bus", two adjectives
  in one sentence, simple future, "This box is light").
- `hi` rows explain in Hindi for a Hindi-medium child; example sentences, the blanks and the answer words stay
  English (accept groups also take Hindi words where the answer is a concept: तारीख, नाम/पद, पूर्ण विराम, रिबन, आम).
- Teacher read-through: every answer re-checked as correct English (a new bag, an orange, an hour, the moon, went,
  painted, between, above vs on); wrong options are plausible (glad/joyful next to sad, "on" next to "above",
  "a orange") but only one is right; hints nudge without naming the answer. Fixed during review: the a/an mcq
  first used two accept groups, which let wrong options pass (the checker flattens groups for options), so it now
  uses one phrase "an orange"; three "find the word in this sentence" items were short answers, where a child who
  types the sentence back would pass, so they became mcq or a blank; the story hint no longer adds a detail the
  story does not have.
- Example names and sentences are new (Kabir, Gaya, Priya, Ramu's goats, the tea is too hot); nothing from NCERT.
- `class6_check.py english`: 0 problems.

Unsure: in the mcq items that quote a sentence ("Ramu has three goats", "yesterday i saw a rainbow") the right word
is in the quoted sentence, so a child who types or says the whole sentence instead of tapping an option would pass;
the app should match typed mcq answers against the options first. The capital-letter mcqs show the wrong form
("i", "may") as options because the matcher ignores case, so the explain line gives the capitalised form.
