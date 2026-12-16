# Review: class6_hindi demo pack

## Counts

- `chunks.jsonl`: 20 rows (10 `hi`, 10 `en`), one chunk per topic per language, 249-459 characters each.
- `questions.jsonl`: 16 questions (8 `hi`, 8 `en`), 2-4 key points each, `marks` = number of points.
- `demo.json`: samples, page scan (en: a page on संज्ञा; hi: the reading passage), copy check, voice.

## Topics (chapter_no = topic number; no NCERT chapter mapping)

1. वर्ण-विचार: स्वर और व्यंजन
2. संज्ञा और उसके भेद (व्यक्तिवाचक, जातिवाचक, भाववाचक)
3. सर्वनाम
4. विशेषण और विशेष्य
5. क्रिया और धातु
6. लिंग और वचन
7. विलोम और पर्यायवाची शब्द
8. मुहावरे (नौ दो ग्यारह होना, आँखों का तारा, हाथ बँटाना), each with our own sentence
9. अनौपचारिक पत्र (format: पता, दिनांक, संबोधन, अभिवादन, मुख्य बात, समापन, नाम)
10. अपठित गद्यांश "तालाब की सफ़ाई": an original 5-sentence passage

`hi` rows are in Hindi; `en` rows explain the same point in English with the Hindi examples kept in
Devanagari (the `en` passage chunk retells the Hindi passage in English with the key Hindi words).

## Copy-check demo

- `hi`: q6hin_hi_01 (संज्ञा, 4 points). The child defines संज्ञा and lists व्यक्तिवाचक and जातिवाचक but
  not भाववाचक. Expected: 3/4.
- `en`: q6hin_en_07 (informal letter, 3 points). The child writes the date, प्रिय मित्र and the name,
  but no closing words (तुम्हारा मित्र / आपका बेटा). Expected: 2/3.

## How it was checked

- Grammar facts are standard school-grammar facts (definitions, examples, idiom meanings), written
  fresh; every question's answer is in the chunk of the same topic, and every page-scan `ask` is
  answered by the page lines.
- Spelling was read through for matras, chandrabindu/anusvara (हँसना, बँटाना, आँखों, ऊँचा, नदियाँ,
  थैलियाँ, गाँव) and nukta (पढ़ना, लड़का, पेड़, पड़ी, साफ़, सफ़ाई). All text is stored NFC.
- Points were chosen so that look-alike words do not match by the one-letter fuzzy rule (for example
  लड़का/लड़की differ by one letter, so the gender question uses शेर/शेरनी and लेखक/लेखिका instead).
- `python -X utf8 edtech/packs/class6_check.py hindi`: 0 problems.

## Licence

All text is our own writing (`"src": "anulm_written"`). Nothing is copied, translated or paraphrased
from NCERT (Malhar), Bihar Board, UP Board or any other book or website. The passage, names (रानी,
सुमित, अमन, मीना, रीना, मुन्ना) and example sentences are invented. Idioms are common Hindi phrases.

## Unsure / notes

- संज्ञा: we teach three main kinds. Some grammars add समूहवाचक and द्रव्यवाचक (five kinds); the
  question asks for "तीन मुख्य भेद" to stay safe.
- The number of स्वर differs between books (11, 13 with अं अः, etc.), so the pack lists examples and
  never states a count.
- Nukta spellings साफ़/सफ़ाई are used in printed text; the points also accept साफ without nukta.
- Checker / PointCheck note: `norm()` keeps the danda "।" (U+0964 is inside the Devanagari range), so a
  word at the end of a Hindi sentence ("गया।", "है।") is not equal to the bare word. Point words were
  chosen to avoid this, but real children's Hindi answers will hit it; worth stripping । and ॥ in
  `norm()` and in PointCheck.kt.
- Two points are weak by nature: the idiom-sentence points (hi_07 "ग्यारह हो", en_06 "आँखों का
  तारा") only check that the idiom is used, not that the sentence is good.
