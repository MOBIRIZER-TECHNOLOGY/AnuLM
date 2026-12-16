# Review: Class 6 Hindi Q&A (`edtech/qa/class6/hindi.jsonl`)

What ran: `check_qa.py edtech/qa/class6/hindi.jsonl --full` gives **1264 rows, 0 errors, 0 warnings**
(eval overlap against 38,526 strings from 47 files, and the copy guard over `data/edtech/open/`, included; about 41 s).
`python -m anulm.data.licences check` gives **1264 rows, 0 problems**. All six Class 6 files checked together
(`check_qa.py edtech/qa/class6/*.jsonl --no-eval`, 4944 rows): 0 errors, and no warning names a Hindi row.

## What it is

Original study questions and tutor answers for CBSE Class 6 Hindi (NCERT *Malhar*, 2024-25), written by us
(Claude, for AnuLM) in our own words from the topic list in `edtech/syllabus/cbse_class6.json`. No book text
was read or used. Every row has `src` `anulm_written`, `subject` `hindi` and `board` `cbse` (no Cambridge Stage 7
topic maps to Hindi). Built by `edtech/qa/class6/src_hindi/assemble.py` from the hand-written `chNNN.py` files
next to it (`python -X utf8 edtech/qa/class6/src_hindi/assemble.py`).

All 79 topics (13 Malhar chapters with 4 topics each, and 10 skill strands, chapters 101-110, with 27 topics)
have 8 rows per topic per language, one of each kind:
`concept`, `mcq`, `fill`, `short` (in 108.01 a `worked` sentence-correction row with `steps` instead), `long`,
`misconception`, `real_life`, `hots`. Every topic has difficulties 1, 2 and 3 in both languages.

- `hi` rows: question and answer in natural Hindi (Devanagari), Hindi-medium grammar terms (संज्ञा, विशेषण,
  अनुस्वार, तत्सम).
- `en` rows: for an English-medium child; the explanation is in English and every Hindi example stays in
  Devanagari (e.g. "जलज means lotus, जलद means cloud").
- Hindi and English rows of one topic were written separately, not translated line by line.

How the Malhar lessons are handled (licence): a lesson is never quoted beyond a 3-4 word phrase (lesson titles
apart) and never retold closely. Rows ask about the theme and message, the author, the kind of writing, and
words, and they practise the topic's skill (शब्द-भंडार, व्याकरण, लेखन, बोलना) with our own sentences,
mini-stories, short poems and two dohas of our own (checked for the 13 + 11 मात्रा pattern). Rahim's and
Surdas's verses are discussed by idea only, and no row claims which verses or words are in the book. The
unseen passages and poems in chapter 110, and all letters, notices and dialogues in 109, are our own.

## Counts

| chapter | title | topics | hi | en | all |
|---|---|---|---|---|---|
| 1 | मातृभूमि | 4 | 32 | 32 | 64 |
| 2 | गोल | 4 | 32 | 32 | 64 |
| 3 | पहली बूँद | 4 | 32 | 32 | 64 |
| 4 | हार की जीत | 4 | 32 | 32 | 64 |
| 5 | रहीम के दोहे | 4 | 32 | 32 | 64 |
| 6 | मेरी माँ (syllabus: verify) | 4 | 32 | 32 | 64 |
| 7 | जलाते चलो | 4 | 32 | 32 | 64 |
| 8 | सत्रिया और बिहू नृत्य | 4 | 32 | 32 | 64 |
| 9 | मैया मैं नहिं माखन खायो | 4 | 32 | 32 | 64 |
| 10 | परीक्षा | 4 | 32 | 32 | 64 |
| 11 | चेतक की वीरता | 4 | 32 | 32 | 64 |
| 12 | हिंद महासागर में छोटा-सा हिंदुस्तान | 4 | 32 | 32 | 64 |
| 13 | पेड़ की बात | 4 | 32 | 32 | 64 |
| 101 | वर्ण-विचार और वर्तनी | 3 | 24 | 24 | 48 |
| 102 | संज्ञा | 3 | 24 | 24 | 48 |
| 103 | सर्वनाम | 2 | 16 | 16 | 32 |
| 104 | विशेषण | 2 | 16 | 16 | 32 |
| 105 | क्रिया और काल | 3 | 24 | 24 | 48 |
| 106 | शब्द भंडार | 4 | 32 | 32 | 64 |
| 107 | मुहावरे और लोकोक्तियाँ | 3 | 24 | 24 | 48 |
| 108 | वाक्य और विराम चिह्न | 2 | 16 | 16 | 32 |
| 109 | लेखन | 3 | 24 | 24 | 48 |
| 110 | अपठित गद्यांश और पद्यांश | 2 | 16 | 16 | 32 |
| | **total** | **79** | **632** | **632** | **1264** |

- Kinds: 158 each of `concept`, `mcq`, `fill`, `long`, `misconception`, `real_life`, `hots`; 156 `short`
  and 2 `worked`.
- Difficulty: 513 rows at 1, 547 at 2, 204 at 3 (per language: hi 257/273/102, en 256/274/102).
- Board: all 1264 rows `cbse`.

## 10 sample rows

```jsonl
{"id": "hin6_hi_02_01_08", "subject": "hindi", "class": 6, "chapter_no": 2, "topic_id": "hin.02.01", "lang": "hi", "kind": "hots", "difficulty": 3, "board": "cbse", "question": "ध्यानचंद ने चोट का बदला झगड़े से नहीं, गोल करके लिया। क्या यह तरीका आज के स्कूल के खेलों में भी सही है? उदाहरण सहित समझाइए।", "answer": "हाँ, यह तरीका आज भी पूरी तरह सही है। मान लीजिए स्कूल के कबड्डी मैच में कोई खिलाड़ी जानबूझकर धक्का दे दे। अगर हम झगड़ा करें तो हमारी टीम का नुकसान होगा, शायद हमें बाहर भी कर दिया जाए। पर अगर हम शांत रहकर और अच्छा खेलें, तो अंक भी मिलेंगे और सम्मान भी। अच्छा खेल ही सबसे अच्छा जवाब है; गलत बर्ताव की शिकायत रेफ़री या शिक्षक से करनी चाहिए। यही खेल भावना है।", "src": "anulm_written"}
{"id": "hin6_en_03_04_02", "subject": "hindi", "class": 6, "chapter_no": 3, "topic_id": "hin.03.04", "lang": "en", "kind": "mcq", "difficulty": 1, "board": "cbse", "question": "Which of these is a synonym (पर्यायवाची) of 'बादल' (cloud)?", "answer": "जलद. It means 'water-giver', that is, a cloud. जलज means lotus (born in water), and दामिनी means lightning, so they are wrong.", "options": ["जलज", "जलद", "दामिनी"], "src": "anulm_written"}
{"id": "hin6_hi_04_04_05", "subject": "hindi", "class": 6, "chapter_no": 4, "topic_id": "hin.04.04", "lang": "hi", "kind": "long", "difficulty": 3, "board": "cbse", "question": "खड्गसिंह कहानी की शुरुआत में कैसा था और अंत तक उसमें क्या बदलाव आया? उसके बदलाव का कारण भी लिखिए।", "answer": "कहानी की शुरुआत में खड्गसिंह एक डरावना डाकू था, जिसके नाम से लोग काँपते थे। उसे जो चीज़ पसंद आती, वह उसे किसी भी तरह पा लेना चाहता था, इसलिए उसने छल से घोड़ा ले लिया। पर बाबा भारती ने न उसे कोसा, न बदला माँगा; बस लोगों के भरोसे की चिंता जताई। यह बात उसके मन में बार-बार गूँजती रही। उसे लगा कि इतने बड़े दिल वाले इंसान को धोखा देना बहुत बड़ा पाप है। अंत में उसने चुपचाप घोड़ा लौटा दिया। इस तरह एक कठोर डाकू के भीतर इंसानियत जाग गई।", "src": "anulm_written"}
{"id": "hin6_en_05_01_08", "subject": "hindi", "class": 6, "chapter_no": 5, "topic_id": "hin.05.01", "lang": "en", "kind": "hots", "difficulty": 3, "board": "cbse", "question": "Rahim says we should not throw away a small thing just because we have a big one, since each has its own use. Give a new example of this idea from your own life.", "answer": "My example: at home we have a big spade and a small needle. The spade digs the garden, but when a button falls off a shirt, the spade is useless; only the needle can help. In the same way, in a cricket team the big hitter matters, but so does the player who saves runs in the field. Everyone and everything has its own worth, so we should never look down on something because it is small.", "src": "anulm_written"}
{"id": "hin6_hi_07_02_08", "subject": "hindi", "class": 6, "chapter_no": 7, "topic_id": "hin.07.02", "lang": "hi", "kind": "hots", "difficulty": 3, "board": "cbse", "question": "'एक दीप से दूसरा दीप जलाने पर पहले दीप की रोशनी कम नहीं होती।' इस बात को ज्ञान बाँटने से जोड़कर समझाइए।", "answer": "जब हम एक जलते दीप से दूसरा दीप जलाते हैं, तो पहले दीप की लौ वैसी ही रहती है और रोशनी दोगुनी हो जाती है। ज्ञान भी ऐसा ही है। जब मैं अपने दोस्त को कोई बात सिखाता हूँ, तो मेरा ज्ञान घटता नहीं, बल्कि समझाते-समझाते और पक्का हो जाता है। साथ ही दोस्त भी सीख जाता है। इसलिए ज्ञान बाँटने से बढ़ता है, और यही 'जलाते चलो' का भाव है।", "src": "anulm_written"}
{"id": "hin6_hi_09_04_05", "subject": "hindi", "class": 6, "chapter_no": 9, "topic_id": "hin.09.04", "lang": "hi", "kind": "long", "difficulty": 2, "board": "cbse", "question": "ब्रजभाषा के इन वाक्यों को मानक हिंदी में बदलिए और बताइए कि आपने क्या-क्या बदला: 'मैं नहिं जात', 'भोर भयो', 'मोहि कहत'।", "answer": "ब्रजभाषा से मानक हिंदी में बदलते समय क्रिया के रूप और कुछ शब्द बदलते हैं। 'मैं नहिं जात' बन जाता है 'मैं नहीं जाता'; यहाँ 'नहिं' का 'नहीं' और 'जात' का 'जाता' हुआ। 'भोर भयो' बन जाता है 'सुबह हुई'; 'भोर' का 'सुबह' और 'भयो' का 'हुआ' (सुबह स्त्रीलिंग है, इसलिए 'हुई')। 'मोहि कहत' बन जाता है 'मुझे कहता'; 'मोहि' का 'मुझे' और 'कहत' का 'कहता'। ध्यान दीजिए कि ब्रज में कई क्रियाएँ 'त' पर खत्म होती हैं, जो मानक हिंदी में 'ता' बन जाती हैं।", "src": "anulm_written"}
{"id": "hin6_hi_102_03_06", "subject": "hindi", "class": 6, "chapter_no": 102, "topic_id": "hin.102.03", "lang": "hi", "kind": "misconception", "difficulty": 2, "board": "cbse", "question": "सोहन ने लिखा: 'मेरे पिताजी बाज़ार गया है।' शिक्षक ने इसे गलत क्यों बताया?", "answer": "हिंदी में बड़ों के लिए आदर दिखाने को एक व्यक्ति के लिए भी बहुवचन क्रिया का प्रयोग होता है। इसे आदरार्थक बहुवचन कहते हैं। इसलिए 'पिताजी गया है' नहीं, बल्कि 'पिताजी गए हैं' लिखेंगे। सही वाक्य है: मेरे पिताजी बाज़ार गए हैं।", "src": "anulm_written"}
{"id": "hin6_en_106_02_06", "subject": "hindi", "class": 6, "chapter_no": 106, "topic_id": "hin.106.02", "lang": "en", "kind": "misconception", "difficulty": 3, "board": "cbse", "question": "A student added 'इक' to 'समाज' and wrote 'समाजिक'. What is the correct word, and why?", "answer": "The correct word is सामाजिक. When the suffix 'इक' is added, the first vowel of the base word usually becomes longer: अ becomes आ. So समाज becomes सामाजिक, धर्म becomes धार्मिक and दिन becomes दैनिक (here इ becomes ऐ). Just sticking 'इक' on the end is not enough.", "src": "anulm_written"}
{"id": "hin6_hi_108_01_04", "subject": "hindi", "class": 6, "chapter_no": 108, "topic_id": "hin.108.01", "lang": "hi", "kind": "worked", "difficulty": 2, "board": "cbse", "question": "इस वाक्य को शुद्ध कीजिए और हर कदम समझाइए: 'मैंने रोटी खाया।'", "answer": "'ने' वाले भूतकाल के वाक्य में क्रिया कर्ता के अनुसार नहीं, कर्म के अनुसार बदलती है। यहाँ कर्म 'रोटी' है, जो स्त्रीलिंग एकवचन है। इसलिए क्रिया 'खाया' नहीं, 'खाई' होगी। शुद्ध वाक्य: मैंने रोटी खाई।", "steps": ["कर्ता: मैंने ('ने' लगा है)", "कर्म: रोटी (स्त्रीलिंग, एकवचन)", "क्रिया कर्म के अनुसार: खाई", "शुद्ध वाक्य: मैंने रोटी खाई।"], "src": "anulm_written"}
{"id": "hin6_en_110_01_02", "subject": "hindi", "class": 6, "chapter_no": 110, "topic_id": "hin.110.01", "lang": "en", "kind": "mcq", "difficulty": 1, "board": "cbse", "question": "Read the Hindi passage: 'हमारे विद्यालय में एक छोटा बगीचा है। उसमें गेंदे और गुलाब के फूल लगे हैं। हर शुक्रवार बच्चे पौधों को पानी देते हैं।' Question: On which day do the children water the plants?", "answer": "शुक्रवार (Friday). The third sentence says 'हर शुक्रवार बच्चे पौधों को पानी देते हैं'. Monday and Sunday are not mentioned at all, so they cannot be right.", "options": ["सोमवार (Monday)", "शुक्रवार (Friday)", "रविवार (Sunday)"], "src": "anulm_written"}
```

## What was checked

1. **Format, by the checker.** Schema, ids (`hin6_<lang>_<ch>_<topic>_<n>`, 3-digit chapter for 101+), topic
   ids against the syllabus, Devanagari share (hi rows at least 60%), lengths, one `____` per `fill`, MCQ options
   distinct and the answer starting with exactly one option, coverage with `--full`.
2. **Duplicates.** No exact or near duplicates (similarity at least 0.9) inside the file or against the other
   Class 6 subjects. While writing, some short word-meaning questions ("What does the Hindi word X mean?")
   were near duplicates across chapters; they were reworded with lesson context.
3. **Eval sets and copying.** No question is in any eval/test set and no 8-word run is shared with them; the
   private-eval hashes passed. No 12-word run is shared with any text under `data/edtech/open/` (CC or not).
   One Hindi leave-letter subject line first hit an 8-word run in an eval set and was reworded; the plain
   vowel list (अ आ इ ई ... औ) in two 101.01 rows matched CC text word for word and was split up.
4. **By hand, like a teacher.** A random 10% (127 rows, seed 616) was read in full: facts, the Hindi (मात्रा,
   नुक्ता, अनुस्वार/चंद्रबिंदु), whether the answer teaches before it answers, kindness of the misconception
   rows, and that no MCQ gives its key away (options of similar length; several were rebalanced while
   writing). Every chapter's writer also re-read all of its rows once. A search for common misspellings
   (अंधेरा, उपर, आशिर्वाद, सप्ताहिक, उज्वल, ...) found them only in rows that teach the correction, plus
   two real slips.
5. **Quotes.** Every quoted Devanagari phrase of 5+ words in chapters 1-13 was listed and checked: all are
   lesson titles or our own sentences, poems and dohas.

## What was fixed in review

- अंधेरा → अँधेरा (2 rows; the chapter 7 writer had already fixed the same slip there, with भाँगड़ा,
  शृंगार, महत्त्वपूर्ण).
- Urdu-origin words (10.04 en): "come from Urdu, through Persian and Arabic" → "came into Hindi-Urdu from
  Persian and Arabic".
- मेरी माँ (verify chapter): two rows that claimed what Bismil says or which word he uses were softened to
  general statements.
- Earlier, while writing: a garbled synonym sentence (1.03), gender slip (धार वाला हथियार), nukta in
  क़ीमत/ग़रीब/क़ाबिल, and words spelled with or without nukta in different books (खुशबू/खुश) were
  kept out of spelling-teaching rows.

## Doubts (worth a teacher's look)

- **Chapter 6 मेरी माँ** is marked `verify` in the syllabus. Rows stay general (Bismil's mother encouraged his
  learning, gave him values and courage, stood by him); no scene from the lesson is described.
- **Story details from memory, not the book:** हार की जीत (Baba Bharti's temple outside the village, people
  fearing the bandit's name); परीक्षा (the young man helped though he was hurt; no names used); गोल (the
  stick-on-the-head incident answered with goals). All are told briefly in our words.
- **Facts used:** Dhyan Chand's three Olympic golds (1928, 1932, 1936; captain 1936), army at about 16,
  29 August National Sports Day; India has no officially declared national game; Sattriya begun by
  Sankardev, classical status 2000; Haldighati 1576; Mauritius workers from about 1834, many from Bihar/UP,
  Bhojpuri spoken, capital Port Louis; Bose's crescograph. All are standard, but none was checked against a
  second source here.
- **Grammar choices some books treat differently:** "नर कोयल गा रही है" (verb follows grammatical gender);
  पढ़ना/खाना with hidden object called सकर्मक; वर्षा-बरसात, नृत्य-नाच, कृषक-किसान as तत्सम-तद्भव pairs;
  11 स्वर in the school count with अं, अः as अयोगवाह.
- Letters, notices and dialogues in 109 keep line breaks (`\n`) inside the answer to show layout; the checker
  accepts them.
