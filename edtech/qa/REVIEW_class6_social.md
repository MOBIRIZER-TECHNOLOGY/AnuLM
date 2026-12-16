# Review: Class 6 Social Science Q&A (`edtech/qa/class6/social.jsonl`)

What ran: `check_qa.py edtech/qa/class6/social.jsonl --full` gives **960 rows, 0 errors, 0 warnings**
(eval overlap against 38,526 strings from 47 files and the copy guard over `data/edtech/open` included;
about 1 minute). `check_qa.py edtech/qa/class6/*.jsonl` (all subjects together, for cross-file duplicates)
gives **5,888 rows, 0 errors, 0 warnings**. `python -m anulm.data.licences check` gives **960 rows, 0 problems**.

## What it is

Original study questions and tutor answers for CBSE Class 6 social science (NCERT *Exploring Society: India
and Beyond*, 2024-25), written by us (Claude, for AnuLM) in our own words from the topic list in
`edtech/syllabus/cbse_class6.json`. No book, guide or website text was read or used. Every row has `src`
`anulm_written`, `class` 6, `subject` `social` and `board` `cbse` (Cambridge Stage 7 has no social science
framework, so no Cambridge topic maps to these). The row format is in `edtech/qa/QA_SPEC.md`.

All 60 topics in the 14 chapters have 8 rows per topic per language, one of each kind:
- `concept` (difficulty 1)
- `mcq` (1-2), 3 or 4 options, shuffled per row
- `fill` (1)
- `short` (1-2)
- `long` (2), 4-8 sentences
- `misconception` (2): a child's wrong idea, why it is wrong, the right idea
- `real_life` (2), mostly set in Bihar: Patna, Gaya, Vaishali, Nalanda, Darbhanga, Saharsa, Bhagalpur,
  Muzaffarpur; Kosi floods, Chhath ghats, makhana, Shahi litchi, Bhagalpur silk, mukhiya, ward member,
  ward parshad, holding tax
- `hots` (3): weigh two sides, design a symbol, plan a ward, judge a rule

Hindi rows were written separately, not translated line by line; many use different questions, names and
places from the English row of the same kind.

Local government uses Bihar's own terms and facts: gram sabha = all adult voters; gram panchayat headed by the
**mukhiya** (directly elected), ward members, up-mukhiya, panchayat secretary; the **sarpanch heads the gram
kachahari** (village court) in Bihar, so rows say so instead of equating sarpanch and mukhiya; panchayat samiti
(pramukh) and zila parishad (adhyaksh); 50 % of panchayat seats reserved for women since 2006; 73rd
Amendment (1992, in force 1993); nagar nigam / nagar parishad / nagar panchayat; ward parshad, mayor (directly
elected since the 2022 town polls), municipal commissioner; holding tax.

## Counts

| chapter | title | topics | hi | en | all |
|---|---|---|---|---|---|
| 1 | Locating Places on the Earth | 5 | 40 | 40 | 80 |
| 2 | Oceans and Continents | 4 | 32 | 32 | 64 |
| 3 | Landforms and Life | 5 | 40 | 40 | 80 |
| 4 | Timeline and Sources of History | 5 | 40 | 40 | 80 |
| 5 | India, That Is Bharat (verify) | 4 | 32 | 32 | 64 |
| 6 | The Beginnings of Indian Civilisation | 5 | 40 | 40 | 80 |
| 7 | India's Cultural Roots (verify) | 4 | 32 | 32 | 64 |
| 8 | Unity in Diversity | 4 | 32 | 32 | 64 |
| 9 | Family and Community | 4 | 32 | 32 | 64 |
| 10 | Grassroots Democracy 1: Governance | 4 | 32 | 32 | 64 |
| 11 | Grassroots Democracy 2: Rural Local Government | 4 | 32 | 32 | 64 |
| 12 | Grassroots Democracy 3: Urban Local Government | 4 | 32 | 32 | 64 |
| 13 | The Value of Work | 4 | 32 | 32 | 64 |
| 14 | Economic Activities Around Us | 4 | 32 | 32 | 64 |
| | **total** | **60** | **480** | **480** | **960** |

- Kinds: 120 rows of each of the 8 kinds (60 hi + 60 en).
- Difficulty: 323 rows at 1 (hi 167, en 156), 515 at 2 (hi 252, en 263), 122 at 3 (61 + 61).
  Every topic has all three difficulties in both languages.
- Board: all 960 rows are `cbse`.
- 11 rows carry calculator steps `<<...>>` (map scale, latitude differences, time zones, years); all recomputed
  by the checker.
- MCQ key position after the per-row shuffle: 32 first, 39 second, 40 third, 9 fourth (of 120).

## Ten samples

1. `sst6_en_01_05_08` (hots, 3)
   - Q: Two villages lie 2 degrees of longitude apart, one east of the other. By how many minutes does the sun rise earlier in the eastern village, and why?
   - A: The Earth turns 15 degrees in 60 minutes, so 1 degree takes <<60 ÷ 15=4>> minutes. For 2 degrees the difference is <<2 × 4=8>> minutes. The Earth spins from west to east, so the eastern village turns towards the sun first, and its sunrise comes about 8 minutes earlier.
2. `sst6_hi_03_05_08` (hots, 3)
   - Q: नदियों के किनारे ऊँचे तटबंध (embankment) बनाने से कुछ गाँव बाढ़ से बच जाते हैं, फिर भी कुछ विशेषज्ञ इन्हें पूरा हल नहीं मानते। आपके विचार से क्यों?
   - A: तटबंध नदी को एक रास्ते में बाँधकर आसपास के गाँवों को सामान्य बाढ़ से बचाते हैं। पर नदी जो गाद लाती है, वह तटबंधों के बीच ही जमने लगती है, जिससे नदी की तली ऊँची होती जाती है। अगर कभी तटबंध टूट जाए तो पानी अचानक और बहुत तेज़ी से गाँवों में घुसता है ... इसलिए तटबंध के साथ पेड़ लगाना, तालाब बचाना, चेतावनी व्यवस्था और सुरक्षित घर बनाना भी ज़रूरी है।
3. `sst6_en_04_01_08` (hots, 3)
   - Q: There is no year 0 in the calendar: 1 BCE is followed directly by 1 CE. How many years passed from 1 January of 5 BCE to 1 January of 5 CE?
   - A: Count the years one by one: 5 BCE, 4 BCE, 3 BCE, 2 BCE, 1 BCE, then 1 CE, 2 CE, 3 CE, 4 CE. That is 9 full years ... If you just add 5 and 5 to get 10, you count a year 0 that never existed.
4. `sst6_hi_05_03_01` (concept, 1)
   - Q: संविधान के अनुच्छेद 1 में हमारे देश के नाम के बारे में क्या कहा गया है?
   - A: संविधान का अनुच्छेद 1 कहता है कि इंडिया, अर्थात् भारत, राज्यों का संघ होगा। हिंदी पाठ में यह 'भारत, अर्थात् इंडिया' लिखा है। इसका अर्थ है कि हमारे देश के दो सरकारी नाम हैं, भारत और इंडिया, और यह कई राज्यों को मिलाकर बना एक संघ है।
5. `sst6_en_06_02_08` (hots, 3)
   - Q: Dholavira, in the dry Rann of Kutch, had large reservoirs cut into rock to store water. What does this tell you about the people and their problems?
   - A: It tells us water was scarce there, so people had to collect and store rain water and stream water carefully for the dry months. Cutting big reservoirs into rock needed planning, many workers and good engineering, so the city must have been well organised ...
6. `sst6_hi_07_03_06` (misconception, 2)
   - Q: प्रिंस सोचता है, 'अहिंसा का मतलब केवल किसी को न मारना है; किसी को बुरा-भला कहना हिंसा नहीं।' महावीर की शिक्षा के अनुसार यह ठीक है क्या?
   - A: महावीर के अनुसार अहिंसा केवल शरीर से चोट न पहुँचाना नहीं है। किसी को कठोर शब्द कहना, अपमान करना या मन में बुरा सोचना भी हिंसा का रूप है। इसलिए अहिंसा का अर्थ है विचार, वाणी और काम, तीनों से किसी को कष्ट न पहुँचाना।
7. `sst6_en_08_04_06` (misconception, 2)
   - Q: Aman thinks the national animal of India is the lion because of the lions on the national emblem. Correct him.
   - A: The national animal of India is the tiger. The lions on the national emblem come from Ashoka's Lion Capital at Sarnath, a famous ancient sculpture, so they are part of the emblem, not the choice of national animal ...
8. `sst6_hi_11_02_03` (fill, 1)
   - Q: बिहार में ग्राम पंचायत के प्रमुख को ____ कहते हैं, जिसे पंचायत के सब मतदाता सीधे चुनते हैं।
   - A: मुखिया। कई दूसरे राज्यों में इसी पद को सरपंच या प्रधान कहा जाता है।
9. `sst6_en_13_02_06` (misconception, 2)
   - Q: Vikas says his mother 'doesn't work' because she stays at home all day. How would you correct him?
   - A: His mother does a lot of work: cooking, cleaning, washing, managing the household budget, caring for children and elders, and often more. This is unpaid work, but it is real work that the family depends on every day ...
10. `sst6_hi_14_04_05` (long, 2)
   - Q: मिथिला के तालाब से दिल्ली की दुकान तक मखाने के एक पैकेट का सफ़र बताइए और हर कदम पर क्षेत्र का नाम लिखिए।
   - A: सबसे पहले दरभंगा या मधुबनी के तालाब से मखाने के बीज निकाले जाते हैं; यह प्राथमिक गतिविधि है। ... इकाई में मज़दूर बीज भूनते, फोड़ते, साफ़ करते, छाँटते और पैक करते हैं; यह द्वितीयक गतिविधि है। ... इस तरह एक पैकेट में तीनों क्षेत्र और बहुत से लोगों का काम जुड़ा है।

## What was checked

1. **Facts, against my own knowledge, while writing and again in review.** Dates use BCE/CE (Harappan mature
   phase about 2600-1900 BCE; Buddha and Mahavira "about 2,500 years ago"; no year 0). Geography numbers
   (71 % water, 15 degrees an hour, IST at 82.5 E = UTC+5:30, India about 8-37 N, Tropic of Cancer not through
   Bihar, Kangchenjunga third highest). Civics numbers (Lok Sabha seats from Bihar 40, Vidhan Sabha 243,
   voting age 18 since 1989, Constitution adopted 26 Nov 1949 and in force 26 Jan 1950, Article 1 wording in
   English and Hindi, 22 Eighth Schedule languages, Maithili added 2003). Sites (Dholavira UNESCO 2021,
   Lothal dock, Kalibangan ploughed field, Rakhigarhi in Hisar, Chirand in Saran, Vikramshila dolphin
   sanctuary near Bhagalpur). Anything I was not sure of was left out or worded with "about" / "many scholars".
2. **Neutral and respectful.** Religions (Vedic, Upanishadic, Buddhist, Jain, folk and tribal traditions,
   Eid, Christmas, Gurpurab, Chhath) are described, not ranked; contested points (the name Sarasvati, why
   the Harappan cities declined, the script) are given as scholars' views. Caste appears only to say the
   Constitution forbids discrimination and untouchability. Family rows push fair sharing of housework and equal
   chances for girls; every family form is respected. No real living people are named.
3. **Read back like a teacher.** A random 10 % (96 rows, seed 6) was read in full for facts, language,
   kindness and MCQ giveaways, plus a scripted MCQ check (key much longer than the other options, key position).
4. **Format and duplicates** by the checker: schema, ids, topic ids, Devanagari share (hi rows >= 60 %, en rows
   none), lengths, one `____` per fill, MCQ key = exactly one option, calculator steps, no exact or near
   duplicates within this file **and across all class6 files**.
5. **Eval sets and copy guard**: no question in any eval/test set, no 8-word run shared with them, no 12-word
   run shared with any text under `data/edtech/open/`.

## Fixes made

- `sst6_en_05_03_06` had the Hindi Article 1 wording in Devanagari inside an English row; it is now
  transliterated.
- `sst6_en_01_05_02`: options "5 hours" and "5 hours 30 minutes" both matched the key's start; distractor changed.
- A Hindi fill row called Kangchenjunga "India's highest peak", a claim I could not state safely;
  it now says, safely, that it is the world's third-highest peak, on the Sikkim-Nepal border.
- `sst6_hi_01_01_07` wrote the map scale as "1 सेमी = 2 किमी"; now in words.
- A Hindi hots row mentioned "this app"; removed.
- Coordinator's cross-file check: `sst6_en_08_01_04` (and its Hindi twin) asked why food differs by region, a
  near duplicate of science `sci6_en_03_01_01`. Both now ask why many Indians speak two or three languages.
- Full check: two near duplicates inside chapter 14 ("Which of these is a primary/tertiary activity?",
  "द्वितीयक/तृतीयक गतिविधियाँ किसे कहते हैं?") reworded; `sst6_en_02_04_01` shared a 12-word run with CC text
  (a stock phrase about Andaman/Lakshadweep) and was rewritten.
- Review: Makar Sankranti rows said the sun "begins its northward journey" and "days start getting longer"
  in mid-January; that is astronomically the December solstice. They now say the Indian calendar marks the sun
  entering Makara and the start of Uttarayan. "It is a good question" answering a statement reworded. An MCQ
  said "four jobs" but had three options.
- MCQ giveaways: in 16 rows the key was far longer than the distractors; distractors were lengthened (and one
  key shortened). The hand-written lists put the key second in 93 of 120 rows, so `assemble.py` now shuffles
  options with a fixed per-row seed.

## Doubts and limits

- Chapters 5 and 7 are marked "verify" in the syllabus (topics from memory). Rows keep to widely accepted
  facts, but their emphasis may differ from the book.
- Bihar specifics worth a second look by someone local: mayor directly elected since the 2022 town polls;
  holding tax as the common name; gram kachahari / sarpanch roles; "Har Ghar Nal Ka Jal" carried out at
  ward level; Rohtas as a major rice district; Hundru Falls on the Subarnarekha.
- 8 rows per topic per language, the low end of 8-12. No figures or maps; map and direction rows describe in words.
- One author wrote everything; a teacher or the data-reviewer agent should read a sample before training.

Rebuild: `python -X utf8 edtech/qa/class6/src_social/assemble.py` writes the JSONL from `chNN.py` (the
hand-written rows). Re-check with `python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/social.jsonl --full`.
