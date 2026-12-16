# REVIEW: tutor_v14 (Class 6 tutor training set)

Builder: `experiments/tutor/build_tutor_v14.py` -> `data/edtech/tutor_v14/{train,validation}.jsonl` (not in git).

## Source
- `edtech/qa/class6/*.jsonl`: 5,888 rows of our own writing (src `anulm_written`), one file per subject plus
  Cambridge-only topics; spec `edtech/qa/QA_SPEC.md`; each subject reviewed in `edtech/qa/REVIEW_class6_*.md`.
- `check_qa.py` on all six files together (2026-12-16): 5,888 rows, 0 errors, 0 warnings: schema, recomputed maths
  steps, duplicates within and across files, overlap with every eval/test set in CLAUDE.md and
  `data/edtech/eval_private/` (exact + shared 8-word runs), 12-word copy guard against `data/edtech/open/`.
- `python -m anulm.data.licences check data/edtech/tutor_v14/train.jsonl`: 5,616 rows, 0 problems.

## What the builder changes
- MCQ: options appended to the question, shuffled with a seed from the row id; labels (a)(b)(c) in English,
  (क)(ख)(ग) in Hindi. Sources had the right option first far too often; after the shuffle the right option is at
  position 1/2/3/4 in 218/243/234/16 rows. No answer names an option by its letter (checked; the build stops if one does).
- Validation: ~4% by id hash (272 rows), used only with `--held tutor=`; never an eval set.

## Counts
- 5,888 rows: 2,944 hi, 2,944 en; maths 1,056 (incl. Cambridge-only), science 1,024, english 1,584, hindi 1,264, social 960.
- Train 5,616, validation 272.

## Known limits
- Written from the syllabus topic list, not the books (licence): some chapters marked verify carry no plot details.
- No teacher has read a sample yet; per-subject doubts are listed in each REVIEW_class6_*.md.
- Language-subject letters/notices keep `\n` line breaks in answers.

## 8 random training rows (seed 14)

- **eng6_hi_10_01_05** (hi, long)  
  Q: अपनी एक छोटी कहानी की रूपरेखा लिखिए जिसमें कोई खिलाड़ी खेल के बीच अपना मन बदलता है। चार-पाँच वाक्य।  
  A: अजय अपनी कक्षा की क्रिकेट टीम का कप्तान है और हर हाल में जीतना चाहता है। मैच में वह देखता है कि अंपायर ने ग़लती से उसे आउट नहीं दिया, जबकि गेंद बल्ले से लगकर पकड़ी गई थी। पहले वह चुप रहता है। फिर उसे लगता है कि बेईमानी की जीत का कोई मज़ा नहीं, और वह ख़ुद पवेलियन लौट जाता है। टीम मैच हार जाती है, पर 
- **sst6_en_05_04_08** (en, hots)  
  Q: Ancient India had many janapadas with different rulers and customs. Was it still one land? Give reasons for your answer.  
  A: Politically it was divided, since each janapada had its own ruler or council and they sometimes fought. But in other ways it was connected: traders travelled between regions, pilgrims and teachers like the Buddha walked from one janapada to another, and many shared beliefs, festivals and languages w
- **sst6_en_10_03_02** (en, mcq)  
  Q: Which organ of government makes laws?
(a) The legislature  (b) The executive  (c) The judiciary  
  A: The legislature. Parliament and the state legislatures discuss and pass laws. The executive carries them out and the judiciary settles disputes about them.
- **sci6_en_07_04_06** (en, misconception)  
  Q: Rohit uses a laboratory thermometer to check his fever. He takes it out of his mouth after a minute and reads 34 °C. He thinks he is very cold. What went wrong?  
  A: First, a laboratory thermometer is not meant for the body and must never be put in the mouth, because it is not made or cleaned for this. Second, it has no kink, so its reading started falling to room temperature as soon as he took it out. The low reading came from the cooler air, not his body. For 
- **hin6_en_04_03_01** (en, concept)  
  Q: Where would you find a horse in an 'अस्तबल'? Explain the word and show it in a Hindi sentence.  
  A: अस्तबल means a stable: the place where horses are kept and tied. Sentence: किसान का घोड़ा रात को अस्तबल में आराम करता है। (The farmer's horse rests in the stable at night.)
- **hin6_en_07_04_03** (en, fill)  
  Q: In the poem, the lamp stands for knowledge, while darkness stands for ____.  
  A: The opposite of knowledge is ignorance (अज्ञान), so darkness stands for ignorance. The missing word is ignorance.
- **hin6_hi_05_04_04** (hi, short)  
  Q: किसी दोहे का अर्थ सरल हिंदी में लिखने के लिए पहला कदम क्या होना चाहिए?  
  A: सबसे पहले दोहे के पुराने और कठिन शब्दों के आज के अर्थ समझने चाहिए। फिर दोहे को अपने शब्दों में सीधे वाक्य बनाकर लिखना चाहिए।
- **hin6_hi_10_03_02** (hi, mcq)  
  Q: 'भेस बदलना' का सही अर्थ क्या है?
(क) अपना रूप बदलकर कोई और बन जाना  (ख) कपड़े धोना  (ग) नया घर लेना  
  A: अपना रूप बदलकर कोई और बन जाना। जैसे कहानी में बूढ़े दीवान गरीब किसान का रूप धरकर उम्मीदवारों को परख रहे थे। इसका अर्थ कपड़े धोना या घर बदलना नहीं है।
