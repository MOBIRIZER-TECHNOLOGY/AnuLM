# Review: class6_social (Class 6 Social Science demo pack)

## Counts

- `chunks.jsonl`: 20 rows, 10 topics x (hi + en), each 390-480 characters.
- `questions.jsonl`: 16 rows, 8 hi + 8 en, 2-4 key points each (`marks` = number of points), 40 marks in all.
- `demo.json`: samples (all 8 ids per language), page scan (en: Harappan cities, 11 lines; hi: gram panchayat,
  11 lines), copy check (en: `q6sst_en_07`, hi: `q6sst_hi_02`), voice (en: municipal corporation vs
  municipality; hi: विविधता में एकता).
- `python -X utf8 edtech/packs/class6_check.py social`: 0 problems.

## Topics (chapter numbers as in the 2024 NCERT "Exploring Society: India and Beyond" table of contents)

| Ch | Topic | Question |
|---|---|---|
| 1 | Latitude and longitude, Equator, Prime Meridian (अक्षांश, देशांतर) | yes |
| 2 | Seven continents and five oceans (महाद्वीप, महासागर) | yes |
| 3 | Mountains, plateaus and plains (पर्वत, पठार, मैदान) | yes |
| 4 | BCE and CE on a timeline (ई.पू., ईसवी) | yes |
| 4 | Sources of history: archaeological, literary, oral (स्रोत) | yes |
| 6 | Harappan cities: Harappa, Mohenjo-daro, Dholavira, Lothal | yes |
| 8 | Unity in diversity | voice only |
| 11 | Gram sabha, gram panchayat, sarpanch (ग्राम सभा, ग्राम पंचायत, सरपंच) | yes + hi page scan |
| 12 | Municipal corporation, municipality, ward councillor, mayor | voice only |
| 14 | Primary, secondary and tertiary economic activities | yes |

Chapters 5 (India, That Is Bharat), 7 (India's Cultural Roots), 9, 10 and 13 are left out to keep the
pack small and away from topics where wording is easily read as a position.

## How facts were checked

Written from general knowledge, not from any book; then every factual claim re-read against what is
standard and uncontested in school geography, history and civics:

- 7 continents (Asia largest), 5 oceans (Pacific largest and deepest; Indian Ocean the only one named after
  a country); about 71% of the surface is water.
- Equator = 0° latitude, splits Northern/Southern Hemispheres; Prime Meridian = 0° longitude through Greenwich.
- Himalayas (mountains), Deccan Plateau (mineral-rich), Ganga plains (fertile, alluvial).
- BCE counted backwards, CE forwards; century 100 years, millennium 1,000 years. Example comparison only
  (300 BCE older than 100 BCE); no BCE-to-CE subtraction, to avoid the no-year-zero trap.
- Harappan cities: Harappa and Mohenjo-daro in Pakistan, Dholavira and Lothal in Gujarat; mature phase
  about 2600-1900 BCE, so "about 4,500 years ago"; planned streets, baked bricks, covered drains, Great Bath
  at Mohenjo-daro.
- Gram sabha = all adults of the village on the voter list; gram panchayat elected every five years, headed
  by the sarpanch (pradhan / mukhiya in some states, e.g. mukhiya in Bihar); three tiers on the hi page:
  gram panchayat, panchayat samiti (block), zila parishad (district).
- Municipal corporation (big city, headed by a mayor) vs municipality / nagar palika (smaller town); wards
  elect councillors every five years; property tax and grants.
- Eighth Schedule of the Constitution lists 22 languages.
- Every `answer_text` was checked by the checker to contain all of its points; every question is answered
  by a chunk of the same language; the copy-check lines contain all points but one.

## Licence

All text (chunks, questions, answers, page scans, copy-check lines) is our own writing, `"src":
"anulm_written"`. No NCERT, Bihar Board, UP Board or other book or website text was copied, translated or
paraphrased; only chapter names/themes and general facts are shared with the syllabus.

## Unsure / for a human to look at

- **Lothal dockyard**: the large brick basin at Lothal is usually taught as a dockyard, but some
  archaeologists think it was a water tank. Text says "is known for a big brick dockyard" to stay with the
  school view without overclaiming.
- **Civilisation name**: we use "Harappan or Indus Valley civilisation" (हड़प्पा / सिंधु घाटी सभ्यता). The new
  NCERT book also uses "Sindhu-Sarasvati civilisation"; we left that name out as it is debated. Add it if
  the app should match the book's wording.
- **BCE in Hindi**: we use ईसा पूर्व (ई.पू.) and ईसवी, the common school terms; the new Hindi NCERT book may use
  सामान्य संवत् पूर्व (सा.सं.पू.). BCE/CE are given in brackets.
- **Chapter numbers** (11 and 12 for the rural/urban local government parts, 14 for economic activities)
  are from memory of the 2024 table of contents; Hindi chapter names are our own, not the official Hindi titles.
- "Australia" is used as the continent name (some books say Australia/Oceania).
