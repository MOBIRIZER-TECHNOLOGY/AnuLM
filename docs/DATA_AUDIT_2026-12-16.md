# Data audit, 2026-12-16

Why: the owner tried the offline app and felt the model "learnt old or wrong data". This audit checks
the data the app ships (knowledge cards, study passages, practice questions) and samples the chat
data the phone model was fine-tuned on.

## Results first

- `knowledge.json`: 81 passages checked, **12 changed** (6 topics × en + hi). No passage added, ids,
  keys, titles, weights and thresholds unchanged. The golden plans did not change.
- `read_v1.json` (7 passages) and `practice_v1.json` (12 questions): all correct, no changes.
- Chat SFT sample (150 random rows of `data/chat_train_v6.jsonl`, seed 1216): about **11 rows (7%)
  clearly wrong**, **4 (3%) outdated / time-relative**, about **7 (5%) junk or misaligned**. Total
  about 15% unusable. The bigger problem is coverage: the chat data is mostly US-centric 2023 English
  (dolly-15k, oasst2) and has **no** rows on PM-KISAN, DICGC, UPI safety or Indian first aid.
- Tests: `knowledge.json` parses; Android `:app:testDebugUnitTest` passed (21 suites, 121 tests,
  0 failures); `pytest tests/test_multiquery.py` 12 passed.

## How knowledge.json is built

`knowledge.json` is generated: `mobile/knowledge/pack_en.jsonl` + `pack_hi.jsonl` →
`python mobile/knowledge/build_asset.py`. Editing only the JSON would be lost on the next build, so the
fixes were made in the two pack files and the asset was rebuilt (diff: the 12 `text` lines only).

## Corrections (old → new, source)

| id (en + hi) | Old | New | Source |
|---|---|---|---|
| `snake_bite` | "keep the bitten limb still and below heart level … Do not cut the wound, suck it, tie a tight band or apply ice." | Keep the person lying still (most bites are not venomous); splint the limb like a broken bone; remove rings, watches, tight clothes; nothing to eat or drink; do not let them walk; hospital for anti-venom (108 or 112). Do not cut, suck, rub or wash the wound, tie a tourniquet, apply ice or use herbs. "Below heart level" removed (not in the Indian guideline; evidence on limb height is mixed). | MoHFW Standard Treatment Guidelines, Management of Snake Bite (Aug 2017), first-aid section: https://ncdc.mohfw.gov.in/uploads/pdf/Standard-Treatment-Guidelines-for-Management-of-Snake-Bite.pdf |
| `upi_scam` | "…or sends an unexpected collect request, it is a scam." | "…or a person (not a shop) sends you a request to pay, it is a scam: since October 2025 UPI does not allow one person to send another a collect request." | NPCI circular of 29 Jul 2025 ending P2P collect from 1 Oct 2025 (reported): https://www.businesstoday.in/personal-finance/banking/story/npci-to-tighten-upi-rules-peer-to-peer-collect-feature-to-end-in-october-489244-2025-08-13 |
| `pmjay` | 5 lakh per family per year; helpline 14555. | Added: since 2024 everyone aged 70+, whatever their income, can also get up to 5 lakh a year with the Ayushman Vay Vandana card. | MoHFW / PIB: https://www.pib.gov.in/Pressreleaseshare.aspx?PRID=2099545 , https://mohfw.gov.in/press-info/7894 |
| `voter_id` | "Form 6 on the Voter Helpline app or the voters' service portal" | "Form 6 on the Election Commission's ECINET app (earlier the Voter Helpline app) or at voters.eci.gov.in" | PIB, ECINET subsumes Voter Helpline and 40 other apps: https://pib.gov.in/PressReleasePage.aspx?PRID=2126682 |
| `fd` | "insured by DICGC up to 5 lakh rupees per depositor per bank" | "insured by DICGC, at present up to 5 lakh … (check dicgc.org.in for any change)" | 5 lakh since 4 Feb 2020 (RBI press release); a rise to 7.5 lakh has been proposed but I found no notification: https://website.rbi.org.in/web/rbi/-/press-releases/deposit-insurance-and-credit-guarantee-corporation-dicgc-increases-the-insurance-coverage-for-depositors-in-all-insured-banks-to-%E2%82%B9-5-lakh-49330 |
| `pm_kisan` | 6,000 a year in three 2,000 instalments. | Unchanged amount (the 22nd and 23rd instalments in 2026 were still 2,000; Budget 2026 made no change); added "Check your status and the current amount at pmkisan.gov.in." | https://pmkisan.gov.in ; 23rd instalment, June 2026: https://www.drishtiias.com/daily-updates/daily-news-analysis/prime-minister-released-23rd-instalment-of-pm-kisan |

### Checked and left as they are

- Helplines: 112, 108, 101, 100, 181 (women), 1098 (child), 1930 and cybercrime.gov.in (cyber fraud),
  1947 (UIDAI), 14555 (PM-JAY), 1800-180-1551 (Kisan Call Centre), 104 (state health).
- Money: UPI basics, KYC scam, loan apps, RD, debit and credit cards, Jan Dhan (2014, zero balance,
  RuPay), Aadhaar (12 digits, free enrolment), PAN (10 characters, link with Aadhaar).
- Health: burns (cool running water about 20 minutes, no ice, toothpaste or butter), ORS (6 level
  teaspoons sugar + half level teaspoon salt per litre, WHO home recipe), diarrhoea (ORS + zinc for
  14 days), dengue (Aedes, daytime, no aspirin or ibuprofen), malaria, heatstroke, boiling water
  (1 minute rolling boil), fever red flags, handwashing (20 seconds).
- Farming: kharif, rabi, zaid months and crops; crop rotation.
- General knowledge and science: capital, Ganga (about 2,525 km), anthem and national song authors,
  15 Aug 1947 and 26 Jan 1950, Ambedkar, national bird, animal and flower, Rayleigh scattering,
  photosynthesis, DigiLocker, passwords, battery tips, leave letter.

### read_v1.json and practice_v1.json

All 12 practice answers were recomputed (for example p06: S12 = 6 × (8 + 66) = 444; p07: √(36 + 64)
= 10; p10: 5-12-13 right triangle, area 30). All correct. The 7 reading passages are simple and
correct (r02 says "भाप", steam, for water vapour, which is fine at this level).

## Training-data sample (chat task)

The phone base `ckpt_omni_tools.pt` was trained by `experiments/run_omni_tools.sh`:
`--task chat=text:data/chat_train_v6.jsonl` (35,925 rows: 30,920 en, 5,005 hi; built by
`make_chat.py` and `experiments/make_chat_v6.py` from dolly-15k, oasst2 and Aya, plus Wikipedia
question pairs). `ckpt_omni.pt` before it used `data/chat_train.jsonl` (the chat v3 set). Neither file
was changed.

Sample: 150 random rows (Python `random.seed(1216)`), each answer read by hand.

| Class | Rows | Share |
|---|---|---|
| Clearly wrong fact | 11 | 7% |
| Outdated / "as of 2023" / "currently" | 4 | 3% |
| Junk or misaligned (answer about something else, prompt only translated, wrong language label) | 7 | 5% |
| Fine (including opinions and creative writing) | 128 | 85% |

Worst 10 (row = 0-based line number in `data/chat_train_v6.jsonl`):

1. **10884**: seasons are explained by the Sun "shining longer" and by the southern half being
   "closer to the Sun". This is the classic distance misconception, and wrong for a science tutor.
2. **4306**: the question asks about certification marks in India; the answer is about the actress
   Tripti Dimri (Hindi Wikipedia pair misaligned).
3. **20921**: says the Himalayas are in "South East Asia" and span only India, Pakistan and Nepal.
   They are in South Asia and also cover Bhutan and China.
4. **23079**: Rust: says `Box` is a "boxed reference" that does not own its value; a Box owns it.
5. **34157**: "Many photovoltaic cells are made of rare earth minerals". Most are silicon.
6. **23802**: calls Neptune a hydrogen-helium gas giant (it is an ice giant) and says it holds "the
   most diamonds".
7. **9863**: the weightless feeling on a roller coaster is put down to "g-force driving blood
   upwards"; the real reason is free fall (near-zero g).
8. **27567**: Hanoi is called "the economic center of Vietnam". That is Ho Chi Minh City.
9. **15808**: the Hindi Smita Prakash answer ends in a garbled, unrelated clause (Wikipedia
   extraction error).
10. **4224**: Hindi news item from 2021 in the future tense ("will land on Mars in May"). It is
    outdated by construction. Similar time-relative rows: 20019 ("as of today", Billboard 2023),
    28862 ("as of January 29, 2023"), 15871 ("currently led by" a named consul).

Other notes: 1499 and 12243 answer an English "write a story" prompt with a Hindi translation of the
prompt; 34862 is Malay labelled `en`; 28385 writes a credit score that uses race and religion; 1967
overstates a health claim for cinnamon.

### Across the whole file (grep counts, not hand-checked)

- 0 rows on PM-KISAN or DICGC, 2 on UPI, 1 on Ayushman Bharat, 1 on tourniquets. The civic and
  first-aid knowledge the owner tests is not in the chat data, so the model can only guess.
- 17 answers mention "911" and about 6 of them tell the user to call 911 (US). India uses 112 / 108.
  Example: row 8605, and 28446 ("If you are alone, call 911").
- 263 answers quote dollar amounts; 691 contain "as of 20…", "currently" or "वर्तमान में"; 942
  mention 2022 or 2023. Most of this is dolly-15k and oasst2 (2023, US-centric).
- The reading set `data/rc_train_v2.jsonl` (112,066 rows) has 4,883 "currently / as of" rows. These
  are Wikipedia passages, so they are as old as the dump.

## Recommendations for the retrain

1. **Filter out time-relative rows**: drop or rewrite answers with "as of 20xx", "currently", "this
   year", "वर्तमान में", "latest" or a year ≥ 2021, unless the question gives the passage. About 2% of
   chat_v6.
2. **Localise emergency numbers**: drop or rewrite answers that tell the user to call 911/999. Add a
   rule in the builder that maps emergency advice to 112 / 108.
3. **Drop the misaligned Hindi Wikipedia pairs**: check that the Hindi Q/A pair's title words appear in
   the answer (that check would catch 4306), and drop answers that only translate the prompt
   (high character overlap with the prompt after translation; 1499, 12243).
4. **Language labels**: run a script detector and drop rows whose label is wrong (34862).
5. **Down-weight dolly-15k general trivia** (US sports, celebrities, US companies) for the phone
   tutor; it uses capacity and teaches US defaults. Keep the passage-grounded dolly rows
   ("Given this paragraph…"), which are the safest.
6. **Add India civic + first-aid + class 9-10 science rows** generated from `mobile/knowledge/pack_*.jsonl`
   (now corrected) and the licensed sources in `edtech/licences.json`, so the model sees the same facts
   as the knowledge cards, in en and hi. Re-run this check on every rebuild of the pack.
7. **Science spot check**: before training, have a local model or a keyword list flag known
   misconceptions (seasons and distance, "heavier objects fall faster", "blood is blue", and so on)
   and review the flagged rows by hand.
8. Date-sensitive knowledge cards (DICGC, PM-KISAN, PM-JAY, ECINET, UPI rules) should be re-checked
   every 6 months; they now point users to the official site.
