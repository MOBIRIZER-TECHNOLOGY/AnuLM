# REVIEW: open study material (OpenStax CC BY, Wikipedia, DIKSHA CC BY/BY-SA, public-domain readers)

Builders: `edtech/data/fetch_openstax.py`, `fetch_wiki.py`, `fetch_wikibooks.py`, `fetch_diksha.py`,
`fetch_gutenberg.py` (fetch), `clean_chunk.py` (clean, chunk, dedup, eval-overlap check), `report.py`
(tables and samples below). Helpers: `common.py` (HTTP with per-host pause, Retry-After, disk cache),
`htmltext.py` (HTML / MathML / inline LaTeX to text), `wikitext.py` (wikitext to text), `topics.py`
(Class 6-10 topic list and keyword topic guess). Licences and rebuild steps: `edtech/data/SOURCES.md`;
machine-readable entries: `edtech/licences.json`.
Output: `data/edtech/open/chunks.jsonl` (git-ignored, 68 MB) and per-source `docs.jsonl`,
`licence_check.json`, `skipped.json` under `data/edtech/open/<source>/`.
`python -m anulm.data.licences check data/edtech/open/chunks.jsonl` -> **22,349 rows, 0 problems**.

Not used for anything: NCERT, CBSE, Cambridge, Bihar Board, UP Board text. No model was used to write or
reword any of this text; it is the sources' own words, cleaned and split.

## Counts

**22,349 chunks, 6.64 M words** (150-500 words each, median 277). 15.9 k chunks English, 6.1 k Hindi.

| source (manifest id) | lang | documents | chunks | words | licence |
|---|---|---|---|---|---|
| `english_wikipedia` | en | 1,768 | 9,526 | 2,819,099 | CC BY-SA 4.0 |
| `simple_english_wikipedia` | en | 1,061 | 2,432 | 630,869 | CC BY-SA 4.0 |
| `hindi_wikipedia` | hi | 1,263 | 5,175 | 1,543,074 | CC BY-SA 4.0 |
| `hindi_wikipedia` | en (mixed text) | 9 | 18 | 4,680 | CC BY-SA 4.0 |
| `wikibooks_wikiversity` | hi | 18 | 39 | 10,603 | CC BY-SA 4.0 |
| `wikibooks_wikiversity` | en (mixed) | 1 | 1 | 242 | CC BY-SA 4.0 |
| `openstax_cc_by` | en | 402 | 2,435 | 666,654 | CC BY 4.0 |
| `diksha_cc_by` | en | 649 | 719 | 203,502 | CC BY 4.0 (CC BY-SA 4.0: 2 chunks) |
| `diksha_cc_by` | hi | 710 | 894 | 267,754 | CC BY 4.0 |
| `gutenberg_pd` | en | 15 | 1,110 | 490,154 | public domain (USA and India) |
| **total** | | 5,887 | 22,349 | 6,636,631 | |

Share-alike (CC BY-SA) chunks: 17,193 (all Wikimedia + 2 DIKSHA). CC BY / public domain: 5,156.

| subject | en chunks | hi chunks |
|---|---|---|
| science | 7,947 | 2,312 |
| social_science | 3,790 | 2,445 |
| maths | 2,345 | 377 |
| english (grammar, reading, stories and poems) | 2,159 | 312 |
| hindi (grammar, literature) | 0 | 662 |

- Top topics: stories and poems 1,110; stars and solar system 694; modern world history 544; algebra
  basics 483; landforms 481; microorganisms 473; national movement 462; resources 461; economics 454.
  176 chunks have topic `other` (no keyword match).
- `class_hint` starts at Class 6 for 9,374 chunks (Class 6 first). DIKSHA by class: 6: 402, 7: 263,
  8: 426, 9: 254, 10: 265 chunks (1,900 items fetched: 700 Class 6, 300 each Classes 7-10).
- DIKSHA items come from 67 organisations; largest: UP SCERT "SAHAJ" 326, Tamil Nadu 322,
  Chhattisgarh 245, Maharashtra DIET "MITRA" 190, Karnataka DSERT 187.
- `syllabus_guess` (a CBSE Class 6 / Cambridge Stage 7 topic id from `edtech/syllabus/`, read only):
  set on 1,249 chunks (797 CBSE Class 6 ids). It is rough: about 2 in 3 right on a 30-row read
  ("Fraction" -> comparing fractions, "Panchayati raj" -> three tiers: right; "Vladimir Lenin" -> levels
  of government: wrong). Use it as a hint for retrieval, not as a label.
- Disk: `data/edtech/open/` 902 MB in all (Wikipedia 352 MB incl. API cache, DIKSHA 414 MB incl. the
  downloaded zips, OpenStax 43 MB, Gutenberg 26 MB, chunks 68 MB). Under the 2 GB limit.

## Design decisions to check

1. **OpenStax per book.** Only books whose CMS record **and** own archive JSON both say "Creative
   Commons Attribution License" 4.0. Of 130 books listed on 2026-12-16: 38 CC BY, 81 CC BY-NC-SA, 11
   with no licence in the CMS (Spanish editions, courseware) -> all NC-SA and unclear ones skipped. Used:
   Prealgebra 1e, Elementary Algebra 1e, Statistics (HS), Physics (HS), Chemistry 1e, Biology 1e,
   Astronomy 1e, only Class 6-10 chapters. The 1e books are "retired" but still served with CC BY 4.0.
2. **Wikipedia from our own title list**, not dumps: ~1,800 English titles + ~150 Hindi titles in
   `topics.py`; Hindi articles reached through each English article's Hindi link. English capped at
   1,600 words per article (lead and first sections), Simple 2,500, Hindi 3,000.
3. **Wikipedia text from wikitext** (20 articles a request) because Wikimedia answered HTTP 429 to
   most single requests. Formulas from `<math>` and `{{frac}}`-type templates are kept as plain text
   (`ax^2 + bx + c = 0`); tables, infoboxes, images, references dropped.
4. **DIKSHA**: only "CC BY 4.0" / "CC BY-SA 4.0" items (search filter, then the item's own read API
   re-checked just before download; 3,929 checks saved). ECML question sets and HTML only; **PDFs
   off** (a 40-item test found teacher PDFs labelled CC BY that held text copied from a grammar website
   and dictionaries). Fill-in-the-blank answers marked inline (`[[answer]]`) become `____` with the
   answer on its own line. Questions keep the marked correct answer.
5. **Public-domain readers**: only books public domain in **both** the USA (published before 1931) and
   India (every text author / translator died by 1965). Text from PG's mirror `gutenberg.pglaf.org`;
   the PG header/footer and every line naming Project Gutenberg removed.
6. **Chunks**: 150-500 words on paragraph / sentence boundaries; documents under 150 words give no chunk
   (500 short DIKSHA quizzes, 266 Hindi and 268 Simple English stubs, 34 OpenStax intro pages, 10
   Wikibooks pages). Every chunk carries `src, title, url, licence, licence_url, attribution,
   share_alike, lang, subject, topic, class_hint, syllabus_guess, doc_id, part`.
7. **Language tag per chunk** = Devanagari vs Latin character count (fixed during review: the first
   version counted only `isalpha()` letters, which misses Hindi vowel signs, and tagged 31 Hindi chunks
   "en"; now 18 Hindi-Wikipedia chunks are "en" and they really are mostly English, e.g. untranslated
   parts of the trigonometric-identities list).

## 10 sampled chunks, re-read (`report.py`, random.Random seed in the script)

| id | src, lang | what it is | ok? |
|---|---|---|---|
| `diksha:do_312716389334466560114313#0` | DIKSHA, en | Class 6 symmetry MCQs (clock, rectangle, square lines of symmetry), Karnataka DSERT | ok; one key is doubtful ("time when a clock is symmetric" -> 6) - DIKSHA keys are the uploader's |
| `enwiki:3263587#5` | en wiki | "Present perfect": the Portuguese section | clean text, but off-target for Class 6 (cap keeps early sections; later language sections still come in) |
| `gutenberg:7128#147` | PG, en | Jacobs' scholarly notes at the end of Indian Fairy Tales | clean; notes rather than a story, low value |
| `hiwiki:630889#0` | hi wiki | अनुरणन (reverberation), sound | ok, good Class 8-9 Hindi science |
| `openstax:biology:5f31b7ed...#8` | OpenStax | ecosystem models (analytical and simulation) | ok; above Class 10 in places |
| `simplewiki:2900#1` | Simple | the Moon: reflected light, tidal locking, phases | ok, very good Class 6 level |
| `hiwb:9533#4` | Wikibooks, en tag | English grammar in Hindi: noun sentences with Hindi translation | ok, mixed-language by design |
| `diksha:do_3131305370233077761148#0` | DIKSHA, hi | percentage MCQs (UP SCERT SAHAJ) | ok; small spelling slips in source ("गणीतीय", "होंगा") |
| `enwiki:95816#2` | en wiki | direct democracy in Athens | ok |
| `gutenberg:7128#123` | PG, en | Indian Fairy Tales story text | ok |

Earlier spot-checks during the build (fixed before this run): DIKSHA LaTeX (`\frac`) shown raw ->
converted; Kannada text inside "English medium" items -> dropped by a Latin-letter share check; OpenStax
end-of-chapter question pages and footnotes leaking in -> skipped; flattened formulas in Wikipedia
plain-text extracts ("x=−b±b2−4ac2a") -> text now taken from wikitext; LaTeX layout words
(`operatorname`, `mbox`, `colorblue`) left in maths text -> dropped (16 chunks still have one, all in
advanced Wikipedia articles such as trigonometric identities).

## Duplicates (dropped in `clean_chunk.py`; order: OpenStax, Wikipedia, Wikibooks, DIKSHA, PG)

| source | exact | near (>= half of sampled 8-word runs already kept) |
|---|---|---|
| openstax_cc_by | 0 | 70 (Prealgebra and Elementary Algebra repeat the same sections) |
| english_wikipedia | 1 | 38 |
| hindi_wikipedia | 1 | 30 |
| simple_english_wikipedia | 0 | 4 |
| wikibooks_wikiversity | 0 | 2 |
| diksha_cc_by | 5 | 101 (same question set uploaded by several teachers / states) |
| gutenberg_pd | 0 | 1 |

DIKSHA items are also kept once across classes (an item tagged Class 6 and 7 used to be counted twice:
1,847 unique of 1,900 in the first run; fixed, now 1,900 unique).

## Eval / test overlap (measured only; nothing copied from eval sets)

Checked against 47 files: `data/edtech/eval_private/tutor_eval_v1.jsonl`, `data/omni/*test*`,
`multiquery_eval_*`, `multistep_reworded_*`, `experiments/reasoning/reasoning_set.jsonl`, `golden/*`,
`mobile/eval/*.jsonl`, and other `*_test*.jsonl` (30,929 strings, 158,470 eight-word runs; label fields
such as `subject` / `topic` ignored, pure number runs ignored). A chunk is dropped if it shares any
8-word run with an eval string or contains a whole eval string of 5+ words.

**20 chunks dropped** (OpenStax 2, English Wikipedia 6, Simple 3, Hindi Wikipedia 7, DIKSHA 2):

- `tutor_eval_v1.jsonl` (5): Fleming's left-hand rule (3 chunks), right-hand rule, a DIKSHA question on
  dividing a line segment in a ratio. These share the topic phrase only, but they are dropped anyway.
- `golden_hindi.jsonl` (7): Hindi Wikipedia sentences (Neolithic age, Bihar Sharif / Sitamarhi /
  Darbhanga "is a town in ... district", Toru Dutt). This golden set evidently contains Wikipedia-style
  Hindi sentences; dropping keeps them apart.
- Generic phrases (8): "from the bottom to the top of the" (`caption_test`), "number that can be written
  in the form" (`chat_v3`), "why is the sky blue" (`everyday_in`), "the capital city of India is New
  Delhi", "into force on 26 January 1950".

Chunk ids and counts are in `data/edtech/open/eval_overlap.json` (no eval text stored).

## What was skipped and why

| what | why |
|---|---|
| OpenStax current editions (Prealgebra 2e, Elementary Algebra 2e, Biology 2e, Concepts of Biology, Chemistry 2e, Atoms First 2e, Astronomy 2e, College Physics 2e, Calculus 1-3, Introductory Statistics 2e ... 81 books) | CC BY-NC-SA 4.0 (non-commercial) |
| 11 OpenStax entries with no licence in the CMS (Spanish editions, courseware) | no clear licence |
| OpenStax College Physics 1e, Chemistry: Atoms First 1e | CC BY, but repeat HS Physics / Chemistry 1e at college level |
| OpenStax Algebra and Trigonometry, Precalculus, College Algebra | CC BY, above Class 10 |
| OpenStax exercise, review, key-term, test pages; "Try It", "Link to Learning"; images and captions | not prose; images not licensed the same everywhere |
| DIKSHA NC / ND / YouTube / no-licence items | licence |
| DIKSHA items naming NCERT / CBSE / CIET (board, org, author, copyright): 7,574 | likely NCERT book text |
| DIKSHA titles with NCERT / textbook / solutions: 45 | likely book text or answer keys |
| DIKSHA PDFs | copied third-party text found in a test sample |
| DIKSHA other subjects: 4,468; too big: 254; too little text: 208 | out of scope / not text |
| DIKSHA Hindi in legacy fonts or torn vowel signs: 218; "Hindi medium" without Hindi: 465; "English medium" in another script or scans: 648 | unreadable or wrong language |
| DIKSHA old XML ECML: 486 | old format, not parsed |
| DIKSHA items with a web address, © line or publisher name in the text: 4 | copied material |
| Wikipedia: 25 titles missing, 20 disambiguation pages, 212 too short | nothing to take |
| hi.wikibooks "कक्षा ... का गणित" books | chapter names follow NCERT Math-Magic |
| Gutenberg: Jataka Tales (Babbitt, death year not in catalogue), Heidi (translator unknown), Stories from Tagore / Hungry Stones (several translators), Helen Keller's Story of My Life (died 1968) | public domain in India not certain |
| Wikipedia dumps / mirrors | the brief asks for API text; mirrors drop attribution |

## Findings and residual risks

1. **DIKSHA licence labels are the uploader's word.** Filters catch NCERT tags, web addresses and
   publisher names, but a teacher can still label copied text CC BY. DIKSHA's Content Policy puts
   compliance on the uploader and promises take-down; if a take-down notice comes, drop the item id
   (every chunk keeps `doc_id`).
2. **DIKSHA answers are as good as the uploader's key.** One sampled key looked wrong. For training a
   tutor, treat DIKSHA question sets as practice material, not as verified answers.
3. **Share-alike.** 77 % of chunks are CC BY-SA. Packs or apps that **show** this text must keep the
   attribution and the CC BY-SA 4.0 licence; the `share_alike` flag is on every chunk.
4. **Wikipedia is above Class 10 in places** (later sections of long articles, advanced maths lists).
   `class_hint` comes from our topic list, not from the text. A reading-level filter would help before
   training a Class 6 tutor.
5. **Some maths is lost**: block formulas that were images or complex LaTeX in Wikipedia, and OpenStax
   step tables that were images, leave a gap in the sentence (e.g. "standard form which is:" and
   nothing). 16 chunks keep a LaTeX word.
6. **Wikipedia attribution text** still says "plain text extract" from the first method; the URL is the
   exact revision used, so the credit is correct.
7. **Wikimedia rate limit**: anonymous clients get HTTP 429 after a few requests a minute; a full
   rebuild of the Wikipedia part takes about 1.5 h with the disk cache empty.
