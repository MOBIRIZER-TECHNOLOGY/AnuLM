# Open study material: sources and licences

Every source here allows **both training and redistribution** (open model, free app, open packs).
Each licence was read from the source's **own official page or API** on **2026-12-16**, before anything
was fetched; the fetchers save that evidence (URL, exact licence string, date) to
`data/edtech/open/<source>/licence_check.json`. Machine-readable entries are in `edtech/licences.json`
(ids below). NCERT, CBSE, Cambridge, Bihar Board and UP Board text is **not** used.

Rebuild from scratch (Git Bash, repo root, `P` = the Python 3.14 in CLAUDE.md):

```bash
$P -X utf8 edtech/data/fetch_openstax.py      # ~450 requests, a few minutes
$P -X utf8 edtech/data/fetch_wiki.py          # ~250 requests, about 1.5 h (Wikimedia rate limit)
$P -X utf8 edtech/data/fetch_wikibooks.py     # after fetch_wiki.py, never at the same time
$P -X utf8 edtech/data/fetch_diksha.py        # ~4,000 requests, about 1.5 h (item ids kept once across classes)
$P -X utf8 edtech/data/fetch_gutenberg.py     # 16 files from the PG mirror
$P -X utf8 edtech/data/clean_chunk.py         # -> data/edtech/open/chunks.jsonl
$P -X utf8 -m anulm.data.licences check data/edtech/open/chunks.jsonl
$P -X utf8 edtech/data/report.py              # tables for the review
```

Everything downloaded stays under `data/edtech/open/` (git-ignored). Downloads are parsed as data only
(JSON, HTML tokens, zip read in memory, plain text); nothing from them is executed. No account, key,
sign-up, paid API or terms acceptance was needed for any source.

## Result (build of 2026-12-16)

22,349 chunks, 6.64 M words: English Wikipedia 9,526 chunks / 2.82 M words, Simple English 2,432 / 0.63 M,
Hindi Wikipedia 5,193 / 1.55 M, Hindi Wikibooks + Wikiversity 40 / 11 k, OpenStax 2,435 / 0.67 M,
DIKSHA 1,613 / 0.47 M (894 Hindi, 719 English), public-domain readers 1,110 / 0.49 M.
`python -m anulm.data.licences check data/edtech/open/chunks.jsonl`: 0 problems.
Counts per subject, samples, duplicates, eval overlap and everything skipped: `REVIEW_open_sources.md`.

## Licence table

| manifest id | source | licence (exact string seen) | where it was read | train | show | attribution | share-alike |
|---|---|---|---|---|---|---|---|
| `openstax_cc_by` | OpenStax: Prealgebra (1st ed.), Elementary Algebra (1st ed.), Statistics (HS), Physics (HS), Chemistry (1st ed.), Biology (1st ed.), Astronomy (1st ed.) | "Creative Commons Attribution License" 4.0 (`http://creativecommons.org/licenses/by/4.0/`) | OpenStax CMS API `openstax.org/apps/cms/api/v2/pages/?type=books.Book` **and** each book's archive JSON (`openstax.org/apps/archive/.../contents/<uuid>@<ver>.json`) | yes | yes | "<Book> by <authors>, OpenStax (Rice University), CC BY 4.0, link"; Physics and Statistics also "by Texas Education Agency (TEA)" | no |
| `english_wikipedia` | en.wikipedia.org, Class 6-10 topic articles | "Creative Commons Attribution-Share Alike 4.0" | `en.wikipedia.org/w/api.php?action=query&meta=siteinfo&siprop=rightsinfo` | yes | yes | title, link (revision URL), "Wikipedia contributors", "shortened" | **yes**: shown / shared text stays CC BY-SA 4.0 |
| `simple_english_wikipedia` | simple.wikipedia.org, same titles | same | `simple.wikipedia.org/w/api.php?...rightsinfo` | yes | yes | same | **yes** |
| `hindi_wikipedia` | hi.wikipedia.org (via the English article's Hindi link, plus Hindi grammar / literature titles) | same | `hi.wikipedia.org/w/api.php?...rightsinfo` | yes | yes | same | **yes** |
| `wikibooks_wikiversity` | hi.wikibooks.org (Hindi grammar, English grammar in Hindi), hi.wikiversity.org (gravitation, periodic table, solar system) | same | each wiki's `api.php?...rightsinfo` | yes | yes | same, "contributors" | **yes** |
| `diksha_cc_by` | DIKSHA items whose own licence field is CC BY 4.0 / CC BY-SA 4.0 | per item: "CC BY 4.0" or "CC BY-SA 4.0" | DIKSHA Content Policy `diksha.gov.in/term-of-use.html#contentPolicy` (six CC licences allowed per item) and each item's `api/content/v1/read/<id>` re-read just before download | yes | yes | "<title>" by <creator> (<organisation>), © <copyright>, via DIKSHA, Ministry of Education, GoI, licence, `diksha.gov.in/play/content/<id>` | only for CC BY-SA items (flag on each chunk) |
| `gutenberg_pd` | 15 public-domain books (stories, poems) | public domain: USA (published before 1931) and India (every text contributor died by 1965; life + 60) | PG catalogue `gutenberg.pglaf.org/cache/epub/feeds/pg_catalog.csv` (death years); PG licence page `gutenberg.org/policy/license.html` | yes | yes | title, author, year, "public domain" (not required, kept as good practice) | no |

Every chunk row carries: `src`, `title`, `url`, `licence`, `licence_url`, `attribution`, `share_alike`.

## Per-source notes

**OpenStax.** The licence differs **by book**. On 2026-12-16 the CMS listed 130 books; nearly every current
edition (Prealgebra 2e, Elementary Algebra 2e, Concepts of Biology, Biology 2e, Chemistry 2e, Chemistry:
Atoms First 2e, Astronomy 2e, College Physics 2e, Calculus 1-3, Introductory Statistics 2e ...) is
**CC BY-NC-SA 4.0** and is not used. The first editions above are marked "retired" but are still served by
OpenStax with their CC BY 4.0 licence (a CC licence cannot be withdrawn from copies already released).
"Physics" and "Statistics" (high school, Texas Education Agency) are live and CC BY 4.0. Both the CMS and
the book's own JSON must say CC BY before a book is fetched. Only Class 6-10 chapters are taken (list in
`fetch_openstax.py`); exercise, answer-key, review and test pages and "Try It" boxes are left out; worked
examples are kept; images, figure captions and image credits are not used. Not taken although CC BY:
College Physics 1e and Chemistry: Atoms First 1e (repeat the HS Physics / Chemistry 1e content at college
level), Algebra and Trigonometry, Precalculus, College Algebra (above Class 10).

**Wikipedia.** Only the ~1,800 English titles and ~150 Hindi titles in `topics.py` (Class 6-10 topics we
listed ourselves), not dumps. English text is cut at about 1,600 words per article (lead and first
sections), Simple English 2,500, Hindi 3,000. Reference, "See also", external-link and gallery sections
are dropped. Disambiguation pages are skipped. API etiquette: User-Agent `AnuLM-edu-research/0.1` with
no personal details, `maxlag=5`, Retry-After obeyed. Wikimedia throttles anonymous clients to a few
requests a minute (HTTP 429), so article text is fetched as wikitext, 20 articles per request, and turned
into plain text by `wikitext.py` (formulas from `<math>` and `{{frac}}`-style templates kept as plain
text; tables, infoboxes, images and other templates dropped). A first pass used the TextExtracts API
(one article per request); its cache is not used because it flattens formulas ("b2" for b squared).

**DIKSHA.** Public search and read APIs, no key or sign-up. Taken: items whose licence is exactly
"CC BY 4.0" or "CC BY-SA 4.0"; Hindi or English medium; ECML (DIKSHA editor slides and question sets:
question, options and the marked answer) and HTML archives; Class 6 first (700), then 300 each for Classes
7-10. Skipped: NC / ND / YouTube licence / no licence; e-textbooks and digital textbooks; anything whose
board, organisation, author or copyright names NCERT, CBSE or CIET; titles with NCERT / textbook /
solutions; any item whose text carries a web address, a © line or a publisher's name (copied material);
Hindi text in legacy fonts; English-medium items written in another script. **PDFs are off by default**:
in a test of 40 Class 6 items, teacher-uploaded PDFs labelled CC BY held text copied from a grammar
website and dictionary definitions. Residual risk: an uploader can label someone else's text CC BY; the
filters above reduce but cannot remove that. DIKSHA's Content Policy puts licence compliance on the
uploader and promises take-down on notice; we should honour any take-down by dropping the item id.

**Public-domain readers.** 15 books chosen for Class 6-10 English reading practice (Aesop for Children,
Fifty Famous Stories Retold, Fifty Famous People, Indian Fairy Tales, Hindu Tales from the Sanskrit, The
Jungle Book, Just So Stories, The Happy Prince, Alice in Wonderland, A Child's Garden of Verses, The Crescent
Moon, Gitanjali, The Golden Threshold, Ancient Ballads and Legends of Hindustan, Tales from Shakespeare).
Project Gutenberg's site is for humans only, so the catalogue feed and the texts come from PG's own mirror
`gutenberg.pglaf.org`, one file at a time. The PG licence header/footer and every line naming Project
Gutenberg are removed, which PG's licence page says leaves unrestricted public-domain text.

## Skipped sources and why

See `REVIEW_open_sources.md` ("What was skipped").
