# REVIEW: class packs v1 (Class 10 and 12, open passages)

Builder: `edtech/packs/build_class_pack.py` (`--classes 10,12 --min-score 4`), format of docs/CLASS_PACKS.md.
Output (git-ignored): `data/packs/classes/<pack_id>_v1.pack`, `cbse-10.json`, `bseb-10.json`, `cbse-12.json`,
`bseb-12.json`, `index.json`. Built and reviewed 18 Dec 2026.

## What went in

A mapped open passage (`chunks_by_class.jsonl`) goes in a class + subject pack only when its link there scores
>= 4 and the class fits the passage's level; it is filed under its best topic. Passages are cut at sentence ends
into pieces of <= 180 words, and OpenStax "Learning Objectives" lists are removed. Only sources with show allowed in
edtech/licences.json (OpenStax CC BY, DIKSHA CC BY, Wikipedia / Wikibooks CC BY-SA). There is no NCERT, BSEB or UP
Board text: those sources are not in chunks.jsonl at all.

| pack | size | pieces | documents | topics covered | languages |
|---|---|---|---|---|---|
| both_10_maths | 0.21 MB | 814 | 128 | 16 / 16 | en + hi |
| both_10_science | 0.71 MB | 2,147 | 344 | 24 / 24 | en + hi |
| both_10_social | 0.34 MB | 906 | 126 | 21 / 22 | en + hi |
| both_10_english | 0.09 MB | 220 | 29 | 6 / 10 | en + hi |
| both_10_hindi | 0.08 MB | 177 | 28 | 7 / 11 | hi |
| both_12_physics | 0.09 MB | 279 | 42 | 11 / 17 | en |
| both_12_chemistry | 0.16 MB | 468 | 91 | 8 / 10 | en |
| both_12_biology | 0.14 MB | 404 | 52 | 11 / 15 | en |
| both_12_english | 0.02 MB | 48 | 6 | 3 / 6 | en |
| both_12_maths | 0.01 MB | 17 | 4 | 4 / 13 | en |

Every piece carries src, licence, url and attribution; each pack's credits.jsonl has one row per source document
(title, url, licence and its url, attribution, share_alike), as CC BY and CC BY-SA require. Packs with Wikipedia text
say `share_alike: true`: that text stays CC BY-SA 4.0.

## Read by hand (20 random links per class, seed 7)

- Class 10: 18 of 20 on topic (resistivity -> resistance; hormone -> hormones; ecosystem energy flow -> food chains;
  Pythagorean identity -> trigonometric identities). Wrong: an OpenStax chemistry introduction about rockets filed
  under balancing equations, and a Hindi Wikipedia passage on potassium filed under acids, bases and pH.
- Class 12: 17 of 20 on topic (pollination, lenses, Mendelian inheritance, electric potential). Wrong or weak:
  evolution of seed plants and types of hormones filed under biomolecules; a short-story history under "prose".
- So about 35 of 40 (88%) right at score >= 4, against about 3 in 4 for all links. Many Wikipedia pieces are above
  Class 10 level (resistivity in complicated geometry); the tutor still answers in its own words.

## Gaps (what our own writing must fill)

- Class 12 maths: 17 pieces for 4 of 13 topics. The qwen3 Class 12 maths set (class10_12_qa_v1) is the fix.
- Class 12 has no Hindi pieces at score >= 4 (Hindi Wikipedia rarely matches Class 12 depth).
- English and Hindi language topics are thin; the language set (language_v1) is the fix.
- Bihar Board: every pack is `both`, but the syllabus entries for Bihar are not checked against Bihar sources
  ("close" for English, Hindi and social science).

## Not done yet

Vectors (`vectors.f16`): keyword search only for now. Adding them needs embed.py on the CPU for about 6,000
pieces. Questions (`qa.jsonl`) wait for the reviewed qwen3 sets.
