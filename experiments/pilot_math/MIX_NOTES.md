# What is in the 400M math pilot's mix, and what to change for the 1B decay slice

Read-only analysis of `data/pilot_math/train.u16` (296.0M tokens, `multi32k_digits`) and of the
`data/v2` corpus its general slice was drawn from, 2026-12-15. Question asked: after chat SFT the
pilot drifted on 9 of 144 reasoning items into Hindi film text ("... एक भारतीय एक्शन कॉमेडी फिल्म है,
जो 2019 की ...") and produced a 2,000-digit run; which part of the mix teaches that?

Method (CPU only, no files written except this one): decode random 1024-token windows with
`anulm.bpe.BPE` and classify each EOS-delimited segment with regex heuristics; 400 windows at seed 1
(the examples below) and 4,000 windows at seed 2 (the percentages; the two samples agree within
~2 points). `data/v2/train.u16` was written **source by source** by `experiments/build_v2.py`
(english 0–6.00B, hindi_web 6.00–10.50B, hindi_wiki 10.50–10.57B, python 10.57–11.31B old tokens),
so a file offset gives the source exactly; per-source rates come from 300 windows per source plus
30 random 200k-token blocks (as `build_mix.docs_from_u16` samples) for the two Hindi sources.

## 1. How the pilot shard was built

- Format: raw `uint16`, EOS = 32767 after every document, whole documents shuffled (seed 2026);
  no source tag, so source has to be inferred from the text. Mean document ≈ 850 tokens
  (1.2 EOS per 1024-token window; 38% of windows contain no EOS).
- Tokenizer `data/multi32k_digits.json`: the multi32k merges with digits isolated; 57 digit tokens
  (`0`–`9`, `०`–`९`, each with and without a leading space / newline). "2019" is 4 tokens; a
  space-separated list "49 50 51" is a run of digit tokens too.
- Sources (`meta.json`): FineMath-4+ shard 0 of 64 = 75.0M (25.3%), GSM8K train ×3 = 3.49M (1.2%),
  worked steps = 2.10M (0.7%, 38,066 rows), general = 215.4M (72.8%).
- The general slice: `docs_from_u16` jumps to a uniform random offset in `data/v2/train.u16`,
  takes every whole document (> 8 tokens) in the next 200k tokens, repeats until 210M old tokens
  (~1,050 blocks of ~70 consecutive documents each), decodes with multi32k and re-encodes with the
  digit tokenizer (+2.6% tokens). So the slice inherits v2's **token** proportions, not a chosen
  mix: english (fineweb-edu) 53.0%, hindi_web (fineweb-2 hin_Deva) 39.8%, hindi_wiki 0.58%,
  python 6.6%. Expected Hindi Wikipedia in the slice: ~6 blocks ≈ 1.2M tokens (Poisson, so
  anywhere between 0.2M and 2.5M).

## 2. What the pilot's training windows contain

4,000 windows × 1024 tokens, seed 2 (4.09M tokens, 9,191 segments). "wins" = windows whose largest
segment has that class; "tokens" = exact segment token counts. Digit% = share of the 57 digit
tokens. Film≥1 = segments with at least one hit of the film regex (section 5).

| class | windows | tokens | digit% | film≥1 segs | what it is |
|---|---|---|---|---|---|
| other_en (English web prose) | 34.7% | 34.0% | 4.5% | 0 | fineweb-edu: history, nature, local news, health |
| math_prose (FineMath body) | 32.5% | 30.3% | 12.0% | 5 | textbook/forum math, LaTeX, worked exercises |
| other_hi (Hindi web prose) | 14.2% | 15.4% | 2.3% | 118 of 1,800 | fineweb-2: health, religion, lifestyle, stories |
| hi_news (Hindi news) | 7.8% | 7.6% | 2.6% | 33 of 689 | पुलिस / सरकार / मुख्यमंत्री reporting |
| personal_prose (1st/2nd person) | 5.0% | 5.1% | 1.8% | 8 | blogs, poems, listings; includes adult stories |
| code | 2.4% | 2.6% | 6.0% | 0 | Python files; OpenCodeInstruct tasks |
| math_qa (GSM8K / worked steps) | 0.3% | 2.0% | 26.0% | 1 | `Question:`/`Answer:`, `Sawaal:`/`Jawaab:` |
| hi_film (Hindi film / Bollywood) | 1.4% | 1.5% | 2.3% | 147 of 148 | film news, star gossip, Wikipedia film leads |
| fm_boiler (math page chrome) | 0.9% | 0.8% | 10.7% | 0 | menus, "Read More", tables of `\|\|` |
| wiki_like (encyclopaedic, non-film) | 0.3% | 0.2% | 8.5% | 0 | "X is a town in ... census", "एक प्रकार की ..." |
| web_boiler (non-math chrome) | 0.2% | 0.2% | 2.0% | 0 | login/share/subscribe text |
| dialog, other_mixed | 0.2% | 0.2% | – | 1 | |

Language by tokens: English 70.0%, Hindi 29.8%, mixed 0.2% (expected from v2 shares: Hindi 29.4%).
The 400-window seed-1 sample gives the same picture (other_en 35.8%, math_prose 28.6%, other_hi
15.7%, hi_news 5.7%, personal 4.8%, code 4.1%, hi_film 2.0%, math_qa 1.7%, fm_boiler 0.4%).

Caveats: regex classes, not labels. `math_prose` (30–31% with fm_boiler) is a little above
FineMath's 25.3% because ~1.2 points are OpenCodeInstruct problem statements from the python
source ("Write a function that counts ...") and ~0.8 points are fineweb-edu science; conversely
FineMath pages with little math fall into other_en. Measured code (2.6–4.1%) is correspondingly
below the expected 4.8%.

Two short examples per class (seed-1 sample, whitespace collapsed):

- other_en: "Today, we continue our citywide tour of Newark Cemeteries. Fairmount Cemetery, founded
  in the fall of 1853, is Newark's largest cemetery." / "Patagial Tags and Satellite Tracking.
  Follow our tagged and tracked vultures with us as they travel around southern Africa."
- math_prose: "Bairstow Method. This is another iterative method to find the roots of any polynomial
  equation Pn(x) = 0 given in the form xn + a1 xn-1 + ..." / "# A Rocket + air resistence 1. May 4,
  2012 ### BitterX Because this is not a 'formal' question I won't use the template." (Physics
  Forums thread, chrome included)
- other_hi: "मुँहासे त्वचा संबंधी रोग है जो काफी परेशान करती है। मुँहासे की समस्या 17-21 की उम्र में अधिक देखने को
  मिलती है" / "परंपरागत रूप से सर्दियों के दौरान छुट्टियों के मौसम के दौरान स्वाद लिया जाता है, खिली हुई शराब आपको
  गर्म रखने के लिए ..."
- hi_news: "लोकसभा में कार्यवाही के दौरान आज एक शख्स ने दर्शक दीर्घा से हॉल में छलांग करने की कोशिश की." /
  "कर्तव्यनिष्ठ पुलिस अधिकारी लाइन हाजिर, अपराधियों पर रहम कानून व्यवस्था पर लगा सवालिया निशान"
- personal_prose: "The Guest House. This being human is a guest house. Every morning a new arrival."
  / "दोस्तों अगर आपकी रुचि कंप्यूटर, टेक्नोलॉजी और हैकिंग के क्षेत्र में भी है तो आप भी हैकिंग फिल्में देखना बहुत पसंद
  करेंगे" (one of the 17 seed-1 segments in this class is an explicit Hindi sex story; see §4)
- code: "class Node: def __init__(self, data): self.data = data self.next = None class LinkedList:"
  / "# marshall007/rethinkdb/external/gtest_1.6.0/test/gtest_xml_output_unittest.py #!/usr/bin/env
  python # Copyright 2006, Google Inc."
- math_qa: "Question: Kavya buys 8 notebooks at 15 rupees each and a bag for 45 rupees. What is the
  total? Answer: 8 x 15 = 120, and 120 + 45 = 165. The total is 165 rupees" / "Sawaal: 1120 rupaye
  mein se Suresh ne 25 aur 45 rupaye diye. Ab kitne bache? Jawaab: 1120 - 25 - 45 = 1050."
- hi_film: "बॉलीवुड अभिनेत्री कंगना राणावत अक्सर अपने बेबाक बयानों और अंदाज़ों के लिए पहचानी जाती है। हाल ही में ..."
  (gossip news, the common case) / "माचिस गुलज़ार द्वारा निर्देशित 1996 की एक हिन्दी फ़िल्म है, जिसके निर्माता
  आर.वी पंडित हैं। ओम पुरी, तब्बू, ..." and "द बोन कलेक्टर () १९९९ में बनी थ्रिलर फ़िल्म है जिसमें डेंज़ल वॉशिंगटन और
  एंजेलिना जोली मुख्य भूमिका में है" (the Wikipedia lead form the SFT model drifted into; both found
  inside the pilot shard)
- fm_boiler: "|Binding||Border||Initials||Script||Coat of Arms||Folio 1r||Folio 1r||Folio 82v|" /
  "... such that the sum of no two integersâ€¦ Read More Given an array A[], the task is to count"
- wiki_like: "Fair Haven is a town in Rutland County, Vermont, United States. The population was
  2,928 at the 2000 census." / "कारजैकिंग एक प्रकार की डकैती है जिसमें एक वाहन को चुरा लिया जाता है।"
- web_boiler: "|पैन||परमानेंट अकाउंट नंबर इनकम टैक्स डिपार्टमेंट(आयकर विभाग) द्वारा जारी एक 10 अक्षरों का ..." /
  a dye-ink-vs-pigment-ink page carrying 15 share/subscribe/comment tokens.

### Hindi in particular

- Of Hindi tokens: 11.4% sit in segments with ≥1 film-regex hit (3.4% of all tokens ≈ 10M in the
  shard), 4.9% with ≥3 hits (1.45% ≈ 4.3M), 0.84% in segments with a **Wikipedia-style film
  lead** ("... की एक हिन्दी फ़िल्म है, जो/जिसके ...", 0.25% of all ≈ 0.7M tokens). The lead form is
  rare but present; the bulk of film text is entertainment news.
- Numbers pull towards film text: among Hindi segments containing a 4-digit year (1500–2029), 13%
  mention film and 7% are hi_film, against 8% and 4% for Hindi segments without a year.
- Hindi **math** in the pilot: math_qa is 78% English, 12% Hindi, 10% Hinglish by tokens, so
  Hindi+Hinglish math ≈ 0.44% of the shard ≈ 1.3M tokens against ≈ 88M tokens of Hindi web/news/
  film/adult prose, a 1:68 ratio. FineMath and GSM8K are English only. A Hindi question with
  numbers therefore lands almost entirely in the Hindi web prior, where years, "है, जो" and film
  vocabulary co-occur. This, not Hindi Wikipedia volume, is the mechanism behind the 9 drifted items.

## 3. Digits and loops in the training data

Per-class digit share is in the table above (math_qa 26%, math_prose 12%, fm_boiler 11%, English
web 4.5%, Hindi web 2.3%); overall 6.3% (seed 1) to 6.6% (seed 2) of tokens are digit tokens.

| measurement (4,000 windows) | value |
|---|---|
| longest run of one identical token | 34 (seed 1: 28 × `\xa0`, 25 × ` *`, 18 × `****`, 15 × `0`) |
| windows with an identical-token run ≥ 8 / ≥ 16 | 1.5% / 0.5% |
| longest run of digit tokens (lists count) | 306 tokens; windows with ≥ 12: 3.5%, ≥ 20: 1.3% |
| longest single number (no spaces) | 107 digits; windows with a number ≥ 12 digits: 1.8% (two thirds FineMath), ≥ 16: 0.95%, ≥ 20: 0.4% |
| windows with digit-token density ≥ 30% | 1.9% |
| windows with an 8-gram repeated ≥ 3× | 34% (34% even after dropping 8-grams of < 3 distinct tokens) |
| … by class | math_prose 57%, code 69%, fm_boiler 63%, English web 19%, Hindi web 22%, hi_film 28% |
| windows with a non-trivial 8-gram repeated ≥ 5× | 13.2% of all; 24% of FineMath-like windows |
| windows with a line (≥ 15 chars) occurring twice | math_prose 23%, fm_boiler 29%, code 69%, English web 5% |
| FineMath-like windows: chrome lines (menus, "Posted by", dates, `### user`) | 20.5% of lines but 2.8% of characters; 12% of windows carry forum chrome; 2% repeat their `# title` |
| junk LaTeX (`\phantom{\rule{0.277em}{0ex}}`) | ~1% of math_prose windows |

What the long numbers are: number-property pages ("Exponentiation n² 156575169 1959225089697
24515783547378561 306765999528347933793 ### Nth Root"), base-conversion tables ("Binary
10000111101110100001"), spreadsheet dumps ("49 50 51 52 ... 70"), Gray-code outputs, digits of
constants (γ to 26 places). The most repeated 8-grams are unit-conversion tables ("Kilometer/Second
Squared" × 34 in one window), dotted leaders, star rules and the `\phantom{\rule` junk. So yes:
long digit continuations and verbatim loops are in-distribution, concentrated in ~2% (long numbers)
and ~13% (table loops) of windows, almost all from FineMath; the digit tokenizer makes every such
number a long run of near-uniform tokens.

## 4. The general slice's sources (data/v2)

200 token-weighted random documents from the whole of `data/v2/train.u16`, attributed by offset:
english 109 docs / 62.3% of tokens, hindi_web 79 / 35.2%, python 10 / 2.1%, hindi_wiki 2 / 0.3%
(expected 53.1 / 39.8 / 6.6 / 0.58%). Hindi Wikipedia is **not** over-represented in the slice; it
is the smallest source, ~1.4% of the Hindi tokens.

300 windows × 1024 old tokens per source, same classifier:

| source | film≥1 | film≥3 | Wikipedia film lead | hi_film class | other classes | years / window | "है, जो" / window |
|---|---|---|---|---|---|---|---|
| english | 0 | 0 | 0 | 0 | other_en 276, personal 14, math 6, chrome 3 | 4.1 | 0 |
| hindi_web | 64 (21%) | 33 (11%) | 7 (2.3%) | 15 (5%) | other_hi 143, hi_news 100, personal 23, wiki_like 7 | 1.7 | 0.14 |
| hindi_wiki | 74 (25%) | 54 (18%) | 24 (8%) | 36 (12%) | other_hi 152, wiki_like 56, hi_news 27, math 21 | 6.1 | 0.32 |
| python | 0 | 0 | 0 | 0 | code 191, math_prose 73 (instruct tasks), other_en 34 | 0.7 | 0 |

Document level, 30 random 200k-token blocks per Hindi source (9,386 and 9,031 documents):

| | hindi_web, % tokens / % docs | hindi_wiki, % tokens / % docs |
|---|---|---|
| film regex ≥ 3 hits | 8.4 / 7.6 | 19.3 / 7.3 |
| film density ≥ 1 per 1,000 chars | 7.4 / 9.0 | 7.4 / 8.4 |
| film density ≥ 0.5 per 1,000 chars | 10.0 / 11.4 | 10.5 / 9.5 |
| Wikipedia film lead pattern | 1.5 / 1.0 | 6.7 / 3.3 (302 docs, mean 1,299 tokens = 2× average) |
| biography lead (जन्म + year + भारतीय + role) | 0.4 / 0.1 | 4.9 / 3.1 |
| news markers ≥ 4 | 42.9 / 37.7 | 38.6 / 9.0 |
| contains a 4-digit year | 48.0 / 38.1 | 71.5 / 49.3 |
| adult regex ≥ 2 hits | 2.3 / 0.8 | – |
| film+entertainment filter (§5 F1) | 12.9 / 13.1 | ~12 / ~10 |
| film share per 200k block | 3–13%, median 7%, no block > 50% | 0–18%, median 7% |

Readings:
- Within Hindi Wikipedia, film articles are over-represented by **token** weight (7% of articles,
  19% of tokens: film pages are long, village and species stubs short), and 8% of its windows carry
  the exact "X 2019 की ... फ़िल्म है, जो ..." lead. But at 0.58% of v2 it contributes only ≈ 0.1% of the
  general slice as film text and ≈ 0.04% as film leads.
- fineweb-2 Hindi carries ~30× more film text by volume (0.398 × 8.4% ≈ 3.3% of the general slice
  ≈ 7M tokens, plus ≈ 1.3M tokens of Wikipedia-style leads from mirrors and film databases), and is
  43% news by tokens. It is the source of the pilot's film prior; Hindi Wikipedia only sharpens the
  "है, जो" form.
- Block sampling (~70 consecutive documents per jump) does not amplify this: per-block film shares
  vary 3–13% in hindi_web and 0–18% in hindi_wiki, nowhere near a site-level pile-up.
- fineweb-2 Hindi also contains explicit adult stories (2.3% of its tokens, ≈ 2M tokens in the
  pilot) and ≈ 1% page chrome; fineweb-edu English is clean (0 film, 1% chrome).

## 5. Recommendations for the 1B math decay slice

Filters below are Python `re` patterns applied to the decoded document text before re-encoding,
with hit rates measured above; a document is dropped when the rule fires.

1. **Filter the Hindi general slice, do not drop it.**
   - F1 film / entertainment (drops 12.9% of hindi_web tokens, ~12% of hindi_wiki tokens; ≈ 11M
     of the pilot's 87M Hindi tokens):
     `FILM = r"फ़?िल्म|सिनेमा|बॉलीवुड|बॉलीवूड|बॉलिवुड|निर्देशक|निर्देशन|निर्देशित|अभिनेता|अभिनेत्री|अभिनीत|पटकथा|बॉक्स ?ऑफ़?िस|ब्लॉकबस्टर|ट्रेलर"`
     drop if `len(findall(FILM)) * 1000 / len(text) >= 1`, or ≥ 5 hits of
     `ENT = r"अभिनेत्री|अभिनेता|एक्टर|एक्ट्रेस|स्टार|सेलिब्रिटी|टीवी शो|सीरियल|गाना|गाने|एल्बम|आईपीएल|क्रिकेट|खिलाड़ी|मैच|बिग बॉस|भोजपुरी"`,
     or any match of the lead pattern
     `LEAD = r"(भारतीय|हिन्दी|हिंदी|तमिल|तेलुगु|मलयालम|कन्नड़|बंगाली|मराठी|पंजाबी|भोजपुरी)[^।\n]{0,80}फ़?िल्म है|\b(1[89]|20)\d\d (की|में) (एक )?(भारतीय|हिन्दी|हिंदी|बॉलीवुड|तमिल|तेलुगु)[^।\n]{0,80}फ़?िल्म|फ़?िल्म है,? (जो|जिस)|एक भारतीय [^।\n]{0,60}फ़?िल्म है|द्वारा निर्देशित|मुख्य भूमिका(ओं)? में"`.
     For Hindi Wikipedia also drop biography leads: `r"\(जन्म|जन्म[^।\n]{0,60}(1[89]|20)\d\d"` together
     with `भारतीय` and a role word (4.9% of its tokens); what remains (geography, science, history,
     56% of its tokens carry encyclopaedic markers) is the cleanest Hindi expository text in v2 and
     can be kept at its natural weight.
   - F2 adult (2.3% of hindi_web tokens): drop on ≥ 2 hits of
     `r"चूत|लंड|चुदाई|चोद|सेक्सी|सेक्स कहानी|चुद|गांड|बूब्स|नंगी|नंगा|हस्तमैथुन|पोर्न|xxx|sex story|सेक्स स्टोरी"`.
   - F3 chrome: drop documents with ≥ 12 `||` or ≥ 8 chrome words
     (`click here|sign in|log in|subscribe|privacy policy|cookies|all rights reserved|share this|posted by|read more|...`)
     at ≥ 3.5 per 1,000 chars (~1% of tokens in both languages).
   - Optional cap: news is 43% of Hindi web tokens; capping `hi_news`-classified documents (≥ 4 of
     `नई दिल्ली|संवाददाता|पुलिस|सरकार|मुख्यमंत्री|प्रधानमंत्री|कांग्रेस|भाजपा|रिपोर्ट|खबर|थाना|आरोपी|घटना|विधायक|सांसद|अधिकारी|बैठक`)
     at one third of the Hindi slice would make room for expository Hindi without dropping a source.
   - Yield: of the pilot's 215M general tokens (English 114M, Hindi 87M, Python 14M) a cleaned
     slice keeps ≈ 113M + 73M + 14M ≈ **200M (93%)**; with Hindi capped at one third of general,
     ≈ 187M. v2 has 11.3B tokens, so a larger decay slice can be drawn with the same rules at the
     same hit rates.

2. **Rebalance math vs general, and give Hindi its own math.** The pilot was 28% math / 72% general
   with Hindi math at 0.44% of tokens. For the decay slice: ~55% math (FineMath-4+ 40–45%, QA /
   worked solutions 10–15%), ~45% general (English fineweb-edu ≈ 25%, Hindi filtered ≈ 12–15%,
   Python ≈ 5%). Inside the math share put Hindi + Hinglish word problems at ≥ 5% of the whole
   slice (GSM8K-Hi or translated GSM8K / MathQA once licensed, worked steps in Hindi, every solution
   ending in a final-answer line), so that Hindi-with-numbers has a math continuation at least as
   likely as a film one (today 1:68 against). FineMath-4+ has 64 shards of ≥ 75M tokens each; the
   pilot used one, so volume is not the constraint. Keep GSM8K at ×1–×2 once other QA data exists
   (×3 of 7.5k problems inside 0.3B tokens is memorisation territory and feeds question echoing).

3. **Clean FineMath for loops and digit runs rather than deduplicating headers.**
   - Drop documents containing a single number ≥ 20 digits (`r"\d{20,}"`) or with digit-token
     density ≥ 30% (together ~2% of FineMath-like windows: factor tables, base conversions,
     spreadsheet dumps, digit expansions) — these are what a 2,000-digit zero run imitates.
   - Drop documents where any 8-token n-gram with ≥ 3 distinct tokens repeats ≥ 8 times, or where
     the same line (≥ 15 chars) occurs ≥ 3 times (unit-conversion tables, dotted leaders;
     ≥ 5× hits 24% of FineMath-like windows, so start strict at ≥ 8× and inspect).
   - Strip chrome lines (dates `^\d+\. \w{3} \d+, \d{4}$`, `^### user$`, `Posted by|Reply|Share|
     Related|Read More|comments|views`) and `\phantom{\rule...}` junk: 20% of lines but only 2.8% of
     characters, so expect a small effect; header dedupe alone touches 2% of windows and is not
     worth a pass on its own.
   - Hold out by document as now (2%); apply the same digit-run and loop rules to the held-out set
     so bits/byte stays comparable.

4. **Decoding guard stays necessary** (RESULTS.md): a repetition penalty or hard cap on digit-token
   runs at inference, since even a cleaned corpus has 1% of windows with ≥ 16-digit numbers and
   mathematics legitimately needs 10–12-digit ones.

### Short version

The drift comes from the Hindi half of the general slice (fineweb-2 Hindi: 12–13% film/
entertainment, 43% news, 2% adult, 0.6% of it Wikipedia-style film leads) meeting a pilot that has
1.3M tokens of Hindi math against 88M of Hindi prose; Hindi Wikipedia itself is 0.3–0.6% of the slice
and not the volume source, though its film pages (19% of its tokens) carry the exact "है, जो" lead.
Long digit runs and verbatim loops are in-distribution via FineMath tables (1.8% of windows have a
≥ 12-digit number, 13% a heavily repeated 8-gram). Filter the Hindi slice (−13% film/ent, −2% adult),
cut general from 72% to ~45% with Hindi math at ≥ 5%, and drop FineMath documents with ≥ 20-digit
numbers or ≥ 8× repeated n-grams.
