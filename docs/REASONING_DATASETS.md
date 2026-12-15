# Reasoning and math datasets: Hindi, Hinglish and English (shortlist, 2026-12-15)

A reading-only survey. Nothing here was downloaded: every number comes from the Hugging Face dataset card,
the Hub API (`/api/datasets/<id>`), the dataset viewer (`datasets-server` `/size`, `/rows`, `/filter`), a
paper, or a GitHub README, all read on 2026-12-15. Target: step-by-step reasoning for a 400M-1B bilingual
model, on top of what is already in `datasets/registry.json` and `experiments/pilot_math/REVIEW.md`.

**Already held (not repeated below):** GSM8K (train; test eval-only), Orca-Math 200k (English) and
GenVRadmin Orca-Math Hindi, therajasekhar/gsm8k-indic and bingbangboom/gsm8k-hindi (train; tests eval-only),
nvidia/GSM8K-Hi and ai4bharat/indic-gsm8k (eval-only), FineMath-4plus, ai4bharat/indic-align, Aya dataset,
own `reasoning` and `multistep` template sets.

**Gaps this list tries to fill:** (1) Hindi word problems that are not one more translation of GSM8K/Orca;
(2) Hinglish (romanised Hindi) reasoning; (3) logical/commonsense reasoning in Hindi, not just arithmetic;
(4) multi-step instruction following; (5) Hindi and Hinglish evals beyond GSM8K.

How to read the columns:

- **Tokens** are rough: English bytes/4; for Hindi the card's own count where it has one (Nemotron uses the
  Gemma-4 tokenizer; `multi32k_digits` will give a different, probably higher, count for Devanagari).
- **MT** = machine-translated, **HW** = human-written, **LLM** = synthetic from a named model.
- **Generator terms**: the repository already records whose model wrote the text (`docs/DATASETS.md` notes
  Llama 2 outputs in `anudesh` and refuses Claude outputs). The same flag is kept here: OpenAI outputs
  (GPT-3.5/4/4o; Orca-Math, which is already used, is in this class), Llama 3.1 outputs (the Llama 3.1
  licence asks that a model trained on its outputs and distributed carry "Llama" at the start of its name),
  Mistral Large outputs (Mistral Research Licence), and Claude outputs (refused by this project).
- **Leak check**: the registry's existing check (GSM8K test, the five Hindi GSM8K tests). MGSM has no Hindi
  (see the eval section); its English items are 250 GSM8K-test problems, so the GSM8K-test check already
  covers MGSM-en.

---

## 1. Recommended (permissive licence, fills a gap)

| # | dataset | size | lang | origin | licence (as on the card) | gap filled | contamination | notes |
|---|---|---|---|---|---|---|---|---|
| R1 | [`nvidia/Nemotron-Pretraining-Indic-Specialized-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Indic-Specialized-v1), config **`hi-Latn-IN`** | 2,357,646 rows, 3.8B output tokens (Gemma-4 tok.), 23.0 GB parquet | **Hinglish** (romanised Hindi) | MT + LLM rewrite: English Nemotron-Specialized (Qwen3, DeepSeek-R1, gpt-oss outputs) translated and romanised with Gemma-4-31B (Apache-2.0), auto-scored, rows < 75/100 dropped | card `license: other` = per-record source terms: **CC-BY-4.0** for Math-Textbooks, STEM-SFT, RQA, InfiniByte, and all of Specialized-v1.1 (Formal-Logic, Multiple-Choice, Economics, Code-Concepts, Algorithmic); **CC-BY-SA-4.0 + GFDL** for Wiki-Rewrite and Scientific-Coding. "Ready for commercial use" | **the only large Hinglish reasoning source found**: maths textbook sections, STEM Q&A with worked answers, formal logic, MCQ with reasoning | not stated on the card; STEM-SFT may contain GSM8K-like problems: run the leak check on `text` and on `source_text` | Take a slice (~300M tokens), not the whole: filter `_source_config` to Math-Textbooks, STEM-SFT, Formal-Logic, Multiple-Choice, short RQA; **drop Wiki-Rewrite and Scientific-Coding** (share-alike/GFDL; the first rows of `hi-Latn-IN` are Wiki-Rewrite). Content is mostly undergraduate-plus STEM, long; romanisation is natural ("Tennessee ka Chattanooga shehar ... ek pramukh rail kendra tha"). Shards mix sources, so filtering needs the `_source_config` column after download (~6 bytes parquet per output token, ~2 GB for 300M tokens) |
| R2 | same dataset, config **`hi-Deva-IN`** | 12,041,387 rows, 17.4B output tokens, 84.9 GB parquet | Hindi (Devanagari) | as R1 (translation + rewrite, no romanisation) | as R1 | Hindi maths/STEM/logic prose at scale; the pilot mix had Hindi word problems at 0.44% against 30% Hindi prose (`MIX_NOTES.md`) | as R1 | Slice ~500M tokens for the decay/mid-training phase (~2.5 GB parquet). Same source filter |
| R3 | [`CohereLabs/aya_collection`](https://huggingface.co/datasets/CohereLabs/aya_collection) `translated_flan_cot`, rows with `language == "hin"` (easier: the `hindi` config of [`CohereLabs/aya_collection_language_split`](https://huggingface.co/datasets/CohereLabs/aya_collection_language_split), 4.38M rows / 1.94 GB, filtered on `dataset_name`) | ~109k Hindi rows (estimate: 11,029,200 rows / 101 languages; the viewer's language filter was still indexing), ~20M tokens | Hindi | MT (NLLB-3.3B) of the Flan 2022 CoT submix | Apache-2.0 (collection); upstream parts MIT/Apache/CC-BY-SA | **Hindi commonsense and logical CoT**: StrategyQA, CommonsenseQA/ECQA, QASC, CREAK, Sense-Making, e-SNLI, AQuA rationales, GSM8K-train CoT | contains **GSM8K train** CoT (no test), StrategyQA/CSQA train; drop or dedupe the GSM8K part against `hindi_math`; run the Hindi near-dup check against the Hindi GSM8K tests | NLLB translation of short rationales is uneven; filter by length ratio and digit preservation (numbers must survive translation). NLLB-3.3B weights are CC-BY-NC; Cohere releases the translations as Apache-2.0: note in PROVENANCE |
| R4 | same, `translated_piqa`, Hindi | 16,113 rows (viewer filter), ~1.5M tokens | Hindi | MT (NLLB) | Apache-2.0 (PIQA: AFL-3.0) | physical commonsense in Hindi | none known | small; option format, no rationale |
| R5 | [`nvidia/Nemotron-Personas-India`](https://huggingface.co/datasets/nvidia/Nemotron-Personas-India) | 3,000,000 personas, 9.6 GB parquet | English, Hindi (Devanagari and Latin) | LLM, grounded in Indian census-style distributions | CC-BY-4.0 | **seed, not training text**: Indian names, jobs, places for generating native Hindi/Hinglish word problems with a local Apache model (as `multistep` already does with qwen3) instead of translating GSM8K again | n/a | 0 tokens counted; read only the columns needed |
| R6 | [`meta-math/MetaMathQA`](https://huggingface.co/datasets/meta-math/MetaMathQA), GSM-derived types only (`GSM_Rephrased`, `GSM_SV`, `GSM_FOBAR`, `GSM_AnsAug`) | 395,000 rows total (240k GSM-derived), ~90M tokens total, ~50M for the GSM part; 186 MB parquet | English | LLM (GPT-3.5) augmentation of GSM8K/MATH **train** | MIT | backward reasoning ("if the answer is 18, what is x?") and rephrasings; SmolLM2 used a 50k sample | built from train only; still run the 13-gram GSM8K-test check. **Skip the MATH types** if indic-math-500 (MATH-500) is used as eval | OpenAI-output terms (same class as Orca-Math) |
| R7 | [`TinyGSM/TinyGSM`](https://huggingface.co/datasets/TinyGSM/TinyGSM) | 11,846,109 rows, 3.75 GB parquet, ~1.9B tokens; take 1M rows (~160M tokens, ~0.3 GB) | English | LLM (GPT-3.5), **Python-function solutions** | MIT | made for small models: a 1.3B generator + verifier pair reached 81.5% GSM8K (paper) | **paper/abstract does not state GSM8K-test decontamination**: run the 13-gram check before any use | answers as code, not prose: use as a "compute" variant, or convert the code to "Answer: N" lines by running it in a sandbox. OpenAI-output terms |
| R8 | [`nvidia/OpenMathInstruct-2`](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2), `train_1M` split, `problem_source in {gsm8k, augmented_gsm8k}` | train 14M rows (train_1M/2M/5M subsets), 12.6 GB parquet all splits; the GSM share is not given on the card, ≤150M tokens expected from `train_1M` | English | LLM (Llama-3.1-405B-Instruct); new problems' answers by majority vote | CC-BY-4.0 | clean, short CoT ending in a boxed answer; new GSM-style problems (not only rephrasings) | NVIDIA ships a contamination explorer against GSM8K/MATH/AMC/AIME/Omni-MATH; the card describes no removal method: run our check | **Llama 3.1 naming condition** on models trained from its outputs: owner's call. Drop `math`/`augmented_math` if MATH-500 is an eval |
| R9 | [`deepmind/aqua_rat`](https://huggingface.co/datasets/deepmind/aqua_rat) `raw` | 97,975 rows (97,467 train / 254 dev / 254 test), 52 MB parquet both configs, ~15M tokens | English | **HW** (GMAT/GRE-style problems with human rationales, crowd-expanded) | Apache-2.0 | algebra/ratio/percentage word problems with written rationales, multiple choice | AQuA test is its own eval; no GSM8K overlap known | noisy rationales (some wrong); filter rationales that do not end in the chosen option |
| R10 | [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) `smol-constraints` (and optionally [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), the mix used for SmolLM2-135M/360M) | 36,236 rows, ~10M tokens | English | LLM (distilabel; model per subset in the SmolLM2 paper) | Apache-2.0 for the new subsets (smol-constraints, smol-magpie-ultra, smol-rewrite, smol-summarize); other subsets keep their source licences | **multi-step instruction following** with verifiable constraints (sentence counts, keywords, formats) | decontaminated against IFEval (card) | confirm the generator of smol-constraints in the SmolLM2 paper before use; smol-magpie-ultra is Llama-3.1-405B output (Llama condition) |

**Eval-only items that belong in the recommended set** (no training, add to the leak check):

| dataset | rows (Hindi) | lang | licence | what it adds |
|---|---|---|---|---|
| [`sarvamai/gsm8k-indic`](https://huggingface.co/datasets/sarvamai/gsm8k-indic) configs `hi`, **`hi_roman`** | 1,319 each | Hindi, **Hinglish** | **none on card** (GSM8K is MIT) | the only Hinglish GSM8K test found; same problems as GSM8K test, so the leak check must add its Hindi and romanised text |
| [`ai4bharat/indic-math-500`](https://huggingface.co/datasets/ai4bharat/indic-math-500) | 500 (one row, 14 languages + romanisations) | Hindi + romanised Hindi | Apache-2.0 | harder maths (MATH-500), LLM-translated with partial human review; romanised columns give a Hinglish MATH eval |
| [`ai4bharat/IndicIFEval`](https://huggingface.co/datasets/ai4bharat/IndicIFEval) | 24,538 rows over 15 languages (two tracks: `-trans`, `-ground`) | Hindi | CC-BY-4.0 | Hindi instruction-following with rule-based checks |
| [`ai4bharat/IndicIFBench`](https://huggingface.co/datasets/ai4bharat/IndicIFBench) `hi`, **`hi_roman`** | 282 + 282 | Hindi, **Hinglish** | ODC-BY | Hinglish instruction following |
| [`nvidia/IFEval-Hi`](https://huggingface.co/datasets/nvidia/IFEval-Hi), [`nvidia/MT-Bench-Hi`](https://huggingface.co/datasets/nvidia/MT-Bench-Hi) | 848 / 200 | Hindi | CC-BY-4.0 | companions of GSM8K-Hi, already eval-only in spirit |
| [`ai4bharat/IndicCOPA`](https://huggingface.co/datasets/ai4bharat/IndicCOPA) | XCOPA-sized (test 500 + val 100 per language) | Hindi | CC-BY-4.0, expert translation | causal commonsense in Hindi |
| [`ai4bharat/indic-arc-challenge`](https://huggingface.co/datasets/ai4bharat/indic-arc-challenge) | 1,172 | Hindi | CC-BY-SA-4.0 | science reasoning MCQ |
| [HAWP](https://github.com/hellomasaya/hawp) (LREC 2022) | 2,336 | Hindi | **no licence file** | the only **human-written** Hindi word problems found (Hindi-medium teachers, grades 1-6, part translated); equations, no worked steps; eval-only until the authors grant a licence |

---

## 2. Maybe (useful, but a licence, quality or fit question is open)

| dataset | size | lang | origin | licence | gap | open question |
|---|---|---|---|---|---|---|
| [`dnyanesh/HindiMathQuest`](https://huggingface.co/datasets/dnyanesh/HindiMathQuest) | 100k-1M rows; author reports 89.7M tokens "mixed" + 13.1M pure Hindi | Hindi, Hindi-English mix | not stated (author says manually verified by native speakers) | Apache-2.0 | Hindi maths incl. logic and exam-style | **gated** (accepting the gate shares contact details: owner's action); generator and contamination unknown; could not inspect rows |
| [`adi-kmt/hindi-hinglish-cot`](https://huggingface.co/datasets/adi-kmt/hindi-hinglish-cot) (= [`Ornaments/cot-hindi-hinglish`](https://huggingface.co/datasets/Ornaments/cot-hindi-hinglish), gated; [`Subh775/formatted-hindi-hinglish-cot`](https://huggingface.co/datasets/Subh775/formatted-hindi-hinglish-cot) is a reformat with `<think>` removed) | 60,097 rows, ~35M tokens | Hinglish (and Hindi) | LLM, generator not stated | **none** on the upstream cards (Subh775 claims Apache-2.0 for a reformat of unlicensed data) | Hinglish CoT with `<think>` traces | licence and generator unknown; topics are advanced essays (game theory etc.), long for a 400M model |
| [`BhabhaAI/orca-math-word-problems-200k-hindi-filtered`](https://huggingface.co/datasets/BhabhaAI/orca-math-word-problems-200k-hindi-filtered) | 188,943 rows, 96 MB parquet, ~45M tokens | Hindi | MT of Orca-Math (GPT-4) | MIT | a **second translation** of the Orca problems already held via GenVRadmin | same problems as GenVRadmin: no new reasoning; useful only to cross-check translations or replace rows where GenVRadmin's answer derivation fails |
| [`microsoft/orca-agentinstruct-1M-v1`](https://huggingface.co/datasets/microsoft/orca-agentinstruct-1M-v1) splits `analytical_reasoning` (25k), `brain_teaser` (50k), `fermi` (25k), `mcq` (100k), `fs_cot_flow` (25k) | 225k rows of 1.05M, ~150M tokens | English | LLM (GPT-4) | CDLA-Permissive-2.0 | logic puzzles, estimation, multi-step instructions | no decontamination described; OpenAI-output terms; verbose answers |
| [`AI-MO/NuminaMath-CoT`](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT) | ~860k rows | English | problems from exams/forums, CoT by GPT-4o | Apache-2.0 | harder maths | mostly above a 400M model's level; includes `orca_math` and `gsm8k` sources (duplicates of what is held); OpenAI-output terms |
| [`allenai/tulu-3-sft-personas-instruction-following`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | 29,980 rows, 39 MB | English | LLM, generator **not named on card** | ODC-BY | constraint following | check the Tulu 3 paper for the generator; if any Claude output is in it, it is out under this project's rule |
| [`allenai/tulu-3-sft-personas-math-grade`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-math-grade) | 49,980 rows, 52 MB | English | LLM, generator not named on card | **not stated on card** (Tulu 3 family is ODC-BY) | persona-flavoured grade-school maths | licence and generator to confirm; no GSM8K decontamination note |
| [`ai4bharat/ai2_arc-hi`](https://huggingface.co/datasets/ai4bharat/ai2_arc-hi) train splits only | 4,417 rows all splits | Hindi | MT (IndicTrans2) | CC-BY-SA-4.0 | Hindi science MCQ | share-alike; small; its test splits overlap the ARC evals above (train only, if at all) |
| [`Divyanshu/indicxnli`](https://huggingface.co/datasets/Divyanshu/indicxnli) `hi` train | ~392k pairs | Hindi | MT (IndicTrans) of XNLI/MNLI | CC0-1.0 | Hindi entailment | classification, no reasoning steps; good only as a small auxiliary task |
| [`sarvamai/samvaad-hi-v1`](https://huggingface.co/datasets/sarvamai/samvaad-hi-v1) | 101,476 conversations, 203 MB | Hindi, English, Hinglish | LLM, Indic context | Apache-2.0 | Hinglish register in chat | not reasoning; generator not stated |
| [`ai4bharat/indic-instruct-data-v0.1`](https://huggingface.co/datasets/ai4bharat/indic-instruct-data-v0.1) `flan_v2` hi | 67,463 rows | Hindi | MT (IndicTrans2), back-translation chrF stored | no licence on card ("per subset") | Hindi Flan tasks incl. some reasoning | already used for `ckpt_chat_v4/v5`; overlaps R3; `lm_sys` and `anudesh` subsets have restrictive/Llama-2 terms |
| [`ChilleD/StrategyQA`](https://huggingface.co/datasets/ChilleD/StrategyQA), [`tau/commonsense_qa`](https://huggingface.co/datasets/tau/commonsense_qa) | 2,290 / 12,102 | English | HW | MIT / MIT | implicit multi-hop and commonsense | already inside Flan CoT (R3) in Hindi; use the English originals only as the parallel side |
| [`allenai/math_qa`](https://huggingface.co/datasets/allenai/math_qa) | ~37k | English | HW (AQuA subset re-annotated with operation programs) | Apache-2.0 | programs per problem | overlaps AQuA (R9); annotations noisy |
| [`ai4bharat/RiddleBench`](https://huggingface.co/datasets/ai4bharat/RiddleBench) | 1,737 puzzles | English | curated (sequences, coding-decoding, blood relations, seating) | CC0 (README; Hub tag says `cc`) | Indian competitive-exam logic puzzles | eval-sized; English only; could be translated to Hindi/Hinglish as a small eval |
| [`169Pi/indic_reasoning`](https://huggingface.co/datasets/169Pi/indic_reasoning) | 592,200 rows, ~500M tokens | **English** (Indian topics) | LLM "distillation", teacher not named | Apache-2.0 | Indian cultural/legal context CoT | not Hindi despite the name; teacher model unknown; factual-recall heavy |

---

## 3. Avoid (reason given)

| dataset | reason |
|---|---|
| [`projectbaraat/hindi-Mathematical`](https://huggingface.co/datasets/projectbaraat/hindi-Mathematical) (335,642 rows, Hindi MetaMathQA translation) | **no licence**; sampled row 200,000 pairs a question about polar bears circling an island with an answer about Jane's tomatoes (question/response misaligned); LaTeX mangled ("$\sqrt {4+1 = 5sqrt"); GSM8K/MATH-train rephrasings |
| [`fhai50032/Hindi-CoT-Hard`](https://huggingface.co/datasets/fhai50032/Hindi-CoT-Hard), `Hindi-CoT-General`, `Hindi-CoT-Gita` (5,805 / 2,488 rows) | no licence; written by Mistral Large 2402/2407/2411 and Mistral Saba (`modelId` column): Mistral Research Licence terms on outputs |
| [`Athekunal/english-hindi-reasoning-dataset`](https://huggingface.co/datasets/Athekunal/english-hindi-reasoning-dataset) | no licence; sources include `facebook/natural_reasoning` (CC-BY-NC) and code reasoning; long traces |
| [`facebook/natural_reasoning`](https://huggingface.co/datasets/facebook/natural_reasoning) | CC-BY-NC-4.0 |
| [`CohereLabs/tiny-aya-l2-thinker-multilingual-reasoning`](https://huggingface.co/datasets/CohereLabs/tiny-aya-l2-thinker-multilingual-reasoning) (has `hi`) | CC-BY-NC-4.0 |
| [`BhabhaAI/openhermes-2.5-hindi`](https://huggingface.co/datasets/BhabhaAI/openhermes-2.5-hindi) (620k), [`BhabhaAI/Cross-Hindi-Hinglish-chat`](https://huggingface.co/datasets/BhabhaAI/Cross-Hindi-Hinglish-chat) (19k) | no licence on either card; OpenHermes is GPT-4 output; general chat, little reasoning |
| [`Mathoctopus/MGSM8KInstruct_Cross`](https://huggingface.co/datasets/Mathoctopus/MGSM8KInstruct_Cross) | no licence; MGSM languages only (no Hindi); GSM8K-train translations |
| [`sam2ai/gsm8k-hindi`](https://huggingface.co/datasets/sam2ai/gsm8k-hindi), [`deeponh/hindi_math_scrape`](https://huggingface.co/datasets/deeponh/hindi_math_scrape) | no licence; the first is one more GSM8K translation (includes test-sized rows: 17,584 = 2 x 8,792), the second 334 scraped rows |
| [`Sujalvc/hinglish-instruct-dataset`](https://huggingface.co/datasets/Sujalvc/hinglish-instruct-dataset) | CC-BY-NC-SA |
| [`HuggingFaceTB/smoltalk2`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2), [`open-thoughts/OpenThoughts3-1.2M`](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M), `nvidia/Nemotron-SFT-Math-v3`, OpenR1-Math | long-form R1-style traces (thousands of tokens): beyond the context and capacity of a 400M-1B on-device model; mixed licences |
| [`TIGER-Lab/MathInstruct`](https://huggingface.co/datasets/TIGER-Lab/MathInstruct) | card says MIT but it bundles 13 sources with their own (some non-commercial) licences; GSM8K/AQuA/MathQA parts already covered |
| Google IndicGenBench (CrossSum-In, Flores-In, XQuAD-In, XorQA-In) | generation/QA/translation, no reasoning task |
| [`CohereLabs/global-mgsm`](https://huggingface.co/datasets/CohereLabs/global-mgsm), [`juletxara/mgsm`](https://huggingface.co/datasets/juletxara/mgsm), [`McGill-NLP/mgsm-pro`](https://huggingface.co/datasets/McGill-NLP/mgsm-pro) | **no Hindi**: MGSM covers bn, de, es, fr, ja, ru, sw, te, th, zh; Global-MGSM's 41 configs include gu, kn, ne, ta, te, ur but not hi; mgsm-pro has 9 languages, none Indic |

---

## 4. What the evaluation side should know

- **MGSM in Hindi does not exist** in any of the MGSM releases read here. For a Hindi/Hinglish MGSM-like
  score use nvidia/GSM8K-Hi and ai4bharat/indic-gsm8k (held), plus sarvamai/gsm8k-indic `hi_roman` for
  Hinglish. All are GSM8K-test translations, so they share one leak surface.
- **Leak-check additions** before any of R3, R6, R7, R8 enters a mix: sarvamai `hi` and `hi_roman` text,
  indic-math-500 (if any MATH-derived data is trained on), the ARC test sets (if ARC-hi train is used;
  sarvamai's 1,444 rows per language exceed ARC-Challenge test's 1,172, so check which splits it holds).
- Logical/commonsense evals in Hindi: IndicCOPA, indic-arc-challenge, IndicXNLI test, plus RiddleBench
  (English; translate a sample for Hindi/Hinglish).

---

## 5. Size of the recommended set

| item | taken | approx. tokens | approx. download |
|---|---|---|---|
| R1 Nemotron Indic `hi-Latn-IN` (filtered slice) | ~300M tokens | 300M | ~2 GB parquet |
| R2 Nemotron Indic `hi-Deva-IN` (filtered slice) | ~500M tokens | 500M | ~2.5 GB |
| R3 + R4 Aya Hindi Flan CoT + PIQA | ~125k rows | ~22M | 1.94 GB (whole `hindi` config, then filter) |
| R5 Nemotron-Personas-India | seed only | 0 | selected columns |
| R6 MetaMathQA, GSM types | ~240k rows | ~50M | 0.19 GB |
| R7 TinyGSM sample | 1M rows | ~160M | ~0.3 GB |
| R8 OpenMathInstruct-2 `train_1M`, GSM sources | ≤1M rows | ≤150M | ~0.6 GB |
| R9 AQuA-RAT train | 97k rows | ~15M | 0.03 GB |
| R10 smol-constraints | 36k rows | ~10M | ~0.05 GB |
| **total** | | **~1.2B tokens** (≈0.82B Hindi/Hinglish, ≈0.39B English) | **~7.6 GB** |

The Hindi/Hinglish share is dominated by Nemotron (R1, R2), which is mid-training text, not SFT. The
SFT-shaped part (R3, R4, R6-R10) is ~0.4B tokens, of which only ~22M are Hindi: native Hindi and Hinglish
word problems with worked steps remain the gap, and R5 (personas) plus a local Apache-licensed generator
is the suggested way to close it. Evals add < 10 MB.

---

## Sources

Hugging Face dataset cards and viewer metadata for every id linked above (read 2026-12-15), and:

- Nemotron-Pretraining-Indic-Specialized-v1 card (licence section, token table) and
  Nemotron-Pretraining-Specialized-v1 card (subset generators).
- HAWP: [paper, LREC 2022](https://aclanthology.org/2022.lrec-1.373), [GitHub](https://github.com/hellomasaya/hawp).
- HindiMathQuest release note: [discussion #1](https://huggingface.co/datasets/dnyanesh/HindiMathQuest/discussions/1).
- TinyGSM: [arXiv 2312.09241](https://arxiv.org/abs/2312.09241).
- Indi-RomCoM (Romanised code-mixed benchmark; dataset location not given in the abstract): [arXiv 2606.30790](https://arxiv.org/abs/2606.30790).
- MathMist (parallel multilingual maths incl. code-switched CoT; Hindi coverage to confirm): [arXiv 2510.14305](https://arxiv.org/abs/2510.14305).
- Gemma 4 licence (Apache-2.0, per the `google/gemma-4-31B-it` model card metadata).
