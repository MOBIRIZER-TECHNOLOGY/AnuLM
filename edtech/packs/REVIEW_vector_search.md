# Review: meaning (vector) search for study packs with EmbeddingGemma

Date 2026-12-16. Everything ran on the PC CPU (no GPU), with local files only.

## What ran

- `edtech/packs/vectors/gemma_tok.py`: a plain-Python port of the Gemma 3 SentencePiece BPE tokenizer.
  It gives the same ids as `sentencepiece` on 2,435 pack texts, and the same ids as the HF `tokenizer.json`
  on 449 search prompts (0 differences). `GemmaTokenizer.kt` follows it line by line, and a JVM test checks it
  against reference ids.
- `edtech/packs/vectors/retrieval_bench.py`: compares keyword search (an exact port of `StudyPack.search`),
  vector search and a hybrid on 173 pack questions and 72 student paraphrases. It also checks 22 off-topic
  questions. Output goes to `edtech/packs/vectors/out/bench.json`.
- `build_pack.py --vectors` builds the v2 pack. Two rebuilds gave the same bytes.
- Android `assembleDebug testDebugUnitTest`: **144 tests, 0 failures, 0 skipped**. The new
  `VectorSearchTest` has 11 tests. Two of them use the files on this PC: one checks the tokenizer against the
  reference ids, and one checks that the real v2 pack ranks the same as the PC on 4 golden query vectors.

## Sources and licences (notes for `edtech/licences.json`; that file was not edited)

| what | source | licence | files (sha256) |
|---|---|---|---|
| EmbeddingGemma 300M, ONNX q4 | `onnx-community/embeddinggemma-300m-ONNX` on Hugging Face (not gated), revision `5090578d9565bb06545b4552f76e6bc2c93e4a66`, a conversion of `google/embeddinggemma-300m` | `gemma` (Gemma Terms of Use) | `onnx/model_q4.onnx` 519,322 B `ad1dfee8…0f0043`; `onnx/model_q4.onnx_data` 196,725,760 B `599962c3…9e02`; `tokenizer.model` 4,689,074 B `1299c11d…2e79c`; `tokenizer.json` 20,323,312 B `4dda02fa…9c47` (PC only) |
| sqlite-vec | not downloaded and not used (see Decision) | | |

All sha256 values match the Hugging Face LFS ids. The files are in
`C:\workspace\AnuLM\data\models\embeddinggemma\`, outside git. The README, config and tokenizer_config files
were downloaded too, as references. No terms were accepted and no login was used. The gated Google repo was
not touched.

Other variants, for comparison: `model_q4f16` 175 MB (fp16 activations, slow on a phone CPU),
`model_no_gather_q4` 195 MB, `model_quantized` (int8) 309 MB, `model_fp16` 618 MB, `model` (fp32) 1.23 GB.
q4 is the smallest variant with fp32 activations. It uses `MatMulNBits` and `GatherBlockQuantized`
(com.microsoft contrib ops). These are in the full `onnxruntime-android` AAR. They are **not** in
`onnxruntime-mobile` or reduced-ops builds.

**Gemma Terms of Use** (gemma.ai/resources/terms, the new home of ai.google.dev/gemma/terms, last modified
2026-04-01). These are the parts that matter for a free edtech app that lets users download the unmodified model:

- Use and redistribution are allowed. Google claims no rights in Outputs (the vectors are ours).
- **3.1 Distribution.** Put the Gemma Prohibited Use Policy restrictions (section 3.2) into the app's terms as
  an enforceable provision, and tell users they apply. Give users a copy of the Gemma Terms. Ship a "Notice"
  text file with this exact text: "Gemma is provided under and subject to the Gemma Terms of Use found at
  gemma.ai/resources/terms". Modified files would need notices, but we ship the file unmodified.
- 3.2: do not use the model for anything on the Prohibited Use Policy, or against the law. Search over our
  own maths text is fine.
- Google may restrict usage it believes breaks the terms, "remotely or otherwise". This cannot affect an
  offline file in practice, but it is in the terms.
- The page says Gemma 4 has its own licence. EmbeddingGemma is a Gemma 3 family model, so these terms apply.

To ship: add `assets/licenses/GEMMA_NOTICE.txt` (the notice above plus a link to, or a copy of, the terms),
a line in the app's about/licences screen (`Embedder.NOTICE` holds the text), and the Prohibited Use
restrictions in the app's terms. Each pack manifest's `embedding.licence` names the terms too.

## Sizes and speeds

| item | number |
|---|---|
| model download (3 files) | 201,934,156 B (~193 MiB) |
| PC CPU, 4 threads: load | 0.8-1.3 s |
| PC CPU, 4 threads: one query | **16 ms median, 30 ms p95** (prompt plus question is about 15-40 tokens) |
| PC CPU: one chunk (build time) | 55 ms |
| RAM after load | +207 MB (the q4 weights). The Python process peaks at 595 MB, but that includes numpy and the 20 MB tokenizer.json, which the phone does not load |
| tokens per prompt | median 60, max 199 (cap 512) |
| pack vectors, 102 x 256 x float16 | 52,224 B |
| vector search, 102 x 256 dot products | 26k multiply-adds, well under 1 ms |
| `class10_maths_hi_v1.pack` (unchanged) | 46,097 B, `c7c49fe9526580f85ab73d5a3321f60e213b3e800065be72ef907e76293dfe90` (the same bytes as the asset in git) |
| **`class10_maths_hi_v2.pack`** (new, with vectors) | **95,025 B, `e907f19fe77bde3c614277b9f5c3b7e747a046e73a9a0d27f6f4d699d62c060a`** |

The phone speed is **not measured**. A rough guess for an arm64 phone CPU is 3-6x the PC time, so about
50-150 ms per query.

## Accuracy

The queries are the pack's own `questions.jsonl` (173, with chapter labels) plus `vectors/student_queries.jsonl`
(72 new paraphrases: 18 Hindi, 21 English, 33 Hinglish, labelled with chapter and chunk). No eval or test set
was read.

The scores are chapter top-1 / top-3 (%). For the paraphrases there is also chunk top-1 / top-3.

| scheme | pack questions (173) | paraphrases (72) | paraphrases, chunk |
|---|---|---|---|
| BM25 as in the app (needs 2 shared words) | 86.1 / 91.9 | 88.9 / 93.1 | 73.6 / 91.7 |
| BM25, 1 shared word | 89.0 / 95.4 | 93.1 / 100 | 75.0 / 94.4 |
| vector 768d | 90.2 / 96.5 | 95.8 / 100 | 77.8 / 97.2 |
| vector 512d | 89.6 / 96.5 | 97.2 / 100 | 81.9 / 95.8 |
| vector 256d | 90.2 / 95.4 | 95.8 / 100 | 83.3 / 94.4 |
| vector 128d | 89.6 / 95.4 | 87.5 / 98.6 | 75.0 / 91.7 |
| vector 256d, document title "none" | 90.8 / 97.1 | 90.3 / 100 | 72.2 / 91.7 |
| vector 256d stored as float16 | 90.2 / 95.4 (same as f32) | 95.8 / 100 | 83.3 / 94.4 |
| hybrid RRF, 768d | 92.5 / 96.5 | 97.2 / 100 | 79.2 / 97.2 |
| **hybrid RRF, 256d (chosen)** | **91.3 / 96.5** | **98.6 / 100** | **83.3 / 97.2** |
| hybrid RRF, 128d | 92.5 / 97.7 | 97.2 / 100 | 80.6 / 95.8 |

The bigger effect is on whether the app answers at all. The next table follows `Assistant.fromPack`'s
decision, leaving out its separate "names a chapter" path.

| decision | pack questions: answered / right chapter | paraphrases: answered / right | off-topic (22): answered |
|---|---|---|---|
| keyword only (the app today) | 74.0% / 69.4% | 63.9% / 61.1% | 0 |
| **hybrid + `accept`** (keyword rule, or cosine >= 0.40) | **97.7% / 91.3%** | **98.6% / 97.2%** | **0** |

Top cosine at 256d:

- paraphrases: min 0.33, p5 0.43, median 0.56
- pack questions: min 0.38, p5 0.42
- off-topic questions: max 0.365 (for "ohm's law explain"); "aaj mausam kaisa hai" scored 0.356

With a cutoff of 0.40, 96.7% of in-domain questions pass and 0 of 22 off-topic questions do.

## Decision

- **Hybrid: BM25 plus EmbeddingGemma 256d, reciprocal rank fusion (k = 60, depth 20 from each list).**
  - 256d gives the best chunk-level top-1 and loses nothing against 768d at the chapter level.
  - It is 3x smaller than 768d.
  - Gaps between the hybrid variants are 1-2 questions, which is within noise on sets this size.
  - The hybrid never did worse than either list alone on chapter top-3.
- Vectors are stored as **float16** (no accuracy change from f32). Document prompt:
  `title: {chapter}: {topic} | text: {text}`. With title "none", paraphrase chunk top-1 drops 11 points.
  Query prompt: the model card's `task: search result | query: {q}`.
- **A plain FloatArray and dot product, not sqlite-vec.**
  - A pack is 100 to a few thousand chunks. 5,000 x 256 is 1.3M multiply-adds, a few ms on a phone, and
    the scan is exact.
  - Android's system SQLite cannot load extensions. sqlite-vec would mean bundling our own SQLite build and
    a native library per ABI, for no speed gain at this size.
  - So sqlite-vec was not downloaded.
- **Pack v2.**
  - `build_pack.py` without `--vectors` still builds v1, byte-identical to the shipped asset.
  - With `--vectors` it builds v2: v1 plus `vectors.f16`, `retrieval: "bm25-v1+vec-rrf-v1"`, and a manifest
    `embedding` entry. That entry holds model, revision, licence, `model_sha256` (onnx, onnx_data,
    tokenizer.model), dims, count, dtype, prompts, fusion and `min_cosine`.
  - The manifest sha256 covers every file, including `vectors.f16`.
  - An older app reads v2 fine: it checks all the sha256 values and ignores the vectors.
  - Building v2 runs the embedding in the train venv (`ANULM_EMBED_PY`). Build it with the repo Python
    (`pythoncore-3.14`, zlib-ng) to get the bytes above. Python 3.11's zlib gives different zip bytes with
    the same content.
- **Assets.** v2 is built in `data/packs/` and has not been copied into `app/src/main/assets/packs/`. Copy it
  and remove v1 when the app integration lands. `StudyPack.loadAll` now keeps the highest version for each
  pack_id, so both can sit side by side.

## Code (new files plus StudyPack.kt; build.gradle.kts not touched)

- `VecMath.kt` (pure): float16 decoding, Matryoshka cut and L2 normalisation, top-k by dot product, RRF.
- `GemmaTokenizer.kt` (pure): reads `tokenizer.model` (protobuf) and does the BPE. No native tokenizer is
  needed.
- `Embedder.kt`: calls ONNX Runtime through reflection, so the app compiles without the dependency. Without
  the dependency, `open()` returns null and the packs fall back to keyword search. It uses
  `input_ids`/`attention_mask` as int64 [1, n] and reads the `sentence_embedding` output [1, 768], which is
  already normalised.
- `StudyPack.kt` changes:
  - reads `vectors.f16` and the `embedding` entry. If the vectors do not fit the chunks, the pack is still
    used, by keyword.
  - `hasVectors(modelSha)`; vectors are used only with the same model file.
  - `searchHybrid(q, queryVec768)`: plain `search` when there is no vector.
  - `accept(hit, q)` and `newest()`.
- Tests: `VectorSearchTest.kt`. Resources: `gemma_tok_golden.jsonl` and `pack_hybrid_golden.jsonl`.

**Gradle line for the parent to add** (app `dependencies`). 1.32.0 is the latest on Maven Central and matches
the onnxruntime 1.32.0 used on the PC:

```kotlin
implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
```

After adding it, `Embedder` could switch from reflection to direct `ai.onnxruntime` calls; the KDoc lists them.

**Integration in `Assistant.fromPack`** (not done here). Embed once per question and lazy-open the embedder on
the assistant's worker thread:

```kotlin
val qv = embedder?.query(q)                       // Embedder.open(ctx), kept open; null -> keywords only
... ?: packs.flatMap { p -> p.searchHybrid(q, qv?.takeIf { p.hasVectors() }, k = 3).filter { p.accept(it, q) }.map { p to it } }
        .sortedByDescending { it.second.score }.take(2)
```

**Model on the phone.**
- The files go in `getExternalFilesDir(null)/embeddinggemma/`: `model_q4.onnx`, `model_q4.onnx_data`
  and `tokenizer.model`. `Embedder.open(ctx)` looks there, so `adb push` works for development.
- At ~193 MiB they must not go in the APK. Download them like the main model: a second manifest
  (e.g. `assets/embed_manifest.json`) in the SDK `ModelDownloader` format.
- Use pinned URLs
  `https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/5090578d9565bb06545b4552f76e6bc2c93e4a66/<file>`,
  with the sha256 and sizes above. Each file is renamed into place only after its sha matches.
- Make it an optional download ("better search, 193 MB").

## Open risks

1. **Phone speed and RAM are not measured.**
   - The model adds about 200 MB next to the 508 MB main model.
   - The tokenizer's HashMap of 262k pieces is an estimated 30-40 MB of Java heap.
   - Mitigations:
     - load the model on first use;
     - close it under memory pressure;
     - if the heap is tight, move the vocab into a sorted byte array.
2. **The query sets are small, and we wrote them ourselves.**
   - 245 queries; the 0.40 cutoff was set on the same 22 off-topic questions it is reported on.
   - Re-check with more off-topic questions, especially science ones ("ohm's law" reached 0.365) once a
     science pack exists.
   - Hinglish romanised spelling varies a lot.
3. **Packs must be rebuilt if the model file changes.** The query and the vectors must come from the same
   model. `hasVectors()` compares the onnx sha256 and falls back to keywords if they differ.
4. **APK size.** The onnxruntime-android AAR adds native code (arm64 only, given `abiFilters`), an estimated
   10-20 MB; check after adding it. The q4 graph needs contrib ops, so the minimal or mobile ORT builds
   will not work.
5. **Gemma terms obligations.** The notice file, the Prohibited Use clause in the app terms, and a copy of
   the terms for users must ship before any release that downloads the model.
6. **Copyright.** The vectors are computed only from our own `anulm_written` chunks. Do not embed NCERT or
   board-book text into packs; the licence rules are the same as for showing it.
