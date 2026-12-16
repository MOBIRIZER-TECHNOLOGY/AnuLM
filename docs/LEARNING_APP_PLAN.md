# AnuLM learning app: status and next steps (2026-12-16)

The full plan (phases, licences, funding) is Pawan's doc "AnuLM स्टडी ऐप: भारत के एडटेक ऐप्स से तुलना".
This file tracks what is built in this repo against its Phase 0 / MVP (Class 10 maths, Hindi medium).

## Built (local commits on agent-distill)

| Plan item | Status | Where |
|---|---|---|
| AnuLM on the phone, Offline mode download | done; v11 .pte in toonist/AnuLM-Omni-400M/phone, pinned commit | `ModelStore.kt`, `assets/model_manifest.json`, `:anulm-sdk` ModelDownloader |
| Learning-first home | done: voice tutor first, scan / copy check / practice / read-aloud, chapter list; study mode hides phone actions | `Ui.kt` StudyHome, `ChatViewModel.studyMode` |
| Content pack format | done: zip with manifest (per-file sha256), chunks.jsonl, questions.jsonl; checked before use | `StudyPack.kt`, `edtech/packs/*/build_pack.py` |
| Class 10 maths pack (own content) | v1: 102 chunks, 173 questions, every answer checked by code | `edtech/packs/class10_maths_hi/` |
| Retrieval | keyword (BM25, Hindi without vowel signs, Hinglish keys); chapter names | `StudyPack.search/chapter` |
| Answer guard | pack before model; model's own answer labelled and spoken as "पक्का नहीं" | `Assistant.fromPack`, `Ui.kt`, `ChatViewModel.unsure` |
| Sums in code | trig ratios, current from V and R, quadratic zeroes, calculator | `Anim.solved`, `Calc`, `CalcSteps` |
| Copy check | question line not judged, low-confidence misreads cost nothing | `CopyCheck.kt` |
| Voice loop | VAD + barge-in + echo canceller; first sentence spoken while the answer is still written; per-turn timing log | `LiveVoice.kt`, `Vad.kt`, `Speaker.speakMore` |

## Waiting for Pawan

- **New model downloads** (need his OK): an embedding model for vector search (plan: EmbeddingGemma,
  or a smaller multilingual one), sqlite-vec, and the indic-lekhan streaming Hindi ASR (28 MB, CC BY 4.0).
- **Hosting packs** (Cloudflare R2 or Hugging Face): not approved; packs ship inside the app for now.
- **Book licences**: NCERT / Bihar Board text needs written permission; until then, own content plus the
  child's own page scan.

## Next (in order)

1. OPPO: real voice timings (first sound < 1.5 s target), mic loop, camera flows, study home.
2. Vector search once the embedding model is approved: vectors built on the PC into the pack, only the
   question embedded on the phone; manifest `embedding` names the model.
3. Pack answers in the tutor's own voice: a short spoken explanation from the chunk (grounded check
   stays), not just the chunk shown.
4. Retrain with `experiments/make_chat_v7.py` data (audit rules + knowledge + pack rows), plus a
   model or hand check of factual rows (docs/DATA_AUDIT_2026-12-16.md).
5. 200-question Class 10 maths test set (private, never trained on) for the 90% target.
