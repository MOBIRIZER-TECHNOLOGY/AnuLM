# To do

Open work, ordered by how much it would help other people. Each item is
also a GitHub issue; discuss there, and open a PR against `main`. Items
marked **(no GPU)** can be done on a laptop.

## Release

1. **Zenodo DOI (no GPU).** The maintainer signs in to
   https://zenodo.org with GitHub, enables `MOBIRIZER-TECHNOLOGY/AnuLM`
   under GitHub settings, and publishes a `v0.1.1` release; Zenodo mints
   the DOI. Then add the DOI badge to `README.md` and the `doi:` field to
   `CITATION.cff`. Only the account owner can do the first step.
2. **Hosted demo (no GPU).** Hugging Face requires a PRO subscription
   to host Gradio Spaces even on the free CPU tier (the API returns 402),
   so no Space is up; `app.py` and `space/` are ready for anyone with
   PRO or ZeroGPU access, and `demo_colab.ipynb` is the free way to try
   the models today. The checkpoint dropdown is done.
3. **Linux reproduction report (no GPU for the small parts).** CI now
   runs the tests and a 50-step training run on Ubuntu for every push, so
   the small path is covered; nobody has yet run the *tutorial* end to end
   on Linux. Run §1–§4 of `docs/TUTORIAL.md` on a Linux box, note every
   place the instructions were unclear, and open one issue or PR with the
   fixes.

## Model and training

4. **A chat fine-tune.** None of the checkpoints can hold a conversation
   (`docs/MODEL_CARD_HINDI_QA.md` shows why). A dialogue stage on the
   three-language base with a public instruction set (OpenAssistant
   oasst2, Dolly-15k; Aya or indic-align for Hindi), a few hundred
   identity examples, and a turn-marked template. `finetune.py` already
   handles question/answer pairs; multi-turn packing within 512 tokens is
   the new part. Expect 1–3 GPU-hours and modest quality at 400M.
   **First probe (2026-09-27):** Dolly-15k (14,711 pairs, 2 epochs, 9 min)
   on `ckpt_ctx2k.pt`: held-out answer loss 3.7625 -> 3.4222, and the output
   changes register -- it now answers in the instruction's form ("Mango is a
   fruit or a vegetable") where the base continued as a web page -- but the
   answers are wrong or looping ("Python: Python - Python: Python"). Format
   is learnable from 15k examples; knowledge at this size is not. Next:
   oasst2 multi-turn, and judge by output, not loss.
5. **Better coder data — rethink before running.** §31 ran the textbook
   probe this item proposed, and it did not do what the coder plan expected:
   after the §25 SFT recipe the textbook corpus scored MBPP 14.4% (up from
   12.5%) and HumanEval **0.0%** (down from 4.9%). The synthetic exercises
   specialised the model toward MBPP-shaped problems and cost it HumanEval
   entirely, so adding `python-edu` — more exercise-style data, and 3.8M
   Software Heritage fetches — would most likely deepen that trade rather
   than reverse it. The open question is now what data moves *HumanEval* at
   this size, and a mixed corpus that keeps the §25 GitHub share while adding
   exercises is the cheaper test.

## Speech and vision

The pattern from `docs/SPEECH.md` sets the order here. A task works when the
model only has to *look* or *listen* and answer in the vocabulary it already
speaks — captioning needs a 12.6M projector and twelve output tokens. It fails
when the model must *produce* a new modality — speech out needed 58.7M new
embeddings and six hundred tokens in a language it had never spoken. So the
input-side items come first; they are the likely wins.

9. **Speech recognition, continuous path.** Train `speech_encoder.py` on
   LibriSpeech train-clean-100 (28,538 clips, already encoded and on disk):
   frozen Whisper encoder, a projector, output in the existing text
   vocabulary. Structurally the same as captioning, which works. Measure WER
   on the held-out slice with `speech_encoder.py eval`, against Whisper's own
   3.78% floor on the same audio. ~2.4 GPU-hours per epoch; the trainer now
   checkpoints every 500 steps, so intermediate checkpoints can be scored
   rather than waiting for the end. **Works: WER 12.4% / 9.0% / 8.2%
   after 1 / 2 / 3 epochs** (same 100 held-out clips, mostly proper-noun
   errors). `ckpt_asr_ls100_e3.pt` is the one to use.
10. **A spoken turn with the project's own ear.** Once 9 works, route
    `voice.py` through it instead of Whisper: own ASR -> a reasoning
    checkpoint -> Piper. No new training beyond 9. The cascade currently
    borrows both the ear and the mouth; this would make the ear the
    project's. **Wired:** `voice.py --ear own` (`OwnASR`). A retest on the
    Piper questions with the epoch-2 ear: one of two heard exactly;
    "What is Python?" came out "or his pony".
11. **Visual question answering.** Captioning works; answering a question
    about an image does not exist. Same frozen tower and projector with an
    image + question -> answer template. Needs VQA data — VQAv2 or GQA for
    English, and a Hindi VQA set if one is open. The projector from
    `ckpt_caption_p1.pt` is a warm start. **Works: 40.2%** 4-way multiple
    choice on 1,145 A-OKVQA val questions, against 25.9% for the untrained
    captioner. Warm from the Flickr30k captioner: 40.9%, within noise.
    A Hindi VQA set is still missing.
12. **Hindi speech recognition.** After 9 works in English, train on the
    IndicTTS speaker already encoded (11.84 h). Two speakers only, so it
    will overfit to those voices; `ai4bharat/IndicVoices` (~1,600 h) and
    `ai4bharat/Shrutilipi` (~6,400 h) are the real corpora and are gated —
    someone with a Hugging Face account should request access. **First
    result: WER 62.7%** on 50 FLEURS dev clips, trained on FLEURS hi
    (6.66 h, many speakers) warm from the English ASR model; zero-shot was
    103.7%. FLEURS + the IndicTTS speaker (7,971 clips): 58.9% after 3
    epochs, **48.4%** after 3 more (`ckpt_asr_hi_mix2.pt`). The gated
    corpora remain the real fix.
13. **Intelligible speech out: model only SNAC's coarse level.** The Hindi
    TTS run solved the acoustics (loudness matched to source within 1.3%,
    zero inaudible clips) and not the alignment (WER 131%). SNAC at 83.3
    tok/s makes a seven-second utterance ~600 target tokens against ~30
    text tokens. Modelling only the 11.9 Hz coarse level cuts that to ~85 —
    seven times shorter — with a small upsampler restoring the fine levels.
    Design this before spending compute: both more data (5 h -> 100 h) and
    more epochs have already been shown not to help, and past ~4.7 epochs
    the runs collapse to the uniform line.
14. **More caption data.** Flickr8k is 6,000 images. Flickr30k
    (`nlphuji/flickr30k`, 4.39 GB) ships images as a zip with captions in a
    separate file, so `vision_encoder.py prep` needs a second reader. Use
    the known-good recipe: `--pool 1`, three epochs (six was worse), and a
    batch of at least 8 — batch size moved the loss more than epoch count.
    **One epoch done** (`ckpt_caption_f30k.pt`, held-out 2.6988, still
    falling); better captions than the Flickr8k model on 6 of 8 val images.
    Epoch 2 plateaued: best 2.6718 at step 7,000, flat after. Done.

## Evaluation

15. **Re-score MBPP with the entry-point fix.** 14 of the 257 sanitized
    problems derived the wrong function name from a wrapped assertion
    (`assert math.isclose(volume_sphere(10), ...)` -> "math.isclose"), so in
    question mode they were asked to "write a Python function
    `math.isclose`". Fixed in `eval_code.py`; §25's 12.5% and §31's 14.4%
    are both understated by it. The A/B between them survives because the
    bug hit both, but the absolute numbers should be re-measured — on an
    otherwise idle machine, since the timeout counter shows concurrent load
    moves pass@1 too. **Done, on an idle GPU:** §25 13.6% (35/257, was
    12.5%), §31 14.8% (38/257, was 14.4%). The gap narrows from 1.9 to 1.2
    points -- three problems, well inside noise at n=257 -- so "the
    textbook corpus helped MBPP" no longer stands; its HumanEval cost does.
16. **Finish the evaluation review (no GPU).** `eval_code.py` is reviewed.
    Still to read with the same eye: `eval_translate.py` (behind chrF
    41.5 / 43.4), `eval_qa.py`, `eval_golden.py`, `eval_context.py`, then
    `train.py` and `bpe.py`. Three evaluations misled rather than the model
    in the last two days — a format confound, a missing loudness check, and
    a four-clip sample — so every published number deserves a second look.
17. **Log median and max router imbalance, not just max (no GPU).**
    `train.py` logs `max()` over layers, which reported 4.33x for a model
    whose median layer is 2.15x. Measured on the textbook checkpoint the
    balancing is healthy — 83% of top-k picks survive removing the bias —
    but deep layers do specialise hard (layers 15–18 at 3.6–4.2x, layer
    18's top three experts taking 47% of tokens). Worth logging the
    distribution so that shape is visible without a separate probe.

## Tooling

6. **A GGUF conversion.** llama.cpp has no loader for this architecture;
    the MoE with sigmoid routing and QK-norm would need a new arch entry.
    Large, but it would put the models on phones.

## Documentation

7. **Translate the tutorial into Hindi (no GPU).** `docs/TUTORIAL.md` in
    Hindi would match the project's audience.
8. **Diagrams for `docs/ARCHITECTURE.md` (no GPU).** The MLA / GQA
    comparison and the MoE routing are explained in prose; two figures
    would help.

## Done

- 2026-09-26: router balancing restored in both encoder trainers.
  `vision_encoder.py` and `speech_encoder.py` never called
  `update_expert_biases()`, so the aux-loss-free balancing was silently off
  in every captioning and continuous-speech run — biases frozen at the init
  checkpoint's values, load counts growing without bound. `speech_encoder.py`
  also gained the periodic eval-and-save the vision trainer already had.
- 2026-09-26: `eval_code.py` MBPP entry points taken from the reference
  solution's `def` rather than the first assertion; 14 of 257 were wrong.
- 2026-09-26: patch pooling settled by a controlled run. `--pool 1` beats
  2x2 on loss by 0.059 at matched batch and epochs, but not clearly on
  captions; the first captioner's colour errors were one epoch of training,
  not pooling. Three epochs is the ceiling — six peaked at 2.8 and got worse.
- 2026-09-25: §31 answered. After the §25 SFT recipe the textbook corpus
  scored MBPP 14.4% (12.5% before) and HumanEval 0.0% (4.9%): a trade, not a
  win. The earlier 0.0% on both in continue mode was the corpus's markdown
  problem-statement format, not ability. Item 5 rewritten in light of it.
- 2026-09-25: image captioning works (`vision_encoder.py`, `app_vision.py`).
  Frozen SigLIP, a projector, Flickr8k; held-out captions such as "A brown
  dog is running on the beach" for "A brown dog is running along a beach".
- 2026-09-25: speech generation built and measured end to end. Acoustics
  work, alignment does not — details and every negative result in
  `docs/SPEECH.md`. The cascade (`voice.py`, `app_voice.py`) works and is
  3–6 s per spoken turn, fully local.

- 2026-09-19: long context, both halves (old item 5). §27 measured the
  released base at 2x and 4x its training length zero-shot; §28 continued it
  at 2,048 with YaRN for 10,000 unattended steps. Everything improved
  (Hindi −0.068, English −0.131, Python −0.233 bits/byte) but the *context*
  part of that is small: zero-shot YaRN already turns the loss-by-position
  slope from +0.073 to −0.068, and five GPU-hours took it to −0.085. The
  first evaluation was contaminated and thrown away; §28 says how.

- 2026-09-19: `app.py` holds all four checkpoints in a dropdown and loads one
  on demand, evicting the previous one so the page stays inside Colab's free
  tier. The modes, examples and defaults follow whatever is loaded, and
  `demo_colab.ipynb` is two cells now instead of three.

- 2026-09-19: val loss reports its own standard error, and `--eval-windows N`
  spreads N windows evenly over the split instead of drawing random batches
  (old item 7). Measured 4-11x closer to the true mean for the same number of
  windows, and unlike the random set it does not change when `--batch-size`
  does. `docs/RESULTS.md` §26. The default is untouched, so every number
  already in that file still reproduces.

- 2026-09-19: `eval_code.py` sandboxing (old item 7). A fresh directory per
  problem, the process tree killed on timeout, output to a capped file
  rather than a pipe, and `setrlimit` caps on address space, CPU, file size
  and process count on Linux and macOS. Windows has no rlimits and the
  module says so. Tested against an infinite loop, an orphaned grandchild
  and a program that shadows the standard library.

- 2026-09-18: the four released checkpoints load with
  `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` and
  `AutoTokenizer.from_pretrained(...)`, with nothing cloned. Closes the old
  items 9 and 10. The tokenizer conversion is verified token-for-token
  against `bpe.py` on 497 passages of real Hindi, Python and English before
  it is written; the model wrapper is held to the native path's logits and
  greedy output by `test_model.py`. Two traps found on the way, both now
  tested: the non-persistent rotary buffers came back as uninitialised
  memory, and bfloat16 weights change the router's expert selection badly
  enough to collapse the output.

- 2026-09-18: code, docs, recipes on GitHub (v0.1.0); four checkpoints on
  Hugging Face; Colab demo notebook; tutorial, dataset table, model cards,
  contributor guide; one GitHub issue per item above.
- 2026-09-18: onboarding — `quickstart.py` (environment check, then
  `--train` a 17M model or `--demo` a released one), GitHub Actions CI on
  Ubuntu and Windows with the CPU wheel, and issue forms that ask for the
  environment block `quickstart.py` prints. Closes the old item 3.
- 2026-09-18: documentation pass over the finished project — the two plan
  documents carry their final status, `docs/RESULTS.md` opens with an index
  of its 25 sections, `docs/ARCHITECTURE.md` §10 covers §22–§25, the layout
  in `docs/DEVELOPING.md` lists every shipped file, and `NOTICE` §3 lists
  every runtime dependency. `python -m tests.test_model`: 47 passed, 0 failed.

## Demo-ready AnuLM: the plan from 2026-12-12

In order. Details for the data and retrain items are in `datasets/README.md`.

1. **Phone check of the Hinglish "aur/phir" planner fix** (d742c2a), once the phone is connected.
   **Done 2026-12-14** in the deep test (`mobile/eval/DEEP_TEST_2026-12-14.md`): 342/342 golden
   plans equal on the phone; the test found the phone's live tool-call path refusing three everyday
   questions, fixed in b6eb5cd; left to test by hand: typing in the app (phone locked), live mic,
   photo picker, torch and volume, finishing an alarm, SMS or call in the system app.
2. **Release gates:**
   - Re-measure the chat gate on a held-out set that is not in training; see `datasets/README.md`.
     **Done 2026-12-13:** 191 of chat_heldout's 300 questions are in training. On the other 109
     (`data/chat_heldout_clean.jsonl`) the checkpoints keep their order, but agent v3 is +1.51%
     over the released model where the gate allows +1.42%. A larger clean set is still to build.
   - Keep checkpoint selection and the gate on separate sets.
3. **Reasoning:**
   - Run the reasoning tests with the local judge (`qwen3:30b-a3b`) and a local reference model.
     **Done 2026-12-13:** `experiments/reasoning/`, 144 items. AnuLM (agent v3) 7.6%, script and
     judge agree on 140/144; qwen3:30b-a3b 100%, so the items are fair.
   - Then a LoRA on `data/omni/reasoning_train.jsonl` with chat replay.
     **Tried 2026-12-13, not released:** 7.6% -> 13.2%, all from yes/no and order; money and
     multiply stay 0% ("8 x 11 = 122"): the format is learned, the arithmetic is not, and chat
     drifts +0.88% where v3 has no room (`experiments/run_reasoning_lora.sh`).
   - Baseline: 6.9% (10/144); 7.6% after the grader fixes.
4. **Pretraining for reasoning:**
   - One token per digit.
   - Math and worked-step data in Hindi, English and Hinglish.
   - A math anneal: first as a 400M pilot (7–9 h), then in the 1B decay.
     **Pilot done 2026-12-14** (`experiments/pilot_math/RESULTS.md`): ckpt_base_v2 re-warmed 73k
     steps on a 0.3B-token mix, 28% math, digit tokenizer `data/multi32k_digits.json`, 9.0 h. After
     the same chat SFT as the control: reasoning test 13.9% vs 9.7% (judge), multiply 17% vs 0%,
     GSM8K 2.4% vs 1.2%; it writes an arithmetic expression in 300 of 1,319 GSM8K replies against
     31 but still computes wrongly. Carry the digit tokenizer and a math slice into the 1B decay
     with a smaller general share and worked solutions that end in an answer line; do not ship the
     400M pilot to the phone. The phone's tokenizer already reads the digit split (ee95f82).
5. **Multi-step agent:** finish the LoRA run in `mobile/AGENT_DISTILL_PLAN.md`; the app then runs the steps in a loop.
   **v4 started 2026-12-15 00:06** (`experiments/run_agent_multistep.sh v4`: v3's data, half the
   learning rate, chat replay 0.40, 1,200 steps; `logs/agent_multistep/v4.log`). The owner's
   question stays: v3 is +1.51% over the released model on the 109 clean held-out questions where
   the gate allows +1.42%; ship v3, wait for v4, or widen the gate to about 1.6% for a set this small.
   **Decoding guard** (343e9ea): the PC engine ends a reply after 12 identical tokens or a third
   copy of an 8-token window; rerunning the reasoning test with it changes the scores by under a
   point (script 10.4% vs 9.7% control, 9.7% vs 9.0% pilot), so the gap is the model, not decoding.
6. **Photo answers in Hindi**, and training data for them (none today).
7. **Offline QR scanning** from the camera.
8. **Phone numbers:**
   - time to first token, RAM and model size;
   - a full demo in airplane mode.
9. **UI:**
   - the top-bar subtitle cut-off;
   - a TalkBack walk-through;
   - photo crop.
10. **A 2–3 minute demo script**, checked on the phone.
11. **Reproducibility for an outside retrain:**
    - commit the `data/next` builders;
    - pin dataset revisions and the environment; **environment done 2026-12-14:**
      `requirements-train.lock.txt` (7df3355);
    - remove machine-specific paths; **mostly done 2026-12-14:** `ANULM_PY` overrides the
      interpreter and scripts find the repo from their own path (c4fc442); the ADB/JDK/ExecuTorch
      paths in `mobile/eval` are overridable since 2026-12-14 (`ANULM_ADB`, `ANULM_JDK17`,
      `ANULM_ET_PY`, see `mobile/eval/paths.py`); the two `data/next` defaults in
      `make_chat_v6.py` / `make_omni_v2_data.py` remain;
    - keep `datasets/` current with every new dataset.
