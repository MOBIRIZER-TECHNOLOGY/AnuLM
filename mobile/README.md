# AnuLM on the phone

AnuLM-Omni-400M running fully offline on Android with ExecuTorch, plus an offline knowledge
pack for everyday Indian questions. iOS comes later (it needs a Mac).

| path | what |
|---|---|
| `anulm_mobile.py` | export-friendly copy of the model: static KV cache, fused MoE, ExecuTorch `llama::` ops |
| `check_parity.py` | checks it against `anulm.model` (max logit gap ~3e-5) |
| `export_pte.py` | quantises with torchao and writes the `.pte` plus a `.json` sidecar |
| `check_pte.py --golden`, `compare_dump.py` | golden answers for the phone self-test; compares phone vs PC logits |
| `knowledge/` | the knowledge pack: passages, `knowledge.py` (reference), `build_asset.py` (makes the app asset) |
| `eval/` | 40 everyday-India questions, generation script, hand-graded `RESULTS.md` |
| `android/` | the app (Kotlin, Jetpack Compose + Material 3): tokenizer, engine, `Assistant` (answer logic), knowledge pack, self-test |
| `eval/phone_run.py` | runs whole question sets on the phone through the app's own answer path |

## Build and run

Use ExecuTorch **1.5.1** on the export side, the same version as the app's Maven runtime. Use
torch 2.14 CPU and torchao 0.18. 1.5.1's `flatc.exe` is blocked by Smart App Control here, so
put ExecuTorch 1.6's `executorch/data/bin` on PATH.

    python mobile/export_pte.py --quant mixed --fast --embed int8 --out mobile/out/anulm_fast_mixed.pte
    python mobile/knowledge/build_asset.py          # after any change to the pack or knowledge.py
    cd mobile/android && gradlew assembleDebug      # JDK 17; see the note below
    adb install -r app/build/outputs/apk/debug/app-debug.apk
    adb push mobile/out/anulm_fast_mixed.pte /sdcard/Android/data/ai.anulm.mobile/files/anulm.pte
    adb push mobile/out/anulm_fast_mixed.json /sdcard/Android/data/ai.anulm.mobile/files/anulm.json

**Text + speech + images in one file** (see `eval/MULTIMODAL.md`): `speech/export_omni.py`
writes a four-method program (token_embedding, text_decoder, audio_encoder, image_encoder),
497 MB. The app detects it and shows the mic and photo buttons. Push it in place of the
text-only file:

    python mobile/speech/ref_states.py              # Python with faster-whisper: reference mel/states
    python mobile/vision/prep_images.py             # Python with PIL: reference pixels
    python mobile/speech/export_omni.py --eval      # quantized eager modules: WER, captions
    python mobile/speech/export_omni.py --out mobile/out/anulm_omni_mm.pte
    adb push mobile/out/anulm_omni_mm.pte /sdcard/Android/data/ai.anulm.mobile/files/anulm.pte
    adb push mobile/out/anulm_omni_mm.json /sdcard/Android/data/ai.anulm.mobile/files/anulm.json

**Agent and tool calling** (see `eval/AGENT.md`): a command ("set an alarm for 6 and remind me at
9 pm to take medicine", "9876543210 को मैसेज भेजो कि…") becomes action cards. Calls, SMS, alarms and
reminders open the phone's own screen for the person to finish; torch, volume, time, notes and
sums run at once. The model picks the intent from its 60 trained labels; rules supply every
argument. `agent/agent.py` is the reference, `Agent.kt` its port:

    python mobile/agent/agent.py                       # plans 220 golden messages, writes the app's golden file
    cd mobile/android && gradlew testDebugUnitTest     # Agent.kt against them (no phone needed)

**One file, switchable adapter**: `anulm_omni_onefile.pte` is the tools model (`ckpt_omni_tools.pt`,
quantised exactly as `anulm_omni_tools.pte`) plus the multi-step adapter of `ckpt_agent_multistep_v3.pt`
(LoRA r 32, scale 2, on `attn.query_key_value` and `attn.dense` of all 20 layers) kept beside it in
float32: each adapted layer computes `W x + g * s * B (A x)`. `g` is text_decoder's third input, (1,)
float. At `g = 0` the program is the base model to the bit (chat, reading, speech, photos, intent
labels); at `g = 1` it is v3 (`Assistant.toolCall` and the multi-step step decode, which wrap their
decode in `engine.withAdapter(true)`, see `AdapterGate.kt`). The sidecar says `"adapter": true`; a
sidecar without it gets no third input, so older files run as before. 508 MB (508,447,872 bytes): `anulm_omni_tools.pte` + 11.8 MB, the
2.95M adapter weights in float32. PC parity (`--parity`, eager and the torch.export graph; the
ExecuTorch pybind runtime is blocked by Smart App Control here, so the `.pte` itself is checked on the
phone): g = 0 equals today's quantised tools model exactly (max |logit diff| 0); g = 1 is as close to
fp32 v3 (mean |diff| 0.614, argmax 95.6%) as today's v3 export is (0.608, 92.7%).

    ANULM_EXPORT_SRC=ckpt_omni_tools.pt python mobile/speech/export_omni.py \
        --adapter ckpt_agent_multistep_v3.pt --out mobile/out/anulm_omni_onefile.pte
    ANULM_EXPORT_SRC=ckpt_omni_tools.pt python mobile/speech/export_omni.py \
        --adapter ckpt_agent_multistep_v3.pt --parity mobile/out/anulm_omni_onefile.pte
    adb install -r mobile/android/app/build/outputs/apk/debug/app-debug.apk   # the app that passes g
    adb push mobile/out/anulm_omni_onefile.pte /sdcard/Android/data/ai.anulm.mobile/files/anulm.pte
    adb push mobile/out/anulm_omni_onefile.json /sdcard/Android/data/ai.anulm.mobile/files/anulm.json

**Runaway repeats**: the phone's decoder stops a reply stuck on one id (more than 12 in a row) or on
one sentence (the same 8-token window a 3rd time) exactly as the PC server does: `RepeatGuard.kt` is
`serve.py`'s `RepeatGuard`, same defaults, same test streams (`RepeatGuardTest.kt`); captions get the
run rule, and the tripping token is kept.

Production readiness, and what is still needed before a store release: `PRODUCTION.md`. The store
bundle carries the model in an install-time asset pack:

    cd mobile/android
    gradlew copyModel :app:bundleRelease     # app-release.aab with the model (from mobile/out/anulm_omni_mm.pte)
    gradlew copyModel installBundle          # install it on a phone over adb, as Play would

Smart App Control now blocks every `flatc.exe` here too, so `export_omni.py` writes FlatBuffers
with `fbs_py.py` (pure Python). Phone checks: `-e asr <list>` and `-e look <list>` (DevTools).

On this PC Gradle needs this, or it fails with a loopback error. Also, don't set
`MSYS_NO_PATHCONV=1` in the same Git Bash shell: the build then silently does nothing.

    JAVA_TOOL_OPTIONS=-Djdk.net.unixdomain.tmpdir=<dir> -Djava.io.tmpdir=<dir>

`eval/check_all.py` and `eval/phone_run.py` find the tools themselves (`eval/paths.py`): `ANULM_ADB`
(else `ANDROID_HOME`/`ANDROID_SDK_ROOT`, adb on PATH, `~/Android/Sdk`), `ANULM_JDK17` (else `JAVA_HOME`,
`~/Android/jdk17`) and `ANULM_ET_PY` (the ExecuTorch 1.5.1 Python; else the running interpreter) override.

**About -> Run on-device self-test** runs both checks: the model (teacher-forced against the PC's golden
answers) and the knowledge pack (every plan must match `knowledge.py`).

**Tutorial** (`Tutorial.kt`): six swipeable pages, in English and Hindi after the app's own language
switch: Welcome (offline, nothing leaves the phone), Ask anything (three sample questions, Hindi,
English and Hinglish, tap one to ask it), Get things done (the phone tools, five sample commands that
land in the input box), Voice and photos, What it cannot do (the needs-internet list and the "can't do
this offline" card), Privacy and tips. It opens once on the first launch (`tutorial_seen` in the "ui"
preferences), and again from the ⋮ menu -> Tutorial / ट्यूटोरियल or the button at the foot of Agent
settings. From adb, `adb shell am start -n ai.anulm.mobile/.MainActivity --es open tutorial` opens it
(in a debug build, over the lock screen too). `TutorialTest` checks the pages and the first-run rule
on the JVM.

## Numbers (OPPO CPH2681, Dimensity 6300, 4 threads, screen on)

- 4-bit experts, 8-bit everything else (`mixed`): 284 MB, loads in ~3.6 s, ~19.5 tok/s in chat.
  Loss on held-out chat is +0.014 over fp32.
- Everyday-India questions: 10/80 for the plain model, **72/80 with the knowledge pack**
  (see `eval/RESULTS.md` for what that score does and does not mean).

`knowledge.py` and `Knowledge.kt` must change together. The app's self-test fails if they
drift apart.
