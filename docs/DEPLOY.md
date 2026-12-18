# How AnuLM is deployed (one page)

Written 2026-12-18. The details live in `mobile/PRODUCTION.md` (release readiness) and `mobile/README.md`
(build commands); this page is the short path from a trained checkpoint to a child's phone.

## What runs where

| Piece | Where it runs | Needs internet? |
|---|---|---|
| The model (text, tools, speech, photos), 508 MB `.pte` | on the phone, ExecuTorch, CPU | no |
| Hindi speech ear, OCR, knowledge pack, vector search | on the phone | no |
| Notes, reminders, to-dos, progress | app-private storage on the phone, no cloud backup | no |
| PC API (OpenAI-compatible, for schools or a lab PC) | `python -m anulm api --host 0.0.0.0 --port 8000` | local network only |

Nothing a child types, says or photographs leaves the phone. The only network use in the app is the
optional one-time model download (Offline mode), which checks the SHA-256 of every file.

## Steps, checkpoint to phone

1. **Train** an adapter: `bash experiments/run_agent_multistep.sh <mode>` (about 4.2 h).
2. **Score** on validation only, choose, then the fixed eval sets once (`run-eval` skill).
3. **Export**: `ANULM_EXPORT_SRC=ckpt_omni_tools.pt <et venv python> mobile/speech/export_omni.py
   --adapter <ckpt> --out mobile/out/anulm_omni_onefile_<v>.pte`, then the same with `--parity`
   (PC and phone-format answers must match).
4. **Phone test** (`phone-install` skill): push as `anulm.pte`, keep the old one as `anulm.v<N>.pte`,
   run `mobile/eval/check_all.py --only plans,agent,answers,model_tools,speech,photos`.
5. **Release build**: `gradlew copyModel :app:bundleRelease -PanulmModel=<pte>` makes `app-release.aab`
   with the model in the install-time asset pack `model_pack`. Signed with the release key if
   `keystore.properties` exists, else the debug key.

## Three ways to get it onto phones

1. **Play Store / bundle** (normal): the model installs with the app; first launch copies it into
   private storage once ("first launch only").
2. **APK without the model + Offline mode**: the app downloads the model once from the address in
   `assets/model_manifest.json`. **Open item:** that address is still a placeholder; a free host
   must be chosen (for example a Hugging Face model repo or a Bihar govt server).
3. **School / no internet**: copy `anulm.pte` by USB or SD card and use "Choose model file"; or
   `adb push` for developers.

## Updating a model on phones already out there

A new model = a new app version (bundle) or a new manifest entry (Offline mode). The app keeps the
old copy until the new one is fully copied and its checksum matches, so a broken download never
replaces a working model.

## Open before a public release

- Choose the model download host (item 2 above) and fill in `model_manifest.json`.
- Release signing key, kept off GitHub (the repo is public).
- Phone RAM floor: tested on the OPPO only; a 4 GB phone still needs a check.
