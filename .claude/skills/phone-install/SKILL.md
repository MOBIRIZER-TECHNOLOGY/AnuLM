---
name: phone-install
description: Export an AnuLM adapter to the phone format, install it and the latest app build on the OPPO (or emulator), keep the previous model as a backup, and run the phone checks. Use when a scored model is ready for the phone or the app changed.
---

# Installing on the phone

Git Bash, repo root. `export MSYS_NO_PATHCONV=1`; `A=/c/Users/mobirizer/Android/Sdk/platform-tools/adb.exe`;
OPPO `-s TSUKZTW8MR6LOV7P`, emulator `-s emulator-5554`. The phone must be on USB and unlocked.

1. **Export** (needs the ExecuTorch 1.5.1 venv - its python is `ET`,
   `C:/Users/mobirizer/.venvs/et151/Scripts/python.exe`: Python 3.14, torch 2.14.0+cpu (from the PyTorch CPU index),
   executorch 1.5.1, safetensors, tokenizers; CPU only, so it runs beside a training run. Rebuilt 17 Dec 2026.
   Smart App Control blocks a Python 3.11 torch and every ExecuTorch runtime DLL (1.5.1 and 1.6) and flatc.exe:
   the export writes flatbuffers in Python (`fbs_py`), and parity compares the exported graph with PyTorch; the
   .pte itself is checked on the phone):
   `ANULM_EXPORT_SRC=ckpt_omni_tools.pt $ET mobile/speech/export_omni.py --adapter <ckpt> --out mobile/out/anulm_omni_onefile_<v>.pte`
   then the same command with `--parity`. Required: "exported graph g=0 vs onefile g=0" and
   "g=1 vs onefile g=1" both 100% argmax agree. Log to `logs/agent_multistep/<v>_export.log`.
   Check the `.json` next to the `.pte` names the right adapter.
2. **Back up the current model on the phone**, then push the new one
   (`D=/sdcard/Android/data/ai.anulm.mobile/files`, ~21 GB free on the OPPO, each model ~500 MB):
   `$A shell "cp $D/anulm.pte $D/anulm.v<old>.pte && cp $D/anulm.json $D/anulm.v<old>.json"`
   `$A push mobile/out/anulm_omni_onefile_<v>.pte $D/anulm.pte` and the `.json` to `$D/anulm.json`.
   Never delete older backups on the phone.
3. **App**: build (see CLAUDE.md, gradle `assembleDebug`) if the code changed, then
   `$A install -r mobile/android/app/build/outputs/apk/debug/app-debug.apk` (keeps app data).
4. **Smoke**: start the app (`$A shell monkey -p ai.anulm.mobile -c android.intent.category.LAUNCHER 1`),
   wait ~10 s, check `$A logcat -d` for `FATAL`.
5. **Checks**: `ANDROID_SERIAL=TSUKZTW8MR6LOV7P PATH=/c/Users/mobirizer/Android/Sdk/platform-tools:$PATH
   $P -X utf8 mobile/eval/check_all.py --only plans,agent,answers,model_tools,speech,photos`
   (about 7 minutes; run in the background). Report path: `mobile/eval/out/check_<time>.md`.

Report the suite table and compare with the previous model's phone run in `docs/OVERNIGHT_LOG.md`.
Rollback: copy `anulm.v<old>.pte/json` back to `anulm.pte/json`.

Phone safety: never tap Allow, never enter a PIN or password, never press call/SMS/email/alarm
hand-off buttons. Leave the phone as you found it.
