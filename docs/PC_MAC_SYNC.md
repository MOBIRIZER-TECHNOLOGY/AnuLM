# How the GPU PC and the Mac stay in step

Two machines, two Claude sessions, one product.

| | GPU PC (Windows) | Mac |
|---|---|---|
| does | the model (training, scoring, export), the SDK, study data, search packs | the app: Android now, iOS/native later |
| repo | `AnuLM` (main repo, local; pushes only to `backup/*`) | `AnuLMMobile` (GitHub, public) |
| never does | app screens | training, data building |

## What moves between them, and how

| what | from → to | how | who starts it |
|---|---|---|---|
| app + SDK code | PC → Mac once (done: AnuLMMobile `main` fd2e7a8); after that Mac owns the app | git | - |
| SDK changes (runtime, tool grammar, pack store) | PC → Mac | a commit to AnuLMMobile under `android/anulm-sdk/`, after the owner says yes to the push | PC |
| phone model (`anulm.pte` + `anulm.json`) | PC → Mac | Hugging Face `toonist/AnuLM-Omni-400M`, one folder per version (`v16/`, later `v17/`), with scores in its README | PC, after the owner says yes to the upload |
| class packs (`*.pack`, `packs/classes/*.json`) | PC → Mac | `android/app/src/main/assets/packs/` in AnuLMMobile (small) or the HF repo (large) | PC |
| model problems seen in the app | Mac → PC | the owner relays them, or an issue in AnuLMMobile with the question, the answer, the expected answer and the app log | Mac |
| UI work list | in AnuLMMobile `docs/UI_116_TRIAGE.md` | Mac works through it in order | Mac |

## Rules that keep it safe

- One owner per area: the Mac never edits `anulm-sdk/` without telling the PC, and the PC never edits app screens.
  If the Mac needs an SDK change, it writes the request; the PC makes it and sends the commit.
- The interface between app and SDK is fixed by `Assistant` (ask, answer, actionPlan, packs) and the files
  `anulm.json` and the pack `manifest.json` (docs/CLASS_PACKS.md). A change to any of them is a version bump in
  the file and a line in this doc.
- Model versions: the app reads `anulm.json`; a new model must keep its fields or bump `format` so the app can refuse it.
- Nothing secret moves: no keys, no `.env`, no signing files, no private eval sets, no user data from a phone.
- Every hand-over says the commit or HF revision, so both sides know exactly which version they hold.

## Mac to-do (to put in the Mac session's list)

1. Build AnuLMMobile `main` on the Mac; copy `v16/anulm.pte`, `v16/anulm.json` from HF and the sherpa AAR into place.
2. Run the app on a phone; check it matches the PC build (tabs, copy check, karaoke, voice speed).
3. Continue the UI batches from `docs/UI_116_TRIAGE.md` (batch 1 foundation points 13, 16, 67-69 next).
4. App logging (levels, tags, a shareable log file, no user data).
5. Class picker: load one class at a time (docs/CLASS_PACKS.md, `StudyPack.loadAll` filter and reload).
6. Local notifications: study and to-do reminders, streaks (no server).
7. iOS: start the Kotlin Multiplatform shared module per docs/CROSS_PLATFORM.md.
