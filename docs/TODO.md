# AnuLM work plan (to-do)

Kept in step with the phone's team to-do list (`mobile/android/app/src/main/assets/todo_team_v1.json`).

## Reasoning and tool calling (target 90%)

- [x] v16 on the OPPO: reasoning 98.9% (val), tool choice 87.0% (val), phone check all pass
- [ ] v17: more Hinglish tool-choice rows (timer vs reminder, answer vs unsupported); pick on validation
- [ ] Tool calls on the phone: timer, date/time and study questions that still go wrong
- [ ] Calculator checks: the last 7 validation misses (diff, total, compare, weekday, clock)

## Multimodal: AnuLM hears pronunciation

- [x] Plan written: docs/PLAN_AUDIO_PRONUNCIATION.md
- [ ] Step 1: word pronunciation score from AnuLM itself (pron_score.py), test on clear speech
- [ ] Step 1 on the OPPO: 'say it again' marks and pauses in the English section
- [x] speechocean762 downloaded (CC BY 4.0, eval only, data/speech_eval/); Svarah left for now (gated on Hugging Face)
- [ ] Step 2: phoneme task LoRA (AnuLM writes the sounds it heard), overnight GPU run

## Hindi accuracy

- [x] Baseline on the OPPO, FLEURS hi dev: Hindi ear 28.2%, model's ear 41.9% WER
- [x] Hindi reasoning: order questions fixed (96 -> 98% on validation)
- [ ] Lower Hindi speech errors (fine-tune or a better Hindi ear), measured on FLEURS dev
- [ ] Hindi answers and Hindi tool calls checked on the phone

## English सीखो (spoken English)

- [x] Section on the OPPO: listen and say, Hindi to English, 8 role-plays
- [ ] Words with pictures and sound; more sentences (Class 9-10 level)
- [ ] Pronunciation marks from AnuLM (multimodal step 1)

## App and UI

- [x] Bright look, Today's lesson hero card, lettered answer cards, coloured Ask screen
- [ ] Redesign the remaining screens: subject, chapter, settings, onboarding
- [ ] Screen open times on the OPPO; speed up the slow ones
- [ ] Several child profiles; works on a 1 GB RAM phone
- [ ] OCR text preview and fix before the copy check
- [x] To-do lists on the phone (this list)

## Search, memory and agent loop

- [ ] No book open: a near passage instead of the right one ('plants need sunlight'); fix and measure
- [ ] Vector search, memory and agent loop: measure before and after each change

## Release by 31 Dec

- [ ] Release plan: model, app build, phone checks, licences manifest, notes
- [ ] Full phone check and study run on the release build
