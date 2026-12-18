# REVIEW: numericals_v18 (Class 9-10 maths and science numericals, en / hi / Hinglish)

Builder: `experiments/tutor/build_numericals_v18.py` (seed 1818, `--per 120`; templates and code only, no model).
Output: `data/edtech/numericals_v18/{train,validation}.jsonl` (git-ignored): **10,897 train, 447 validation**
(validation = 1 id-hash bucket in 25, for `--held` only). Rows: question, answer, lang, language, kind, subject, class, key,
src `anulm_written`, id. Rebuild: `$P -X utf8 experiments/tutor/build_numericals_v18.py` (byte-identical on rerun).

## Why

The tutor was trained on Class 6 only (tutor_v14) and the calculator-step reasoning on everyday sums (calc_v12).
Class 9-10 board numericals (the edtech target, CBSE and Bihar Board) were not in any training set. This set teaches
the model to name the formula, put the question's numbers into it as a calculator step, and give the answer with its
unit, in the language the child asked in. The arithmetic is the calculator's (`<<expr=result>>`, the same steps the
phone's CalcSteps.kt runs), so the 400M model only has to choose the formula and the numbers.

## What is in it

- 37 kinds; maths 5,545 rows (AP n-th term, sum, which term; polynomial value, sum/product of zeros; pair of linear
  equations by cross multiplication; midpoint, section formula; mean, grouped-data mean; probability; cylinder, cone,
  sphere with π = 22/7; simple and compound interest) and science 5,799 (speed, acceleration, s = ut + ½at², force,
  work, power, kinetic and potential energy, momentum, density, pressure; Ohm's law both ways, series and parallel
  resistors, electric power, kWh; lens power; molecular mass, moles).
- Class 10: 5,467, Class 9: 5,157, Class 8 (interest, as revision): 720.
- Languages: English 3,785, Hindi 3,774, Hinglish 3,785 (all three in every kind).
- Per kind (train): accel 344, ap_nth 345, ap_sum 343, ap_which 342, compound_interest 349, cone_vol 165, cross_mult 342, cyl_csa 335, cyl_vol 333, density 345, dist_acc 343, elec_power 148, energy_kwh 355, force 341, grouped_mean 352, ke 350, lens_power 38, mean 347, midpoint 347, molar_mass 40, moles 316, momentum 347, ohm_i 344, ohm_v 346, parallel 77, pe 337, poly_value 346, power 343, pressure 350, probability 347, section 339, series 335, simple_interest 346, speed 117, sphere_vol 3, work 349, zeros 351. Small kinds (sphere 3, lens 38, molar mass 40) are small because only that many distinct
  questions exist in the drawn ranges; nothing is repeated to fill them.

## Checks (all ran)

- Every step re-evaluated by `calc_steps.check_steps`: all pass. Each row's answer was also checked against a key
  computed from the drawn numbers by exact fractions, a different route from the calculator text: all match (the
  builder stops on any mismatch; one did stop it, a negative p(x) read without its sign; fixed in the check).
- No unary minus inside a step (the phone parser is kept to binary operators); negative results only as results.
- Leak check against every eval/test text we may read (31,084: reasoning_set, mobile/eval/*.jsonl, *_test,
  multiquery_eval_*, multistep_reworded*, and the app's own Class 10 pack questions): exact match or a shared 8-word
  run drops the row. 11 dropped. (First run used `\w+` words, which splits Hindi at vowel signs and dropped 970
  Hindi rows on letter fragments; fixed to split on spaces and punctuation.) The private eval is checked by hash:
  `python -m anulm.data.licences check` on both files: 0 problems.
- No duplicate question in train; 0 questions shared by train and validation.
- Read by me: one row per kind (37) and the 6 below. Fixed after reading: "a 2000 W bulb" -> "an electric
  appliance", "a 60 kg ball" -> "an object of mass 60 kg".

## Known limits

- Probability answers are decimals (0.125), not simplified fractions: a fraction would need the model to simplify
  without the calculator.
- Wordings are a few per kind; the model may lean on them. Real board phrasings differ; DIKSHA questions (CC BY)
  could add variety later.
- `1 * 7 * 7` style steps when a coefficient is 1 (correct, a little unnatural).

## Samples

- [mean/hi] 41, 16, 17, 32, 93 का माध्य ज्ञात कीजिए।
  -> माध्य = सभी मानों का योग ÷ मानों की संख्या. <<(41 + 16 + 17 + 32 + 93) / 5=39.8>> माध्य 39.8 है।
- [cross_mult/hl] Cross multiplication se solve karo: 6x + 3y = 27 aur 5x + 7y = 27.
  -> x = (c1b2 - c2b1)/(a1b2 - a2b1), y = (a1c2 - a2c1)/(a1b2 - a2b1). <<(27 * 7 - 27 * 3) / (6 * 7 - 5 * 3)=4>> <<(6 * 27 - 5 * 27) / (6 * 7 - 5 * 3)=1>> Isliye x = 4 aur y = 1.
- [moles/hl] 34 g NH3 mein kitne mole hain? (N = 14, H = 1 u)
  -> NH3 ka molar mass: <<14 + 3 * 1=17>> Mole = mass ÷ molar mass. <<34 / 17=2>> 2 mole hain.
- [ke/hi] 16 m/s से चल रही 22 kg द्रव्यमान की वस्तु की गतिज ऊर्जा ज्ञात कीजिए।
  -> गतिज ऊर्जा = ½mv². <<22 * 16 * 16 / 2=2816>> गतिज ऊर्जा 2816 J है।
- [accel/en] A car's velocity changes from 1 m/s to 16 m/s in 3 s. Find its acceleration.
  -> a = (v - u) ÷ t. <<(16 - 1) / 3=5>> The acceleration is 5 m/s².
- [cyl_vol/hi] त्रिज्या 7 cm और ऊँचाई 13 cm वाले बेलन का आयतन ज्ञात कीजिए। (π = 22/7 लीजिए)
  -> सूत्र: πr²h. <<22 / 7 * 7 * 7 * 13=2002>> उत्तर 2002 cm³ है।
