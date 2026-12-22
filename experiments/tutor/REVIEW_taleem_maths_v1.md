# Review: taleem_maths_v1 (22 Dec 2026)

Source: TaleemSquare k12-math-practice-questions, CC BY 4.0 (`edtech/licences.json` id `taleemsquare_maths`, added today; credit TaleemSquare).
Program-made questions; every row in the source passed its own checker and an independent recomputation. Builder:
`experiments/tutor/build_taleem_maths_v1.py`. English only.

- Used: their train split, 21,586 rows. Their test split (5,508) is not used: scoring only.
- Out: train 19,125, validation 971 (every 20th of a topic). Dropped: 474 above Class 10, 60 repeats, 955 sharing an 8-word run (numbers masked)
  with a schoolbench or tutor eval question, 1 private eval question (`anulm.data.licences`). The 8-word rule is strict on short drill
  questions ("Solve: 4x + 20 = 68"), so most of the 955 are look-alikes rather than copies; strict is the safe side.
- By class (lowest US grade of the band; US grade is close to the Indian class): KG 578, 1: 598, 2: 1,337, 3: 2,435, 4: 2,697, 5: 2,899,
  6: 2,768, 7: 2,256, 8: 2,515, 9: 953, 10: 89. Thin for Classes 9-10.
- Topics: 69 of their 73 topics have one of our syllabus topic ids (`topic_map.tsv`, read through; 10 set by hand where the search words
  picked a wrong one, e.g. Pythagoras -> triangles, sequences -> arithmetic progressions). Not in our syllabus: logarithms, exponential growth,
  inequalities, permutations.
- Read 3 random rows: question, worked steps and answer agree. Notation is American in places (US money, "3rd grade" wording not seen);
  numbers use the Unicode minus "−", which the calculator steps must accept before training.
- Licence check: 19,125 rows, 0 problems.
- Not in any training mode yet; Hindi versions need the local model (GPU) after v27.
