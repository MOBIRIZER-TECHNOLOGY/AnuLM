# Dataset manifest

Made by `python tools/data_registry.py manifest`. A hash marked * covers size, first and last 64 MB only.

| stage | name | rows / tokens | size | sha256 (first 12) | date | languages |
|---|---|---|---|---|---|---|
| multimodal | asr_en_ls460 | 132535 | 45.4 MB | ff12f5af4556 | 2026-11-06 | en 132480, hinglish 55 |
| multimodal | asr_hi | 146350 | 40.6 MB | 3fb8065116ca | 2026-10-29 | hi 145405, en 945 |
| multimodal | caption_v2 | 109344 | 27.9 MB | 34c0f6a8bbb8 | 2026-11-06 | en 109342, hinglish 2 |
| multimodal | vqa_v2 | 47537 | 15.6 MB | 0fd1a647798b | 2026-11-06 | en 47536, hinglish 1 |
| post | multistep | 2919 | 1.2 MB | e3fda75863e8 | 2026-12-12 | en 1464, hi 1011, hi-latn 444 |
| post | reasoning | 2140 | 0.5 MB | 59a5a89a0408 | 2026-12-12 | hi 723, hl 709, en 708 |
| post | toolcall | 15992 | 5.1 MB | cfeaf39b0f01 | 2026-12-11 | en 7424, hi 5971, hi-latn 2597 |
| pretrain | corpus_pilot_math | 0.30B tok | 19,439.3 MB | 40d9c09390ac* | 2026-12-15 |  |
| pretrain | corpus_v2 | 11.31B tok | 22,850.7 MB | e2f9533f24c1* | 2026-09-28 |  |
| pretrain | corpus_v3 | **missing** | | | | |
| pretrain | gsm8k_hindi_bingbangboom |  | 3.4 MB | 6ea1ce0717e8 | 2026-12-14 |  |
| pretrain | gsm8k_indic_hi_therajasekhar |  | 3.9 MB | 8fd34374b907 | 2026-12-14 |  |
| pretrain | math_hindi_clean | 0.00B tok | 12.2 MB | 5e27b3516d72* | 2026-12-15 |  |
| pretrain | math_orca_en_clean | 0.00B tok | 7.7 MB | 274b8f6fad94* | 2026-12-15 |  |
| pretrain | math_worked_v2_clean | 0.00B tok | 15.5 MB | f651874bfa86* | 2026-12-15 |  |
| pretrain | orca_math_200k_microsoft |  | 84.3 MB | 780f9af01eee* | 2026-12-14 |  |
| pretrain | orca_math_hindi_genvr |  | 100.2 MB | c4e984435725* | 2026-12-14 |  |
| sft | chat_v1 | 23022 | 17.5 MB | 89a10dfab258 | 2026-09-30 | en 17889, hi 5133 |
| sft | chat_v6 | 35925 | 33.3 MB | 3647fe56cc6a | 2026-11-06 | en 30920, hi 5005 |
| sft | dolly | 14711 | 12.7 MB | d07e3311f41a | 2026-09-26 | en 14711 |
| sft | intent | 21517 | 3.9 MB | 3ea74b435806 | 2026-10-29 | hi 11514, en 10003 |
| sft | reading_v2 | 112066 | 408.6 MB | 62893bb9f1bf | 2026-11-06 | rc-hi 82369, rc-en 29697 |
| test | agent_commands | 50 | 0.0 MB | 78e2e2269920 | 2026-12-10 | en 31, hi 19 |
| test | agent_gaps | 23 | 0.0 MB | 867fa39ff6f7 | 2026-12-11 | en 16, hi 5, hinglish 2 |
| test | agent_heldout | 42 | 0.0 MB | 850d0cc9487e | 2026-12-10 | en 31, hi 11 |
| test | agent_hinglish | 31 | 0.0 MB | 0557550ec565 | 2026-12-14 | hinglish 22, en 8, hi 1 |
| test | agent_questions | 135 | 0.0 MB | 235adf706209 | 2026-12-15 | en 91, hi 41, hinglish 3 |
| test | agent_safety | 14 | 0.0 MB | cc2a1e8a84e2 | 2026-12-10 | en 10, hi 4 |
| test | agent_spoken | 47 | 0.0 MB | c04f6c5cf3a2 | 2026-12-10 | en 32, hi 12, hinglish 3 |
| test | caption_test | 1000 | 0.2 MB | 1ae65a3923ac | 2026-10-29 | en 1000 |
| test | chat_heldout | 300 | 0.2 MB | ed1133041abb | 2026-09-30 | en 237, hi 63 |
| test | golden_hindi | 600 | 1.1 MB | fd255ba87b81 | 2026-11-03 | hi 600 |
| test | gsm8k_hi_nvidia_test | 1319 | 1.6 MB | 2afbdef4ce2e | 2026-12-14 | hi 1319 |
| test | gsm8k_hindi_bingbangboom_test_main |  | 0.6 MB | 77f4e434d63f | 2026-12-14 |  |
| test | gsm8k_hindi_bingbangboom_test_socratic |  | 0.7 MB | c83cdb7fd12d | 2026-12-14 |  |
| test | gsm8k_indic_hi_therajasekhar_test |  | 0.7 MB | 74520ef15e0c | 2026-12-14 |  |
| test | gsm8k_main_test |  | 0.4 MB | ee7b8da9e381 | 2026-12-14 |  |
| test | gsm8k_socratic_test |  | 0.5 MB | 477dba702820 | 2026-12-14 |  |
| test | indic_gsm8k_hi_ai4bharat_test |  | 15.6 MB | 8e7b36a7b179* | 2026-12-14 |  |
| test | intent_test | 5113 | 0.9 MB | ea158fab821c | 2026-10-29 | en 3080, hi 2033 |
| test | multistep_test | 876 | 0.3 MB | 8e11ed058ad1 | 2026-12-12 | hi 360, en 300, hi-latn 216 |
| test | multistep_test_composed | 705 | 0.3 MB | 0aa879591f3b | 2026-12-11 | hi-latn 273, hi 267, en 165 |
| test | phone_everyday | 40 | 0.0 MB | fe396b9a4ac3 | 2026-12-10 | en 26, hi 14 |
| test | phone_everyday_reworded | 36 | 0.0 MB | 4ad2050c7fd2 | 2026-12-10 | en 27, hi 9 |
| test | phone_model_tools | 65 | 0.0 MB | 49e301273d85 | 2026-12-11 | en 36, hi 28, hi-latn 1 |
| test | phone_smoke | 15 | 0.0 MB | ef6e93142562 | 2026-12-11 | en 11, hi 3, hinglish 1 |
| test | reading_eval_mlqa_hi | 500 | 2.1 MB | 32d572ec0e91 | 2026-09-27 | rc-hi 500 |
| test | reading_eval_squad_en | 500 | 1.0 MB | dfe5772e4082 | 2026-09-27 | rc-en 500 |
| test | reading_heldout | 600 | 1.8 MB | 5222042bf571 | 2026-09-27 | rc-en 303, rc-hi 297 |
| test | reasoning_test | 144 | 0.0 MB | d63dca945351 | 2026-12-12 | en 48, hi 48, hl 48 |
| test | reasoning_validation | 112 | 0.0 MB | edfcd8a0f099 | 2026-12-12 | hl 44, en 38, hi 30 |
| test | toolcall_test | 6322 | 2.0 MB | eb919724aa92 | 2026-12-11 | en 3160, hi 3075, hi-latn 87 |
| test | toolcall_validation | 4307 | 1.4 MB | 3de34d9e8772 | 2026-12-11 | en 2171, hi 2077, hi-latn 59 |
| test | vqa_test | 1000 | 0.3 MB | 3e7fc14ac801 | 2026-10-29 | en 1000 |
| tokenizer | tok_code32k |  | 0.4 MB | 8171b9851c5d | 2026-11-03 |  |
| tokenizer | tok_hi16k_v2 |  | 0.2 MB | 8062f99ffce1 | 2026-11-03 |  |
| tokenizer | tok_multi32k |  | 0.4 MB | 87e572295acb | 2026-11-03 |  |
| tokenizer | tok_multi32k_digits |  | 0.4 MB | 3cb827e0a305 | 2026-12-14 |  |
