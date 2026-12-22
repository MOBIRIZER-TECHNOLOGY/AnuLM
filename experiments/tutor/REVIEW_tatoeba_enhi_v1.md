# Review: tatoeba_enhi_v1 (English <-> Hindi sentence pairs)

22 Dec 2026. Source: Tatoeba per-language exports (hin_sentences, hin-eng_links, eng_sentences), CC BY 2.0 FR: commercial use allowed with credit.
13,795 linked pairs read, 12,691 kept, both directions: 24,154 train rows and 1,228 validation rows (a sentence is never in both).

| check | result |
|---|---|
| dropped: not for children (sex, drugs, killing, weapons, alcohol, swearing, dating/marriage, prison, theft, "stupid", "hate") | 657 |
| dropped: length (English 2-20 words, Hindi 2-24) / script / missing / duplicate | 406 / 17 / 19 / 1 |
| shares a sentence or an 8-word run with FLORES-200 dev+devtest or any eval file | 4, dropped |
| licence check (also refuses private-eval questions) | 0 problems |
| read by Claude | 45 random English->Hindi pairs: all correct and natural; everyday school-level sentences ("Why were you late this morning?"). A few Hindi spelling slips (बाताऊँगा, खतम), many sentences about "Tom" (Tatoeba's habit), some neutral sentences on religion or countries. |

Limits: Tatoeba Hindi is mostly short spoken sentences; no long or bookish text, so it teaches everyday translation, not chapter text. Hindi digits
appear in a few answers (१६३६). Not yet read by a Hindi teacher.
Used in: v29 (mode v29t, weight 0.10; protected maths and tool-choice shares kept at v24's, mix_shares.py). Scored by translate29 (FLORES chrF, v24 vs v29).
