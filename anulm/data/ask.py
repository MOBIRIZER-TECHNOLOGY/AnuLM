"""One study question as the model must see it: its passage first, its options after it.

The trainer, the phone and the public data read only `question` and `answer`, so a passage or a list of options kept in a field of its
own is lost, and the row teaches the model to guess. Builders call this on every row just before writing. Same layout as the rows the
model already knows: reading rows ("<passage>", an empty line, "Question: ..." or "प्रश्न: ...") and tutor_v14's multiple choice ("(a) ..  (b) ..", "(क) ..  (ख) ..").
"""
from __future__ import annotations

import random


def as_asked(row: dict) -> dict:
    q, opts, passage = row["question"], list(row.get("options") or []), row.get("passage")
    out = dict(row)
    if opts and not all(str(o) in q for o in opts):
        random.Random(row["id"]).shuffle(opts)                       # writers tend to put the right one in the same place
        out["options"] = opts
        q += "\n" + "  ".join(f"({c}) {o}" for c, o in zip("कखगघ" if row["lang"] == "hi" else "abcd", opts))
    if passage and passage not in q:
        q = f"{passage}\n\n{'प्रश्न' if row['lang'] == 'hi' else 'Question'}: {q}"
        del out["passage"]                                           # now inside the question; passage_id still groups the rows
    out["question"] = q
    return out
