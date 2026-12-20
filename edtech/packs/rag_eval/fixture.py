"""The questions, what they are searched as, the PC's first five passages and the query vectors, for the app's BookSearchTest.

    python -X utf8 edtech/packs/rag_eval/fixture.py <app/src/test/resources>
"""
import json
import sys
from pathlib import Path

import numpy as np
import sweep as S

out, e = Path(sys.argv[1]), S.Pool(S.packs)
with open(out / "rag_eval.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in S.rows:
        f.write(json.dumps({**r, "asked": S.conv[r["q"]], "top": [h["id"] for h in e.hits(r["q"], None)]}, ensure_ascii=False) + "\n")
(out / "rag_eval_vecs.f16").write_bytes(np.stack([S.vec[S.conv[r["q"]]] for r in S.rows]).astype("<f2").tobytes())
