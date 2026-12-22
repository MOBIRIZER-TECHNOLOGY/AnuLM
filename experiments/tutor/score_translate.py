"""English <-> Hindi translation of adapter checkpoints (run_agent_multistep.sh), chrF on FLORES-200 devtest.

    python -X utf8 experiments/tutor/score_translate.py ckpt_agent_multistep_v24.pt ckpt_agent_multistep_v29.pt [--limit 300] [--device cuda]

anulm.eval.eval_translate loads plain AnuLM checkpoints; this loads adapters as score_tutor.py does (merged LoRA), asks with the training
prompts ("English: ...\\nHindi:", "Hindi: ...\\nEnglish:"), keeps the first line of the reply and scores with eval_translate.chrf.
FLORES is the translation TEST: never train on it (build_tatoeba_enhi_v1.py drops every pair that shares a sentence or 8 words with it).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from score_tutor import load_model  # noqa: E402
from anulm.data.make_qa import PROMPTS  # noqa: E402
from anulm.eval.eval_translate import chrf  # noqa: E402

FLORES = "C:/workspace/AnuLM/data/flores_devtest.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default=FLORES)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.data, encoding="utf-8")][:a.limit]
    for ck in a.ckpts:
        t0 = time.time()
        complete, _ = load_model(ck, a.device)
        res = {}
        for lang, src, ref in (("en-hi", "question", "answer"), ("hi-en", "answer", "question")):
            hyps = [complete(PROMPTS[lang].format(q=r[src].strip()), 128).strip().split("\n")[0] for r in rows]
            res[lang] = round(chrf(hyps, [r[ref] for r in rows]), 2)
            print(ck, lang, "example:", rows[0][src][:80], "->", hyps[0][:120], flush=True)
        print(f"{ck}: chrF en->hi {res['en-hi']}  hi->en {res['hi-en']}  ({len(rows)} sentences each way, {time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
