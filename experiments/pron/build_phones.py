"""Phoneme targets for pronunciation step 2 (docs/PLAN_AUDIO_PRONUNCIATION.md): LibriSpeech transcripts written
in ARPAbet with CMUdict, so AnuLM can learn to write the sounds it heard.

    python -X utf8 experiments/pron/build_phones.py
      -> data/speech_ls460_phones.jsonl   (train; from data/speech_ls460.jsonl, LibriSpeech train-clean, CC BY 4.0)
      -> data/speech_devclean_phones.jsonl (validation only; LibriSpeech dev-clean)

Row: the ASR row plus "prompt": " phonemes:" and "text" = the phonemes, words split by " | ", stress digits
dropped (39 ARPAbet phones), e.g. "the cat" -> "DH AH | K AE T". The prompt goes after <|text|>
(speech_encoder.build text_ids), so the same audio can still be transcribed as words without it.
An utterance is kept only if every word is in CMUdict (first pronunciation); words with an apostrophe are looked up
as written ("don't"). Never built from speechocean762 (eval only).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DICT = ROOT / "data" / "lexicon" / "cmudict" / "cmudict.dict"
SETS = [(ROOT / "data" / "speech_ls460.jsonl", ROOT / "data" / "speech_ls460_phones.jsonl"),
        (Path("C:/workspace/AnuLM/data/speech_devclean.jsonl"), ROOT / "data" / "speech_devclean_phones.jsonl")]
PROMPT = " phonemes:"


def load_dict() -> dict[str, str]:
    d = {}
    for l in open(DICT, encoding="utf-8"):
        l = l.split("#")[0].strip()
        if not l:
            continue
        w, *ph = l.split()
        if "(" in w:                       # "read(2)": a second pronunciation; keep the first only
            continue
        d[w] = " ".join(re.sub(r"\d", "", p) for p in ph)
    return d


def phones(text: str, d: dict[str, str]) -> str | None:
    out = []
    for w in text.lower().split():
        p = d.get(w)
        if p is None:
            return None
        out.append(p)
    return " | ".join(out)


def main():
    d = load_dict()
    print(f"cmudict: {len(d):,} words")
    for src, dst in SETS:
        kept = total = 0
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            for l in open(src, encoding="utf-8"):
                r = json.loads(l)
                total += 1
                p = phones(r["text"], d)
                if p is None:
                    continue
                kept += 1
                f.write(json.dumps({**r, "words": r["text"], "text": p, "prompt": PROMPT}, ensure_ascii=False) + "\n")
        print(f"{src.name}: kept {kept:,} of {total:,} ({100 * kept / total:.1f}%) -> {dst}")


if __name__ == "__main__":
    main()
