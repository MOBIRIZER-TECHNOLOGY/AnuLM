"""tatoeba_enhi_v1: everyday English <-> Hindi sentence pairs from Tatoeba (CC BY 2.0 FR), both directions, for the study tutor's language help.

    python -X utf8 experiments/tutor/build_tatoeba_enhi_v1.py [--raw C:/workspace/AnuLM-raw/translation/tatoeba_2026-12-22]

Pawan, 22 Dec 2026: focus on English to Hindi and Hindi to English, for school children, with data that allows commercial use.
Source: https://downloads.tatoeba.org/exports/per_language/ (hin_sentences, hin-eng_links, eng_sentences), downloaded 22 Dec 2026.
Rows: {"question": <sentence>, "answer": <translation>, "lang": "en-hi" | "hi-en", "src": "tatoeba_cc_by"}; make_qa.PROMPTS gives
"English: ...\\nHindi:" and "Hindi: ...\\nEnglish:". Kept: 2 to 20 words, both sides in the right script, no adult or violent words,
no sentence of FLORES-200 (dev and devtest, the translation test) or of any other eval file (8-word runs too), no private-eval question.
Every 20th English sentence (both directions, all its translations) goes to validation, so a sentence is never in both.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from build_numericals_v18 import eval_texts, runs, words  # noqa: E402
from anulm.data.licences import check_rows  # noqa: E402

RAW = Path("C:/workspace/AnuLM-raw/translation/tatoeba_2026-12-22")
FLORES = [Path("C:/workspace/AnuLM/data/flores_devtest.jsonl")]
FLORES_DIRS = [Path("C:/workspace/AnuLM/data/raw/flores200") / s for s in ("dev", "devtest")]
OUT = ROOT / "data/edtech/tatoeba_enhi_v1"
DEV = re.compile(r"[ऀ-ॿ]")
LAT = re.compile(r"[A-Za-z]")
# Not for a children's tutor: sex, drugs, killing, weapons, swearing, alcohol. Whole words, English side (the Hindi side translates it).
BAD = re.compile(r"\b(sex\w*|naked|nude|kiss\w*|rape\w*|drug\w*|cocaine|heroin|kill\w*|murder\w*|suicide|gun\w*|shoot\w*|bomb\w*|"
                 r"die[ds]?|dead|death|blood\w*|beer|wine|whisk(e)?y|vodka|drunk\w*|alcohol\w*|cigar\w*|smok\w*|damn\w*|hell|shit\w*|fuck\w*|"
                 r"bitch\w*|bastard\w*|stupid|idiot\w*|hate|divorc\w*|pregnan\w*|girlfriend|boyfriend|lover|marr(y|ied|iage)|sexy|prison|jail|"
                 r"steal\w*|stole\w*|thief|thieves|war|weapon\w*|knife|suicid\w*)\b", re.I)


def read_tsv(p: Path) -> dict[str, str]:
    out = {}
    for line in open(p, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 3:
            out[f[0]] = f[2].strip()
    return out


def tests() -> tuple[set, set]:
    ev = list(eval_texts())
    for f in FLORES:
        if f.exists():
            for r in map(json.loads, open(f, encoding="utf-8")):
                ev += [r.get("question", ""), r.get("answer", "")]
    for d in FLORES_DIRS:
        for f in list(d.glob("eng_Latn*")) + list(d.glob("hin_Deva*")):
            ev += [x.strip() for x in open(f, encoding="utf-8")]
    return {" ".join(words(t)) for t in ev if t}, set().union(*(runs(t) for t in ev if t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW)
    a = ap.parse_args()
    hin = read_tsv(a.raw / "hin_sentences.tsv")
    links = [l.split() for l in open(a.raw / "hin-eng_links.tsv", encoding="utf-8") if l.strip()]
    want = {e for _, e in links}
    eng = {}
    for line in open(a.raw / "eng_sentences.tsv", encoding="utf-8"):
        i, _, t = line.rstrip("\n").split("\t", 2)
        if i in want:
            eng[i] = t.strip()
    ev, ev_runs = tests()
    why, pairs, seen = Counter(), [], set()
    for h, e in links:
        hs, es = hin.get(h), eng.get(e)
        if not hs or not es:
            why["missing sentence"] += 1
            continue
        bad = ("length" if not (2 <= len(es.split()) <= 20 and 2 <= len(hs.split()) <= 24) else
               "script" if not DEV.search(hs) or LAT.search(hs) or DEV.search(es) else
               "not for children" if BAD.search(es) else
               "test overlap" if {" ".join(words(es)), " ".join(words(hs))} & ev or (runs(es) | runs(hs)) & ev_runs else
               "duplicate" if (es.lower(), hs) in seen else None)
        if bad:
            why[bad] += 1
            continue
        seen.add((es.lower(), hs))
        pairs.append((e, es, hs))
    parts = {"train": [], "validation": []}
    for e, es, hs in pairs:
        part = "validation" if int(hashlib.sha256(es.lower().encode()).hexdigest(), 16) % 20 == 0 else "train"
        for q, ans, lang in ((es, hs, "en-hi"), (hs, es, "hi-en")):
            h = hashlib.sha256((lang + q + ans).encode()).hexdigest()[:12]
            parts[part].append({"id": f"tat1_{h}", "question": q, "answer": ans, "lang": lang, "src": "tatoeba_cc_by", "tatoeba_eng": e})
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"name": "tatoeba_enhi_v1", "pairs_read": len(links), "pairs_kept": len(pairs), "dropped": dict(why), "files": {},
           "licence": "CC BY 2.0 FR, Tatoeba (https://tatoeba.org), sentences by Tatoeba contributors", "publish": False}
    for name, rs in parts.items():
        bad = check_rows(rs)
        assert not bad, bad[:5]
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs).encode("utf-8")
        (OUT / f"{name}.jsonl").write_bytes(data)
        man["files"][name] = {"rows": len(rs), "sha256": hashlib.sha256(data).hexdigest(), "by_lang": dict(Counter(r["lang"] for r in rs))}
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(man, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
