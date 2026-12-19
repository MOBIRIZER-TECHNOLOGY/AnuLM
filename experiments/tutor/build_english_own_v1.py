"""Own English questions for Classes 1-10 on the topics language_v1 left empty or thin (written for this app, no outside text).

The questions are in english_own_v1.txt beside this file. Letters, notices and paragraphs must keep to the number of words the
question asks for; that is checked here.

    python -X utf8 experiments/tutor/build_english_own_v1.py    -> data/edtech/english_own_v1/{train,validation}.jsonl
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "edtech" / "qa"), str(Path(__file__).resolve().parent)]
import check_qa as cq                                    # noqa: E402
from anulm.data.ask import as_asked                      # noqa: E402
from anulm.data.licences import check_rows               # noqa: E402
from build_primary_maths_v1 import eval_filter           # noqa: E402

OUT, TEXT = ROOT / "data" / "edtech" / "english_own_v1", Path(__file__).with_name("english_own_v1.txt")
LIMIT = re.compile(r"(\d+) to (\d+) words")


def build() -> list[dict]:
    known = {t["id"] for c in json.load(open(ROOT / "edtech/syllabus/classes.json", encoding="utf-8"))["classes"]
             for s in c["subjects"] for ch in s["chapters"] for t in ch["topics"]}
    rows, tid, extra = [], None, {}
    for line in TEXT.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("@ "):
            tid, extra = line[2:].strip(), {}
            assert tid in known, tid
        elif line.startswith("P "):
            title, passage = (x.strip().replace("\\n", "\n") for x in line[2:].split(" | "))
            extra = {"title": title, "passage": passage, "passage_id": "lp_" + hashlib.sha256(passage.encode()).hexdigest()[:10]}
        else:
            q, a = (x.strip().replace("\\n", "\n") for x in line.split(" => "))
            c = int(tid.split(".")[1])
            rows.append({"question": q, "answer": a, "lang": "en", "class": c, "class_id": f"cbse-{c}", "class_ids": [f"cbse-{c}", f"bseb-{c}"],
                         "topic_id": tid, "subject": "english", "kind": "reading" if extra else "writing" if LIMIT.search(q) else "words" if c < 3 else "grammar",
                         "src": "anulm_written", "generator": "hand", "verified": None, "id": "en0110_" + hashlib.sha256((tid + q).encode()).hexdigest()[:12], **extra})
    assert len({r["id"] for r in rows}) == len(rows)
    wrong = [(len(r["answer"].split()), r["question"]) for r in rows if (m := LIMIT.search(r["question"])) and not int(m[1]) <= len(r["answer"].split()) <= int(m[2])]
    assert not wrong, wrong
    return rows


def main():
    rows = eval_filter(build())
    texts = [{"id": r["id"], "question": t, "answer": ""} for r in rows for t in (r.get("passage", ""), r["answer"]) if t]
    runs = cq.row_runs(texts, cq.EVAL_RUN)
    firsts = {g[0] for g in runs}
    hits = {g for e in cq.eval_strings()[0] for g in cq.found_runs(cq.norm(e).split(), cq.EVAL_RUN, runs, firsts)}
    assert not hits, list(hits)[:3]
    bad = check_rows(rows)
    assert not bad, bad[:5]
    OUT.mkdir(parents=True, exist_ok=True)
    held = {r["id"] for r in rows if int(hashlib.sha256((r.get("passage_id") or r["id"]).encode()).hexdigest(), 16) % 20 == 0}      # a passage stays on one side
    for name, part in (("train", [r for r in rows if r["id"] not in held]), ("validation", [r for r in rows if r["id"] in held])):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(as_asked(x), ensure_ascii=False) + "\n" for x in part)
    print(f"rows {len(rows)} (train {len(rows) - len(held)}, validation {len(held)}); topics {len({r['topic_id'] for r in rows})}; "
          f"kinds {dict(collections.Counter(r['kind'] for r in rows))}; by class {dict(sorted(collections.Counter(r['class'] for r in rows).items()))}")


if __name__ == "__main__":
    main()
