"""taleem_maths_v1: TaleemSquare k12-math-practice-questions (CC BY 4.0) cleaned for the tutor, KG to Class 10, English (22 Dec 2026).

    python -X utf8 experiments/tutor/build_taleem_maths_v1.py
        -> data/edtech/taleem_maths_v1/{train,validation}.jsonl, data/edtech/taleem_maths_v1/topic_map.tsv

Only their train split (their test split stays for scoring). Rows whose lowest US grade is above 10 are left out; the class is the lowest
grade of the band (US grade ~ Indian class; K -> 0). Each of their 73 topics gets one of our syllabus topic ids (edtech/syllabus) from the
English search words of the maths topics of those classes; no hit -> topic None (listed in topic_map.tsv). The answer is their worked
solution, then "Answer: ...". Every 20th question of a topic goes to validation. Dropped: exact repeats, and any question that shares an
8-word run (numbers masked) with a schoolbench or tutor eval question, or whose key is a private eval key (anulm.data.licences).
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from tag_topics import syllabus                          # noqa: E402
from anulm.data.licences import check_rows               # noqa: E402

RAW = Path("C:/workspace/AnuLM-raw/school/taleemsquare__k12-math-practice-questions/jsonl/train.jsonl")
OUT = ROOT / "data/edtech/taleem_maths_v1"
mask = lambda q: re.sub(r"[^\w\u0900-\u097f ]+", " ", re.sub(r"\d+", "0", q.lower())).split()
runs = lambda q, n=8: {tuple(mask(q)[i:i + n]) for i in range(len(mask(q)) - n + 1)}


# Where the search words pick a wrong topic or none, set by hand from the titles (None: not in our Classes 1-10 syllabus).
OVERRIDE = {"pythagorean-theorem": "mat.07.04.02", "sequences": "mat.10.02.05", "systems-of-equations": "mat.10.02.02",
            "linear-functions": "mat.09.02.03", "slope": "mat.09.02.03", "expand-binomials": "mat.08.02.02",
            "right-triangle-trig": "mat.10.04.01", "decimal-add-subtract": "mat.05.02.02", "multiply-fractions": "mat.07.01.02",
            "divide-fractions": "mat.07.01.02", "exponential-growth": None, "counting-principles": None, "inequalities": None,
            "logarithms": None}


# KG rows of a K-1 or K-2 topic: the kindergarten topic (our KG has no adding; those rows keep the Class 1 topic).
KG_OVERRIDE = {"count-on": "mat.00.01.06", "compare-numbers": "mat.00.01.05"}


def grade(g):
    return 0 if g in ("K", "PK") else int(g)


def main():
    syl = syllabus()
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    tests = set()
    for f in (ROOT / "data/edtech/eval_private").glob("*.jsonl"):
        for x in map(json.loads, open(f, encoding="utf-8")):
            tests |= runs(x.get("question") or x.get("q") or "")
    # one of our topic ids per TaleemSquare topic
    by_topic = collections.defaultdict(list)
    for r in rows:
        by_topic[r["topic_id"]].append(r)
    tmap = {}
    for tid, rs in by_topic.items():
        lo = grade(rs[0]["grade_band"].split("-")[0])
        hi = min(10, grade(rs[0]["grade_band"].split("-")[-1]))
        text = (rs[0]["topic_name"] + " " + rs[0]["strand"].replace("-", " ") + " " + " ".join(r["question_text"] for r in rs[:30])).lower()
        best, score = None, 0
        for c in range(lo, max(lo, hi) + 1):
            for t in syl.get((c, "maths"), []):
                n = sum(len(re.findall(r"(?<![a-z])" + re.escape(re.sub(r"\s*\([^)]*\)", "", k.lower()).strip()), text)) for k in t.get("kw_en", []) if len(k) >= 3)
                n += 5 * sum(w in rs[0]["topic_name"].lower() for w in re.findall(r"[a-z]{5,}", t["en"].lower()))
                if n > score:
                    best, score = t, n
        if tid in OVERRIDE:
            best = next((t for c in range(11) for t in syl.get((c, "maths"), []) if t["id"] == OVERRIDE[tid]), None)
        tmap[tid] = (best["id"] if best else None, best["en"] if best else "", rs[0]["topic_name"], rs[0]["grade_band"], len(rs))
    out, seen, drop = {"train": [], "validation": []}, set(), collections.Counter()
    per = collections.Counter()
    for r in rows:
        lo = grade(r["grade_band"].split("-")[0])
        if lo > 10:
            drop["above class 10"] += 1
            continue
        q = r["question_text"].strip()
        if r["choices"]:
            q += "\nChoices: " + "; ".join(map(str, r["choices"]))
        if q in seen:
            drop["repeat"] += 1
            continue
        if runs(q) & tests:
            drop["near an eval question"] += 1
            continue
        seen.add(q)
        steps = "\n".join(f"{i}. {s['text']} {s.get('math') or ''}".strip() for i, s in enumerate(r["worked_solution"], 1))
        per[r["topic_id"]] += 1
        part = "validation" if per[r["topic_id"]] % 20 == 0 else "train"
        out[part].append({"question": q, "answer": f"{steps}\nAnswer: {r['answer']}", "lang": "en", "class": lo, "subject": "maths",
                          "topic_id": KG_OVERRIDE.get(r["topic_id"], tmap[r["topic_id"]][0]) if lo == 0 else tmap[r["topic_id"]][0], "type": "method", "kind": r["topic_id"], "level": r["level_label"],
                          "src": "taleemsquare_maths", "id": "tq_" + r["question_id"]})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rs in out.items():
        bad = check_rows(rs)
        idx = {int(m.group(1)) for m in (re.match(r"row (\d+): question is in the private eval set", b) for b in bad) if m}
        assert len(idx) == len(bad), bad[:5]                   # anything else than a private eval question stops the build
        drop["private eval question"] += len(idx)
        rs = [x for i, x in enumerate(rs) if i not in idx]
        out[name] = rs
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rs)
    with open(OUT / "topic_map.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("taleem_topic\tgrades\trows\tour_topic\tour_title\ttheir_title\n")
        for tid, (ours, title, theirs, band, n) in sorted(tmap.items(), key=lambda x: str(x[1][0])):
            f.write(f"{tid}\t{band}\t{n}\t{ours}\t{title}\t{theirs}\n")
    print({k: len(v) for k, v in out.items()}, "dropped", dict(drop), "| topics untagged:", sum(v[0] is None for v in tmap.values()), "of", len(tmap))
    print("by class", sorted(collections.Counter(x["class"] for x in out["train"]).items()))


if __name__ == "__main__":
    main()
