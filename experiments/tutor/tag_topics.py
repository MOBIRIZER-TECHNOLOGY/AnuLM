"""Give school rows without a topic id one from the syllabus (edtech/syllabus/classes.json), as a side file: the training files the queue reads
are not changed. Rows of one generator kind share a topic: the topic of the row's class and subject whose English search words (kw_en) occur
in most of that kind's questions. Kinds with no hit stay untagged. Prints kind -> topic so the mapping can be checked by eye.

    python -X utf8 experiments/tutor/tag_topics.py numericals_v18     -> data/edtech/topic_tags/numericals_v18.jsonl
"""
import collections
import json
import re
import sys

sys.path.insert(0, "experiments/tutor")
from topic_gaps import topics  # noqa: E402


def syllabus():
    d = json.load(open("edtech/syllabus/classes.json", encoding="utf8"))["classes"]
    items = d.items() if isinstance(d, dict) else [(c["class_id"], c) for c in d]
    out = collections.defaultdict(list)                     # (class, subject) -> topics
    for cid, c in items:
        if cid.startswith("cbse-"):
            for s in c["subjects"]:
                for ch in s["chapters"]:
                    out[(int(cid.split("-")[1]), s["subject"])] += ch.get("topics", [])
    k = json.load(open("edtech/syllabus/kindergarten.json", encoding="utf8"))       # class 0
    for s in k["subjects"]:
        for ch in s["chapters"]:
            out[(0, s["subject"])] += ch.get("topics", [])
    return out


# Kinds whose questions use none of the topic's search words, set by hand from the topic titles.
OVERRIDE = {"ap_which": "mat.10.02.05", "cross_mult": "mat.10.02.02", "section": "mat.10.03.02", "mean": "mat.09.05.03",
            "simple_interest": "mat.08.03.01", "density": "sci.09.03.03", "pressure": "sci.09.03.03", "speed": "sci.09.03.01",
            "ohm_i": "sci.10.04.01", "ohm_v": "sci.10.04.01", "series": "sci.10.04.02", "parallel": "sci.10.04.02",
            "elec_power": "sci.10.04.03", "energy_kwh": "sci.10.04.03"}


def main(name):
    rows = [json.loads(l) for l in open(f"data/edtech/{name}/train.jsonl", encoding="utf8")]
    syl = syllabus()
    by_kind = collections.defaultdict(list)
    for r in rows:
        by_kind[(r.get("kind"), int(r["class"]), r["subject"])].append(r)
    pick = {}
    for (kind, cls, subj), rs in sorted(by_kind.items(), key=lambda x: str(x[0])):
        en = [r["question"].lower() for r in rs if r.get("lang", "en") == "en"] or [r["question"].lower() for r in rs]
        best, hits = None, 0
        for t in syl.get((cls, subj), []):
            pats = [re.compile(r"(?<![a-z])" + re.escape(re.sub(r"\s*\([^)]*\)", "", k.lower()).strip())) for k in t["kw_en"] if len(k) >= 3]
            n = sum(any(p.search(q) for p in pats) for q in en)
            if n > hits:
                best, hits = t, n
        pick[(kind, cls, subj)] = best["id"] if best else OVERRIDE.get(kind)
        print(f"{str(kind):22s} c{cls:<2d} {subj:8s} {len(rs):5d} rows -> {best['id'] + '  ' + best['en'][:60] if best else (OVERRIDE.get(kind) or 'untagged') + '  (by hand)'}  ({hits}/{len(en)})")
    with open(f"data/edtech/topic_tags/{name}.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            t = pick[(r.get("kind"), int(r["class"]), r["subject"])]
            f.write(json.dumps({"id": r["id"], "class": int(r["class"]), "subject": r["subject"], "topic": t}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
