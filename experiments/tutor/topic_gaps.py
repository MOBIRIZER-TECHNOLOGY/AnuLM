"""Rows per syllabus topic, so gaps show. Structure: edtech/syllabus/classes.json (CBSE ids, classes 1-10) and kindergarten.json
(576 topics, our own wording, no book text). Each training row should carry: class, subject, topic (topic id), type, lang, src.

    python -X utf8 experiments/tutor/topic_gaps.py data/edtech/<set>/train.jsonl [...] [--min 50]
"""
import argparse
import collections
import json


def topics():
    out = {}
    d = json.load(open("edtech/syllabus/classes.json", encoding="utf8"))
    cl = d["classes"]
    items = cl.items() if isinstance(cl, dict) else [(c.get("class_id"), c) for c in cl]
    for cid, c in items:
        if cid.startswith("cbse-") and int(cid.split("-")[1]) <= 10:
            for s in c["subjects"]:
                for ch in s["chapters"]:
                    for t in ch.get("topics", []):
                        out[t["id"]] = (int(cid.split("-")[1]), s["subject"])
    k = json.load(open("edtech/syllabus/kindergarten.json", encoding="utf8"))
    for s in k["subjects"]:
        for ch in s["chapters"]:
            for t in ch.get("topics", []):
                out[t["id"]] = (0, s["subject"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--min", type=int, default=50)
    a = ap.parse_args()
    tp = topics()
    n = collections.Counter()
    untagged = unknown = 0
    for f in a.files:
        for line in open(f, encoding="utf8"):
            r = json.loads(line)
            t = r.get("topic") or r.get("topic_id")
            if not t:
                untagged += 1
            elif t not in tp:
                unknown += 1
            else:
                n[t] += 1
    cell = collections.defaultdict(lambda: [0, 0, 0, 0])    # (class, subject) -> topics, below --min, with no row, rows
    for t, key in tp.items():
        cell[key][0] += 1
        cell[key][1] += n[t] < a.min
        cell[key][2] += n[t] == 0
        cell[key][3] += n[t]
    print(f"{len(tp)} topics | rows tagged {sum(n.values())}, untagged {untagged}, unknown topic id {unknown}")
    print(f"| class | subject | topics | rows | topics with no row | below {a.min} rows |\n|---|---|---|---|---|---|")
    for (c, s), (tot, low, none, rows) in sorted(cell.items()):
        print(f"| {c} | {s} | {tot} | {rows} | {none} | {low} |")
    print(f"topics with no row: {sum(v[2] for v in cell.values())} of {len(tp)}")
