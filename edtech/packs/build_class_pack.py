"""Class packs from the mapped open passages (docs/CLASS_PACKS.md): one pack per class and subject, plus the class
manifests and packs/index.json, all under data/packs/classes/ (git-ignored).

    python -X utf8 edtech/packs/build_class_pack.py [--classes 10,12] [--min-score 4] [--sample 20]

Input: data/edtech/open/chunks_by_class.jsonl (experiments/tutor/map_chunks_to_class.py). A passage goes in a
class + subject pack when its link there has score >= --min-score and level "fits" (the class is inside the
passage's class range); it is filed under its best topic only. Passages are split at paragraph / sentence ends
into pieces of at most 180 words (an answer quotes a piece, not a 500-word article); "Learning Objectives"
boilerplate lines are dropped. Every piece keeps src, licence, url and attribution; credits.jsonl has one row per
source document (CC BY and CC BY-SA require the credit; CC BY-SA passages stay CC BY-SA 4.0).

Only open licences already in edtech/licences.json with show allowed; never NCERT / BSEB / UP Board text (they are
not in chunks.jsonl at all). Keyword search only (v1); vectors can be added later with edtech/packs/vectors/embed.py.
--sample N prints N random links per class for a hand check (REVIEW_class_packs_v1.md).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "edtech" / "open" / "chunks_by_class.jsonl"
SYL = ROOT / "edtech" / "syllabus" / "classes.json"
LIC = ROOT / "edtech" / "licences.json"
OUT = ROOT / "data" / "packs" / "classes"
VERSION = 1
CREATED = "2026-12-18"
MAX_WORDS = 180
# Teacher-facing items (D.El.Ed course units, "how to teach X" quizzes): fine for teachers, wrong for a child's pack.
TEACHER = re.compile(r"d\.?\s*el\.?\s*ed|b\.?\s*ed\b|शिक्षक|अध्यापक|सिखाने|छात्रों को|बच्चों में|बच्चे को|छात्र को|शिक्षण|पढ़ाने|teacher|teaching|pedagog", re.I)
PRIMARY_MAX = 5
BOILER = re.compile(r"^((section )?learning objectives|by the end of this section)", re.I)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pieces(text: str) -> list[str]:
    lines, skip = [], False
    for l in (x.strip() for x in text.split("\n")):
        if not l:
            continue
        if BOILER.match(l):              # "Learning Objectives" and its bullet list
            skip = True; continue
        if skip and l.startswith("- "):
            continue
        skip = False
        lines.append(l)
    out, cur = [], []
    for para in lines:
        for sent in re.split(r"(?<=[.!?।])\s+", para):
            w = sent.split()
            if cur and len(cur) + len(w) > MAX_WORDS:
                out.append(" ".join(cur)); cur = []
            cur += w
        if len(cur) >= MAX_WORDS * 0.6:
            out.append(" ".join(cur)); cur = []
    if cur:
        if out and len(cur) < 40:
            out[-1] += " " + " ".join(cur)
        else:
            out.append(" ".join(cur))
    return [p for p in out if len(p.split()) >= 25]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default="10,12")
    ap.add_argument("--min-score", type=float, default=4.0)
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    want = {int(c) for c in a.classes.split(",")}

    syl = json.load(open(SYL, encoding="utf-8"))
    lic = json.load(open(LIC, encoding="utf-8"))
    show_ok = {s["id"] for s in lic["sources"] if s.get("show") and s.get("train") is not None and not s.get("eval_only")}
    topic, subj_meta = {}, {}
    for c in syl["classes"]:
        if c["class"] not in want:
            continue
        for s in c["subjects"]:
            subj_meta[(c["board"], c["class"], s["subject"])] = s
            for ch in s["chapters"]:
                for t in ch["topics"]:
                    topic[t["id"]] = {"chapter_no": ch["no"], "chapter": ch, "t": t, "class": c["class"], "subject": s["subject"]}

    groups = collections.defaultdict(list)          # (class, subject) -> [(row, link)]
    skipped = collections.Counter()
    for l in open(SRC, encoding="utf-8"):
        r = json.loads(l)
        if r["src"] not in show_ok:
            skipped["licence not show"] += 1; continue
        if r["src"].startswith("diksha") and (TEACHER.search(r.get("title", "")) or TEACHER.search(r.get("text", "")[:3000])):
            skipped["teacher-facing"] += 1; continue
        best = {}
        for s in r["serves"]:
            if s["class"] in want and s["level"] == "fits" and s["score"] >= a.min_score and s["topic_id"] in topic:
                k = (s["class"], s["subject"])
                if k not in best or s["score"] > best[k]["score"]:
                    best[k] = s
        for k, s in best.items():
            groups[k].append((r, s))

    OUT.mkdir(parents=True, exist_ok=True)
    built = {}
    for (cls, subj), links in sorted(groups.items()):
        if cls <= PRIMARY_MAX:
            # Classes 1-5: the only matches are DIKSHA quizzes pitched years above the class (square roots for
            # "Numbers 1 to 20"); a child's pack would mislead. Left out until fitting open books (REVIEW_class_packs_v1.md).
            skipped[f"class {cls} {subj}: no fitting open material"] += 1; continue
        rows, credits, topics = [], {}, collections.Counter()
        for r, s in sorted(links, key=lambda x: (x[1]["topic_id"], x[0]["id"])):
            tp = topic[s["topic_id"]]
            lang = r["lang"]
            for n, p in enumerate(pieces(r["text"])):
                rows.append({"id": f"{r['id']}~{n}", "chapter_no": tp["chapter_no"], "chapter": tp["chapter"][lang if lang in ("en", "hi") else "en"],
                             "topic": tp["t"][lang if lang in ("en", "hi") else "en"], "topic_id": s["topic_id"], "lang": lang,
                             "text": p, "keys": " ".join(s.get("matched", [])), "src": r["src"], "licence": r["licence"],
                             "url": r["url"], "attribution": r["attribution"], "title": r.get("title", "")})
                topics[s["topic_id"]] += 1
            credits[r["doc_id"]] = {"doc_id": r["doc_id"], "title": r.get("title", ""), "url": r["url"], "licence": r["licence"],
                                    "licence_url": r.get("licence_url", ""), "attribution": r["attribution"],
                                    "share_alike": bool(r.get("share_alike")), "source": r.get("source_name", r["src"])}
        if not rows:
            continue
        bseb = subj_meta.get(("bseb", cls, subj), {}).get("bseb", "unsure")
        boards = ["cbse", "bseb"] if bseb in ("same", "close") else ["cbse"]
        pack_id = f"{'both' if len(boards) == 2 else 'cbse'}_{cls}_{subj}"
        langs = sorted({r["lang"] for r in rows})
        data = {"chunks.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"),
                "credits.jsonl": "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in credits.values()).encode("utf-8")}
        srcs = sorted({r["src"] for r in rows})
        sa = any(c["share_alike"] for c in credits.values())
        manifest = {
            "pack_id": pack_id, "class": cls, "subject": subj, "boards": boards,
            "class_ids": [f"{b}-{cls}" for b in boards], "stream": None,
            "syllabus": {"file": "edtech/syllabus/classes.json", "version": syl.get("version", 1)},
            "topics": dict(sorted(topics.items())), "lang": "+".join(langs), "version": VERSION, "created": CREATED,
            "licence": {"src": srcs, "share_alike": sa, "credits_file": "credits.jsonl",
                        "summary": "Open passages, each under its own licence (credits.jsonl): " + ", ".join(sorted({c['licence'] for c in credits.values()}))
                                   + (". CC BY-SA passages stay CC BY-SA 4.0." if sa else ".") + " No NCERT, BSEB or UP Board text."},
            "counts": {"chunks": len(rows), "documents": len(credits), "topics": len(topics)},
            "files": {f: {"sha256": sha(b), "size": len(b)} for f, b in data.items()},
            "min_app_version": "0.4.0", "retrieval": "bm25-v1",
        }
        mb = (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        path = OUT / f"{pack_id}_v{VERSION}.pack"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name, b in [("manifest.json", mb)] + list(data.items()):
                info = zipfile.ZipInfo(name, date_time=(2026, 12, 18, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                z.writestr(info, b)
        b = path.read_bytes()
        n_topics = sum(1 for t in topic.values() if t["class"] == cls and t["subject"] == subj)
        built[(cls, subj)] = {"subject": subj, "pack_id": pack_id, "file": path.name, "version": VERSION, "size": len(b),
                              "sha256": sha(b), "lang": "+".join(langs), "topics": n_topics, "topics_covered": len(topics),
                              "bseb": bseb, "boards": boards, "chunks": len(rows)}
        print(f"{path.name:32s} {len(b) / 1e6:5.2f} MB  chunks {len(rows):5d}  docs {len(credits):4d}  topics {len(topics)}/{n_topics}  {'+'.join(langs)}")

    index = []
    for board in ("cbse", "bseb"):
        for cls in sorted(want):
            subs = [v for (c, _), v in sorted(built.items()) if c == cls and board in v["boards"]]
            all_subj = [s for (b, c, s) in subj_meta if b == board and c == cls]
            cid = f"{board}-{cls}"
            m = {"class_id": cid, "board": board, "class": cls,
                 "title": {"en": f"Class {cls}" + (" (Bihar Board)" if board == "bseb" else ""), "hi": f"कक्षा {cls}" + (" (बिहार बोर्ड)" if board == "bseb" else "")},
                 "manifest_version": 1, "syllabus_version": syl.get("version", 1),
                 "languages": sorted({x for s in subs for x in s["lang"].split("+")}),
                 "subjects": [{k: s[k] for k in ("subject", "pack_id", "file", "version", "size", "sha256", "lang", "topics", "topics_covered", "bseb")} for s in subs],
                 "missing_subjects": sorted(set(all_subj) - {s["subject"] for s in subs}),
                 "total_size": sum(s["size"] for s in subs),
                 "licence_summary": "Open passages (CC BY 4.0, CC BY-SA 4.0 Wikipedia, credits in each pack). No NCERT, BSEB or BTBC textbook text.",
                 "min_app_version": "0.4.0"}
            (OUT / f"{cid}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            index.append({"class_id": cid, "title": m["title"], "total_size": m["total_size"], "where": "download"})
    (OUT / "index.json").write_text(json.dumps({"classes": index}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"skipped: {dict(skipped)}")

    if a.sample:
        rnd = random.Random(7)
        for cls in sorted(want):
            ls = [(r, s) for (c, _), v in groups.items() if c == cls for r, s in v]
            for r, s in rnd.sample(ls, min(a.sample, len(ls))):
                t = topic[s["topic_id"]]["t"]
                print(f"[{cls} {s['subject']} {s['topic_id']} {t['en']}] score {s['score']}  <- {r.get('title', '')[:60]} | {r['text'][:140]!r}")


if __name__ == "__main__":
    main()
