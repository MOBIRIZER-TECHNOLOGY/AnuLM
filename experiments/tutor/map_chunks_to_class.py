"""Maps every open-licence passage in data/edtech/open/chunks.jsonl to the classes and topics it can serve,
using the topics and search words of edtech/syllabus/classes.json (built by build_syllabus.py).

Run (repo root, CPU only, about a minute):
    $P -X utf8 experiments/tutor/map_chunks_to_class.py [--min 3]
Writes (git-ignored):
    data/edtech/open/chunks_by_class.jsonl   one row per passage that serves at least one topic; every source,
                                             licence and attribution field of the input row is kept
    data/edtech/open/class_coverage.json     per class x subject numbers
    data/edtech/open/class_coverage.md       the same as a Markdown table (Classes 10 and 12 first)

How a passage is matched (simple on purpose, so every link can be explained):
  1. Subject gate: the passage's subject tag must be one the app subject accepts (classes.json
     "chunk_subjects": physics/chemistry/biology take "science", EVS takes science and social_science, ...).
  2. Search words: each topic has English words (kw_en; matched case-insensitively at a word start, with a short
     ending allowed: s, es, ed, ing, al, ic) and Hindi words (kw_hi; NFC, matched at a word start, so endings such
     as -ों still match). A Wikipedia-style "(geometry)" in a keyword is dropped for the text and kept for titles.
  3. A topic is served when its words appear in the passage TITLE, or at least 2 different words of the topic
     appear in the text, or one specific word (two words or more, or 8+ letters) appears 3 or more times.
     Score = 2 x title words + different text words + 0.5 x min(extra repeats, 4).
  4. At most 3 topics per class and subject per passage (the best scores), so one long article does not
     count for a whole subject.
  "level" says whether the class is inside the passage's class_hint range; full English Wikipedia and OpenStax
  (adult / college text) also count as fitting up to Class 12. The corpus was fetched for Classes 6-10, so
  almost nothing "fits" Classes 1-5: their keyword coverage is NOT usable study material for small children.
  Precision on a 40-link read of Classes 10 and 12 (2026-12-18): about 3 in 4 links right; the misses are
  passages that use a topic's words in passing ("Zinc" -> chemical kinetics via "half-life").
No model, no GPU, no embeddings. Eval files are not read.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYL = ROOT / "edtech" / "syllabus" / "classes.json"
CHUNKS = ROOT / "data" / "edtech" / "open" / "chunks.jsonl"
OUT_DIR = ROOT / "data" / "edtech" / "open"
KEEP = ("id", "src", "lang", "subject", "title", "url", "licence", "licence_url", "attribution", "share_alike",
        "source_name", "doc_id", "part", "words", "class_hint", "topic", "text")
DEV = "ऀ-ॿ"
EN_END = r"(?:s|es|ed|ing|al|ic|ies)?"
MAX_PER_SUBJECT = 3


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def en_norm(s: str) -> str:
    return s.lower().replace("’", "'").replace("–", "-").replace("—", "-")


def strip_paren(k: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", k).strip()


class Matcher:
    """One regex per language over all keywords; a hit maps back to the topics that use that keyword."""

    def __init__(self, topics: list[dict]):
        self.by_en: dict[str, set[str]] = collections.defaultdict(set)
        self.by_en_title: dict[str, set[str]] = collections.defaultdict(set)
        self.by_hi: dict[str, set[str]] = collections.defaultdict(set)
        for t in topics:
            for k in t["kw_en"]:
                k = en_norm(k)
                self.by_en_title[k].add(t["id"])
                kk = strip_paren(k)
                if len(kk) >= 3:
                    self.by_en[kk].add(t["id"])
            for k in t["kw_hi"]:
                k = nfc(k)
                if len(k) >= 3:
                    self.by_hi[k].add(t["id"])

        def alt(keys):
            return "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))

        self.re_en = re.compile(rf"(?<![a-z0-9])({alt(self.by_en)}){EN_END}(?![a-z0-9])")
        self.re_hi = re.compile(rf"(?<![{DEV}])({alt(self.by_hi)})")
        title_keys = set(self.by_en_title) | set(self.by_en)
        self.re_en_title = re.compile(rf"(?<![a-z0-9])({alt(title_keys)}){EN_END}(?![a-z0-9])")

    def hits(self, text: str, title: str) -> tuple[dict[str, collections.Counter], dict[str, set[str]]]:
        """Per topic: keyword counts in the text, and keywords found in the title."""
        body: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        head: dict[str, set[str]] = collections.defaultdict(set)
        t_en, t_hi = en_norm(text), nfc(text)
        for m in self.re_en.finditer(t_en):
            for tid in self.by_en[m.group(1)]:
                body[tid][m.group(1)] += 1
        for m in self.re_hi.finditer(t_hi):
            for tid in self.by_hi[m.group(1)]:
                body[tid][m.group(1)] += 1
        h_en, h_hi = en_norm(title), nfc(title)
        for m in self.re_en_title.finditer(h_en):
            k = m.group(1)
            for tid in self.by_en_title.get(k, set()) | self.by_en.get(k, set()):
                head[tid].add(k)
        for m in self.re_hi.finditer(h_hi):
            for tid in self.by_hi[m.group(1)]:
                head[tid].add(m.group(1))
        return body, head


def score(body: collections.Counter, head: set[str]) -> float | None:
    distinct = len(body)
    occ = sum(body.values())
    # One word alone counts only when it is specific (two words or more, or 8+ letters) and comes 3+ times:
    # "ohm's law" x3 is a match, "water" x3 is not.
    specific = distinct == 1 and occ >= 3 and any(" " in k or len(k) >= 8 for k in body)
    if not (head or distinct >= 2 or specific):
        return None
    return 2 * len(head) + distinct + 0.5 * min(occ - distinct, 4)


# Sources written for adults or university students (full Wikipedia, OpenStax college books) also suit
# Classes 11-12, although the corpus's class_hint stops at 10.
ADULT_SOURCES = {"english_wikipedia", "openstax_cc_by"}


def hint_range(h, src: str | None = None) -> tuple[int, int] | None:
    if not h:
        return None
    nums = [int(x) for x in re.findall(r"\d+", str(h))]
    if not nums:
        return None
    lo, hi = min(nums), max(nums)
    if src in ADULT_SOURCES:
        hi = 12
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=3, help="passages a topic needs to count as covered")
    ap.add_argument("--chunks", default=str(CHUNKS))
    a = ap.parse_args()

    syl = json.loads(SYL.read_text(encoding="utf-8"))
    cbse = [c for c in syl["classes"] if c["board"] == "cbse"]
    bseb = {c["class"]: c for c in syl["classes"] if c["board"] == "bseb"}
    topics, tmeta = [], {}
    for c in cbse:
        for s in c["subjects"]:
            for ch in s["chapters"]:
                for t in ch["topics"]:
                    topics.append(t)
                    tmeta[t["id"]] = {"class": c["class"], "subject": s["subject"], "chunk_subjects": s["chunk_subjects"],
                                      "chapter": ch["no"], "en": t["en"]}
    m = Matcher(topics)

    per_topic = collections.Counter()
    per_topic_fit = collections.Counter()
    per_topic_lang = collections.defaultdict(collections.Counter)
    per_cs_passages = collections.defaultdict(set)
    per_cs_lang = collections.defaultdict(collections.Counter)
    per_cs_fit = collections.Counter()
    per_cs_licence = collections.defaultdict(collections.Counter)
    n_in = n_out = 0
    out_path = OUT_DIR / "chunks_by_class.jsonl"
    with open(a.chunks, encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            n_in += 1
            body, head = m.hits(r.get("text", ""), r.get("title", ""))
            cands = collections.defaultdict(list)
            for tid in set(body) | set(head):
                meta = tmeta[tid]
                if r.get("subject") not in meta["chunk_subjects"]:
                    continue
                sc = score(body.get(tid, collections.Counter()), head.get(tid, set()))
                if sc is None:
                    continue
                cands[(meta["class"], meta["subject"])].append((sc, tid))
            if not cands:
                continue
            rng = hint_range(r.get("class_hint"), r.get("src"))
            serves = []
            for (cls, subj), lst in sorted(cands.items()):
                lst.sort(key=lambda x: (-x[0], x[1]))
                level = "unknown" if rng is None else ("fits" if rng[0] <= cls <= rng[1] else
                                                       ("above" if cls < rng[0] else "below"))
                bseb_status = next(s.get("bseb") for s in bseb[cls]["subjects"] if s["subject"] == subj)
                for sc, tid in lst[:MAX_PER_SUBJECT]:
                    words = sorted(set(body.get(tid, {})) | head.get(tid, set()))
                    serves.append({"class_ids": [f"cbse-{cls}", f"bseb-{cls}"], "bseb": bseb_status, "class": cls,
                                   "subject": subj, "topic_id": tid, "score": sc, "level": level, "matched": words})
                    per_topic[tid] += 1
                    per_topic_lang[tid][r.get("lang")] += 1
                    if level == "fits":
                        per_topic_fit[tid] += 1
                key = (cls, subj)
                if r["id"] not in per_cs_passages[key]:
                    per_cs_passages[key].add(r["id"])
                    per_cs_lang[key][r.get("lang")] += 1
                    per_cs_licence[key][r.get("licence")] += 1
                    if level == "fits":
                        per_cs_fit[key] += 1
            row = {k: r.get(k) for k in KEEP}
            row["serves"] = serves
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_out += 1

    # ------------------------------------------------------------------ coverage
    rows = []
    for c in cbse:
        for s in c["subjects"]:
            ids = [t["id"] for ch in s["chapters"] for t in ch["topics"]]
            key = (c["class"], s["subject"])
            cov = [i for i in ids if per_topic[i] >= a.min]
            cov_hi = [i for i in ids if per_topic_lang[i]["hi"] >= a.min]
            cov_fit = [i for i in ids if per_topic_fit[i] >= a.min]
            rows.append({
                "class": c["class"], "subject": s["subject"], "topics": len(ids), "covered": len(cov),
                "pct": round(100 * len(cov) / len(ids), 1), "covered_hi": len(cov_hi), "covered_level_fit": len(cov_fit),
                "pct_level_fit": round(100 * len(cov_fit) / len(ids), 1),
                "passages": len(per_cs_passages[key]), "en": per_cs_lang[key]["en"], "hi": per_cs_lang[key]["hi"],
                "level_fits": per_cs_fit[key], "licences": dict(per_cs_licence[key]),
                "missing": [f"{i} {tmeta[i]['en']} ({per_topic[i]})" for i in ids if per_topic[i] < a.min],
            })
    order = {10: 0, 12: 1}
    rows.sort(key=lambda x: (order.get(x["class"], 2 + x["class"]), x["subject"]))
    (OUT_DIR / "class_coverage.json").write_text(json.dumps(
        {"min_passages": a.min, "chunks_in": n_in, "chunks_mapped": n_out, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    md = [f"Coverage of edtech/syllabus/classes.json by data/edtech/open/chunks.jsonl "
          f"({n_out:,} of {n_in:,} passages mapped; a topic is covered with >= {a.min} passages). "
          "cbse-N and bseb-N share topics, so one row serves both.", "",
          "| class | subject | topics | covered | % | covered in Hindi | covered, level fits | % level fits | passages | en | hi | passages, level fits |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['class']} | {x['subject']} | {x['topics']} | {x['covered']} | {x['pct']} | {x['covered_hi']} | "
                  f"{x['covered_level_fit']} | {x['pct_level_fit']} | {x['passages']} | {x['en']} | {x['hi']} | {x['level_fits']} |")
    md += ["", "Topics below the bar (passages):", ""]
    for x in rows:
        if x["missing"]:
            md.append(f"- Class {x['class']} {x['subject']}: " + "; ".join(x["missing"]))
    (OUT_DIR / "class_coverage.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:len(rows) + 4]))
    print(f"\nwrote {out_path.relative_to(ROOT)} ({n_out} rows), class_coverage.json, class_coverage.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
