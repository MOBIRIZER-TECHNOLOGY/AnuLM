"""Fetch text-bearing DIKSHA items whose OWN licence is CC BY 4.0 or CC BY-SA 4.0 (Class 6 first).

DIKSHA (Ministry of Education) lets uploaders pick one of six Creative Commons licences per item (its
Content Policy, https://diksha.gov.in/term-of-use.html#contentPolicy). We take only items whose licence field
is exactly "CC BY 4.0" or "CC BY-SA 4.0"; NC / ND / "Standard YouTube License" / empty are skipped.

Public API, no key, no account, no terms to accept:
  search  POST https://diksha.gov.in/api/content/v1/search   (filters: grade, licence, medium, type)
  read    GET  https://diksha.gov.in/api/content/v1/read/<id> (re-checks the item's licence before download)
The licence check for every kept item (licence string, URL, date) is saved in
data/edtech/open/diksha/licence_check.json.

Extra rules (owner: no NCERT / CBSE book text):
  - skip e-textbooks and digital textbooks, and any item whose board, channel organisation, author or
    copyright names NCERT, CBSE or CIET, or whose title says NCERT / textbook / solutions;
  - text-bearing types only: ECML question sets and text (questions with options and the marked answer)
    and HTML archives, made in DIKSHA's own editor. PDFs are off by default (see MIMES); with --pdf only
    PDFs with a real text layer are used (scans and legacy-font Hindi PDFs are dropped);
  - any item whose text carries a web address, a © line or a publisher's name is skipped whole.
Downloads are parsed as data only (zip read in memory, JSON, HTML tokens, PDF text): nothing is run.
Kept on disk: the ECML index.json / HTML pages / PDF of each item under data/edtech/open/diksha/raw/<id>/.

    python -X utf8 edtech/data/fetch_diksha.py [--per-class 6:700,7:250,8:250,9:250,10:250]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from collections import Counter

from common import OPEN, TODAY, cached, http, save_licence_check, write_jsonl
from htmltext import latex_to_text, to_text

OUT = OPEN / "diksha"
SEARCH = "https://diksha.gov.in/api/content/v1/search"
READ = "https://diksha.gov.in/api/content/v1/read/"
POLICY = "https://diksha.gov.in/term-of-use.html#contentPolicy"
OK_LIC = {"CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
          "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/"}
MIMES = {"application/vnd.ekstep.ecml-archive": "ecml", "application/vnd.ekstep.html-archive": "html"}
# PDFs are off by default: in a test of 40 Class 6 items, PDFs uploaded by individual teachers held text copied
# from websites (a grammar site, dictionary definitions) under a CC BY label. ECML / HTML items are authored
# in DIKSHA's own editor. --pdf turns them back on (same filters).
PDF = {"application/pdf": "pdf"}
CATS = ["Practice Question Set", "Explanation Content", "Learning Resource", "Course Assessment", "Exam Question"]
SUBJECTS = {  # DIKSHA subject (lower case) -> our subject
    "mathematics": "maths", "maths": "maths", "math": "maths", "science": "science", "general science": "science",
    "biology": "science", "physics": "science", "chemistry": "science", "social science": "social_science",
    "social studies": "social_science", "history": "social_science", "geography": "social_science",
    "political science": "social_science", "civics": "social_science", "economics": "social_science",
    "english": "english", "hindi": "hindi"}
BLOCK = re.compile(r"\b(ncert|cbse|ciet|central board of secondary education|national council of educational)\b", re.I)
BLOCK_NAME = re.compile(r"ncert|textbook|text book|solution|पाठ्यपुस्तक|\bहल\b|web-?links?|contributor|supporter|"
                        r"acknowledg|preface|foreword|credits|cover page|index|प्रस्तावना|आभार", re.I)
# text that came from someone else's website or book: an item carrying these is skipped whole
THIRD_PARTY = re.compile(r"https?://|www\.|\.com\b|\.in/|©|copyright|all rights reserved|byju|vedantu|toppr|"
                         r"meritnation|learncbse|tiwari ?academy|aglasem|jagran ?josh|7esl|wikipedia|"
                         r"oswaal|arihant|s\. ?chand|r\.? ?s\.? aggarwal|rd sharma|full ?marks|"
                         r"सर्वाधिकार|कॉपीराइट", re.I)
MAX_WORDS = 5000       # per item, so a few long modules do not dominate
MAX_PDF_PAGES = 25
MAX_BYTES = {"ecml": 25_000_000, "html": 25_000_000, "pdf": 10_000_000}
FIELDS = ["name", "identifier", "license", "mimeType", "medium", "subject", "gradeLevel", "board", "creator",
          "author", "copyright", "attributions", "organisation", "primaryCategory", "artifactUrl", "size",
          "contentType", "channel", "lastPublishedOn"]
DEVA = re.compile(r"[ऀ-ॿ]")


def search(grade: str, offset: int, limit: int = 100) -> dict:
    body = {"request": {"filters": {
        "status": ["Live"], "gradeLevel": [grade], "license": list(OK_LIC), "medium": ["Hindi", "English"],
        "mimeType": list(MIMES), "primaryCategory": CATS, "objectType": ["Content"]},
        "sort_by": {"identifier": "asc"}, "offset": offset, "limit": limit, "fields": FIELDS}}
    key = OUT / "cache" / "search" / f"{grade.replace(' ', '')}_{'-'.join(sorted(MIMES.values()))}_{offset}.json"
    return json.loads(cached(key, lambda: http(SEARCH, data=json.dumps(body).encode(),
                                               headers={"Content-Type": "application/json"}, gap=0.7).decode()))


def subject_of(item) -> str | None:
    subs = [SUBJECTS.get(s.strip().lower()) for s in item.get("subject") or []]
    subs = [s for s in subs if s]
    return Counter(subs).most_common(1)[0][0] if subs else None


def blocked(item) -> str | None:
    if item.get("license") not in OK_LIC:
        return "licence"
    meta = " ".join(str(item.get(k) or "") for k in ("board", "organisation", "author", "copyright", "creator",
                                                     "attributions"))
    if BLOCK.search(meta):
        return "ncert/cbse"
    if BLOCK_NAME.search(item.get("name", "")):
        return "textbook/solutions title"
    if item.get("mimeType") not in MIMES:
        return "type"
    if not subject_of(item):
        return "subject"
    if (item.get("size") or 0) > MAX_BYTES[MIMES[item["mimeType"]]]:
        return "too big"
    return None


# ------------------------------------------------------------------ extractors
def _html(s: str) -> str:
    return re.sub(r"\s+", " ", to_text(s or "")).strip()


def _cdata(x):
    if isinstance(x, dict) and "__cdata" in x:
        try:
            return json.loads(x["__cdata"])
        except (json.JSONDecodeError, TypeError):
            return x["__cdata"]
    return x


def fmt_question(q, hi: bool) -> str | None:
    data = _cdata(q.get("data"))
    if not isinstance(data, dict):
        return None
    L = ("प्रश्न", "विकल्प", "उत्तर") if hi else ("Question", "Options", "Answer")
    qt = _html((data.get("question") or {}).get("text") if isinstance(data.get("question"), dict) else "")
    if not qt:
        return None
    # fill-in-the-blank: the editor marks the answer inline as [[answer]]; show a blank, give the answer below
    blanks = [x.strip() for x in re.findall(r"\[\[(.*?)\]\]", qt)]
    qt = re.sub(r"\[\[(.*?)\]\]", "____", qt)
    lines = [f"{L[0]}: {qt}"]
    opts = data.get("options")
    if isinstance(opts, list) and opts:
        letters = "कखगघङचछज" if hi else "ABCDEFGH"
        os_, right = [], []
        for i, o in enumerate(opts[:8]):
            t = _html(o.get("text") if isinstance(o, dict) else str(o))
            if not t:
                continue
            os_.append(f"({letters[i]}) {t}")
            if isinstance(o, dict) and o.get("isCorrect"):
                right.append(f"({letters[i]}) {t}")
        if os_:
            lines.append(f"{L[1]}: " + "  ".join(os_))
        if right:
            lines.append(f"{L[2]}: " + "; ".join(right))
    elif isinstance(data.get("answer"), list) and data["answer"]:      # fill in the blank
        lines.append(f"{L[2]}: " + "; ".join(_html(str(a)) for a in data["answer"]))
    elif blanks:
        lines.append(f"{L[2]}: " + "; ".join(blanks))
    elif isinstance(data.get("option"), dict):                         # match the following
        lhs = data["option"].get("optionsLHS") or []
        rhs = data["option"].get("optionsRHS") or []
        pairs = []
        for a in lhs:
            b = next((r for r in rhs if r.get("mapIndex") == a.get("index")), None)
            if b:
                pairs.append(f"{_html(a.get('text'))} - {_html(b.get('text'))}")
        if pairs:
            lines.append(f"{L[2]}: " + "; ".join(pairs))
    return "\n".join(lines)


def ecml_text(index: dict, hi: bool) -> list[str]:
    out = []

    def walk(n):
        if isinstance(n, list):
            for x in n:
                walk(x)
            return
        if not isinstance(n, dict):
            return
        for k, v in n.items():
            if k == "org.ekstep.question":
                for q in (v if isinstance(v, list) else [v]):
                    if isinstance(q, dict):
                        f = fmt_question(q, hi)
                        if f:
                            out.append(f)
            elif k in {"org.ekstep.text", "org.ekstep.richtext"}:
                for t in (v if isinstance(v, list) else [v]):
                    if not isinstance(t, dict):
                        continue
                    raw = t.get("__text") or ""
                    for c in (t.get("config"), t.get("data")):
                        c = _cdata(c)
                        if isinstance(c, dict):
                            raw = raw or c.get("text") or ""
                        elif isinstance(c, str) and "<" in c:
                            raw = raw or c
                    s = _html(raw) if "<" in raw else re.sub(r"\s+", " ", raw).strip()
                    if len(s.split()) >= 3:
                        out.append(s)
            else:
                walk(v)
    walk(index.get("theme", index))
    # repeated boiler-plate texts (instructions on every slide) once only
    seen, keep = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            keep.append(s)
    return keep


def pdf_text(b: bytes) -> str:
    import pymupdf  # PyMuPDF: text layer only
    doc = pymupdf.open(stream=b, filetype="pdf")
    if doc.page_count > MAX_PDF_PAGES:
        doc.close()
        raise ValueError("too many pages")
    pages = [p.get_text("text") for p in doc]
    doc.close()
    text = "\n\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n(?!\n)", " ", text)  # line wraps inside a paragraph
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def hindi_ok(text: str) -> bool:
    """Real Unicode Devanagari, not a legacy-font PDF and not with vowel signs torn from their letters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    deva = sum(1 for c in letters if DEVA.match(c))
    if deva / len(letters) < 0.5:
        return False
    torn = len(re.findall(r"(?<![ऀ-ॿ])[ा-ौ]", text))
    return torn / max(1, deva) < 0.01


def latin_ok(text: str, pdf: bool) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < (200 if pdf else 60):
        return False
    if sum(1 for c in letters if c.isascii()) / len(letters) < 0.85:   # another script (Kannada, Tamil ...)
        return False
    odd = sum(1 for c in text if ord(c) in range(0xE000, 0xF900) or c == "�")
    return odd / len(text) < 0.002


def fetch_item(item) -> tuple[str, list[str]] | tuple[None, str]:
    kind = MIMES[item["mimeType"]]
    cid = item["identifier"]
    raw_dir = OUT / "raw" / cid
    hi = any(m.lower() == "hindi" for m in item.get("medium") or [])
    url = item.get("artifactUrl") or ""
    if not url.startswith("https://"):
        return None, "no artifact url"
    if kind == "pdf":
        b = cached(raw_dir / "item.pdf", lambda: http(url, gap=0.5, timeout=180), binary=True)
        if b[:4] != b"%PDF":
            return None, "not a pdf"
        try:
            text = pdf_text(b)
        except ValueError as e:
            return None, f"pdf {e}"
        except Exception as e:  # broken PDF: skip it
            return None, f"pdf error {type(e).__name__}"
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        return kind, parts
    p = raw_dir / ("index.json" if kind == "ecml" else "pages.json")
    if not p.exists():
        if not url.endswith(".zip"):
            return None, "artifact not a zip"
        b = http(url, gap=0.5, timeout=180)
        z = zipfile.ZipFile(io.BytesIO(b))
        names = z.namelist()
        if kind == "ecml":
            idx = [n for n in names if n.lstrip("/") in {"index.json", "index.ecml"}]
            if not idx:
                return None, "no index"
            raw = z.read(idx[0]).decode("utf-8", "replace")
            if idx[0].endswith(".ecml"):
                return None, "xml ecml"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(raw, encoding="utf-8")
        else:
            pages = {n: z.read(n).decode("utf-8", "replace") for n in names
                     if n.lower().endswith((".html", ".htm")) and z.getinfo(n).file_size < 2_000_000}
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    if kind == "ecml":
        return kind, ecml_text(json.loads(p.read_text(encoding="utf-8")), hi)
    pages = json.loads(p.read_text(encoding="utf-8"))
    return kind, [to_text(v) for k, v in sorted(pages.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", default="6:700,7:300,8:300,9:300,10:300")
    ap.add_argument("--pdf", action="store_true", help="also take PDFs (off: see the note at MIMES)")
    args = ap.parse_args()
    if args.pdf:
        MIMES.update(PDF)
    quota = {f"Class {k}": int(v) for k, v in (x.split(":") for x in args.per_class.split(","))}
    reasons, checks, docs, done = Counter(), [], [], set()   # done: ids already kept (items span grades)
    for grade, want in quota.items():
        # gather candidates, then take a balanced set: by (subject, medium, type) round robin
        cands, off, total = [], 0, None
        while total is None or off < min(total, 4000):
            r = search(grade, off)["result"]
            total = r.get("count", 0)
            items = r.get("content") or []
            if not items:
                break
            for it in items:
                why = blocked(it)
                if why:
                    reasons[why] += 1
                else:
                    cands.append(it)
            off += len(items)
        buckets = {}
        for it in cands:
            k = (subject_of(it), (it.get("medium") or ["?"])[0].lower(), MIMES[it["mimeType"]])
            buckets.setdefault(k, []).append(it)
        order = []
        while any(buckets.values()):
            for k in sorted(buckets, key=lambda k: (k[2] != "ecml", k)):  # questions first in each round
                if buckets[k]:
                    order.append(buckets[k].pop(0))
        taken = 0
        for it in order:
            if taken >= want:
                break
            cid = it["identifier"]
            if cid in done:
                continue
            # licence re-check on the item's own read page, just before the download
            rd = json.loads(cached(OUT / "cache" / "read" / f"{cid}.json",
                                   lambda: http(READ + cid, gap=0.7).decode()))
            c = rd.get("result", {}).get("content", {})
            lic = c.get("license")
            checks.append({"id": cid, "name": it.get("name"), "evidence_url": READ + cid,
                           "page_url": f"https://diksha.gov.in/play/content/{cid}", "licence": lic,
                           "checked": TODAY, "use": lic in OK_LIC})
            if lic not in OK_LIC:
                reasons["licence changed on read"] += 1
                continue
            try:
                kind, parts = fetch_item(it)
            except Exception as e:
                reasons[f"download error {type(e).__name__}"] += 1
                continue
            if kind is None:
                reasons[parts] += 1
                continue
            hi = any(m.lower() == "hindi" for m in it.get("medium") or [])
            parts = [latex_to_text(x) for x in parts if x.strip()]
            parts = [x for x in parts if not (len(x.split()) < 25 and re.search(r"click|क्लिक|next page|अगले पेज|पिछले पेज", x, re.I))]
            text = "\n\n".join(parts)
            if THIRD_PARTY.search(text):
                reasons["third-party marks (web address, ©, publisher name)"] += 1
                continue
            words = text.split()
            if len(words) > MAX_WORDS:
                cut, n = [], 0
                for x in parts:
                    n += len(x.split())
                    if n > MAX_WORDS:
                        break
                    cut.append(x)
                text = "\n\n".join(cut)
            lang = "hi" if hi and DEVA.search(text) else "en"
            if lang == "hi" and not hindi_ok(text):
                reasons["hindi text broken (legacy font or torn vowel signs)"] += 1
                continue
            if lang == "en" and hi:
                reasons["hindi medium but no hindi text"] += 1
                continue
            if lang == "en" and not latin_ok(text, kind == "pdf"):
                reasons["english item without clean latin text (scan, other script)"] += 1
                continue
            if len(text.split()) < 40:
                reasons["too little text"] += 1
                continue
            who = it.get("creator") or it.get("author") or ""
            org = ", ".join(it.get("organisation") or [])
            credit = f"\"{it.get('name', '').strip()}\" by {who}" + (f" ({org})" if org else "") + \
                     f", © {it.get('copyright') or org or 'the author'}, via DIKSHA, Ministry of Education, " \
                     f"Government of India, {lic}, https://diksha.gov.in/play/content/{cid}"
            if it.get("attributions"):
                credit += "; attributions: " + ", ".join(it["attributions"])
            docs.append({
                "doc_id": f"diksha:{cid}", "src": "diksha_cc_by", "source_name": "DIKSHA",
                "title": it.get("name", "").strip(), "url": f"https://diksha.gov.in/play/content/{cid}",
                "licence": lic, "licence_url": OK_LIC[lic], "attribution": credit,
                "share_alike": lic == "CC BY-SA 4.0", "lang": lang, "subject": subject_of(it),
                "class_hint": ",".join(sorted({g.split()[-1] for g in it.get("gradeLevel") or [grade]
                                                if g.split()[-1].isdigit()}, key=int)) or grade.split()[-1], "diksha_type": kind, "diksha_category": it.get("primaryCategory"),
                "board": it.get("board"), "checked": TODAY, "text": text})
            taken += 1
            done.add(cid)
            if taken % 50 == 0:
                print(f"  {grade}: {taken} items", flush=True)
        print(f"{grade}: {len(cands)} candidates, {taken} kept", flush=True)
    save_licence_check("diksha", [{"policy_url": POLICY, "policy_licences": "CC BY 4.0, CC BY-SA 4.0, CC BY-NC 4.0, "
                                   "CC BY-NC-SA 4.0, CC BY-ND 4.0, CC BY-NC-ND 4.0 (per item)",
                                   "taken": sorted(OK_LIC)}] + checks)
    n = write_jsonl(OUT / "docs.jsonl", docs)
    (OUT / "skipped.json").write_text(json.dumps(dict(reasons), ensure_ascii=False, indent=1), encoding="utf-8")
    print("skipped:", dict(reasons))
    by = Counter((d["lang"], d["diksha_type"]) for d in docs)
    print(f"diksha: {n} items {dict(by)}, {sum(len(d['text'].split()) for d in docs):,} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
