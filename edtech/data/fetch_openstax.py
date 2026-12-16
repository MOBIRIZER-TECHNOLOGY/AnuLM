"""Fetch Class 6-10 relevant chapters of the OpenStax books whose licence is CC BY 4.0.

OpenStax licences differ BY BOOK. In December 2026 almost every current edition (Prealgebra 2e, Elementary
Algebra 2e, Concepts of Biology, Biology 2e, Chemistry 2e, Astronomy 2e, College Physics 2e, Calculus ...)
is CC BY-NC-SA 4.0, which we may not use. The CC BY 4.0 books are the first editions (now "retired" but still
served by OpenStax, and a CC licence cannot be withdrawn for copies already released) plus the high-school
"Physics" and "Statistics". So:

1. Licence check BEFORE fetching: the OpenStax CMS API (openstax.org/apps/cms/api/v2/pages) gives every
   book's licence; the book's own archive JSON (what openstax.org/books/... renders) repeats it. A book is
   fetched only if BOTH say "Creative Commons Attribution License" (no NonCommercial / NoDerivatives).
   All 130 books' licences are written to data/edtech/open/openstax/licence_check.json.
2. Only the chapters listed in BOOKS (Class 6-10 topics) are fetched; review/exercise/answer pages are
   skipped. Raw page JSON is cached under data/edtech/open/openstax/<slug>/.
3. Pages become plain text (htmltext.py, MathML -> a/b, x^2) in data/edtech/open/openstax/docs.jsonl,
   one row per page, with the attribution OpenStax asks for (book, authors, URL, licence).

    python -X utf8 edtech/data/fetch_openstax.py [--list]
"""
from __future__ import annotations

import argparse
import re
import sys

from common import OPEN, TODAY, cached, get_json, save_licence_check, write_jsonl
from htmltext import to_text

CMS = ("https://openstax.org/apps/cms/api/v2/pages/?type=books.Book&limit=250&fields="
       "title,license_name,license_version,license_url,license_text,book_state,cnx_id,webview_rex_link,authors")
RELEASE = "https://openstax.org/rex/release.json"
OUT = OPEN / "openstax"

# uuid -> (short slug, subject, chapters to take, class hint). Chapter numbers are the book's own.
BOOKS = {
    "caa57dab-41c7-455e-bd6f-f443cda5519c": ("prealgebra", "maths", list(range(1, 12)), "6-8"),
    "0889907c-f0ef-496a-bcb8-2a5bb121717f": ("elementary-algebra", "maths", [2, 3, 4, 5, 6, 7, 9, 10], "8-10"),
    "394a1101-fd8f-4875-84fa-55f15b06ba66": ("statistics", "maths", [1, 2, 3], "9-10"),
    "cce64fde-f448-43b8-ae88-27705cceb0da": ("physics", "science", [1, 2, 3, 4, 7, 8, 9, 11, 13, 14, 15, 16,
                                                                     18, 19, 20, 22], "8-10"),
    "85abf193-2bd2-4908-8563-90b8a7ac8df6": ("chemistry", "science", [1, 2, 3, 4, 11, 18, 20], "9-10"),
    "185cbf87-c72e-48f5-b51e-f14f21b5eabd": ("biology", "science", [3, 4, 8, 12, 18, 22, 24, 26, 30, 32, 33,
                                                                     34, 35, 37, 39, 40, 41, 43, 46, 47], "8-10"),
    "2e737be8-ea65-48c3-aa0a-9f35b4c6a966": ("astronomy", "science", [1, 2, 4, 7, 8, 9, 13, 15], "6-8"),
}
SKIP_PAGES = re.compile(r"^(key terms|key equations|key concepts|summary|review questions|review exercises|"
                        r"practice test|exercises|homework|chapter review|critical thinking|"
                        r"performance task|test prep|problems|bringing it together|formula review|"
                        r"solutions|answer key|for further exploration|thinking ahead|figuring for yourself|"
                        r"collaborative group activities|questions and exercises|section summary|"
                        r"visual connection questions|chapter practice|glossary|multiple choice|short answer|extended response|"
                        r"concept items|critical thinking items|practice|chapter test|references)", re.I)
SKIP_CLASS = {"section-exercises", "practice-perfect", "self-check", "be-prepared", "manipulative-math",
              "media-2", "os-eos", "writing", "mixed-practice", "try", "links-to-literacy", "check-understanding",
              "os-review-problems-container", "os-review-conceptual-questions-container", "interactive",
              "watch-physics", "virtual-physics", "boundless-physics", "os-teacher", "snap-lab", "fun-in-physics",
              "work-in-physics", "links-to-physics", "virtual-lab"}
ALLOWED = "Creative Commons Attribution License"


def skip(tag, a, ctx):
    dt = a.get("data-type", "")
    cls = set(a.get("class", "").split())
    if dt in {"media", "footnote-refs", "footnote-ref"} or a.get("role") in {"doc-footnote", "doc-noteref",
                                                                                "doc-endnotes"}:
        return True
    if dt in {"exercise", "problem", "commentary"} and not any(c[1].get("data-type") == "example" for c in ctx):
        return True
    if cls & SKIP_CLASS:
        return True
    return False


def plain(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


def chap_num(title: str):
    m = re.search(r"Chapter\s*</span>\s*(\d+)|Chapter\s+(\d+)", title)
    return int(m.group(1) or m.group(2)) if m else None


DROP_HEADS = re.compile(r"^## (practice problems|check your understanding|concept items|critical thinking items|"
                        r"problems|performance task|multiple choice|short answer|extended response|"
                        r"link to learning|chapter outline|visual connection|art connection|interactive link|"
                        r"virtual physics|watch physics|snap lab|test prep|review questions|section review|"
                        r"media|exercises|try it|footnotes|collaborative exercise|using the ti-8)", re.I)


def tidy(text: str) -> str:
    """Drop exercise-only and link-only sections, figure captions and footnote debris."""
    text = re.sub(r"\(credit[^()]*(\([^()]*\)[^()]*)*\)", "", text, flags=re.I)  # image credits
    text = re.sub(r"\[link\]", "", text)
    out, dropping = [], False
    for p in text.split("\n\n"):
        if p.startswith("## "):
            dropping = bool(DROP_HEADS.match(p))
            if dropping:
                continue
        if dropping:
            continue
        if re.fullmatch(r"[ⓐ-ⓩ\d.\s]*", p) or re.match(r"Figure \d+\.\d+\b", p):
            continue
        out.append(re.sub(r"[ \t]+", " ", p).strip())
    # a heading with nothing under it
    out = [p for i, p in enumerate(out) if not (p.startswith("## ") and (i + 1 == len(out) or out[i + 1].startswith("## ")))]
    return "\n\n".join(out).strip()


def licence_check():
    books = get_json(CMS, gap=0.5)["items"]
    rel = get_json(RELEASE, gap=0.5)
    entries, ok = [], {}
    for b in books:
        e = {"title": b["title"], "uuid": b.get("cnx_id"), "state": b.get("book_state"),
             "licence": b.get("license_name"), "version": b.get("license_version"),
             "licence_url": b.get("license_url"), "licence_text": b.get("license_text"),
             "evidence_url": CMS.split("&fields")[0]}
        if e["uuid"] in BOOKS:
            v = rel["books"].get(e["uuid"], {}).get("defaultVersion")
            arch = get_json(f"https://openstax.org{rel['archiveUrl']}/contents/{e['uuid']}@{v}.json", gap=0.5)
            e["archive_licence"] = arch.get("license")
            e["archive_url"] = f"https://openstax.org{rel['archiveUrl']}/contents/{e['uuid']}@{v}.json"
            good = (e["licence"] == ALLOWED and (arch.get("license") or {}).get("name") == ALLOWED
                    and "/by/" in (arch.get("license") or {}).get("url", ""))
            e["use"] = good
            if good:
                ok[e["uuid"]] = (b, arch, v, rel["archiveUrl"])
        entries.append(e)
    save_licence_check("openstax", entries)
    return ok, entries


def walk(node, out, chap=None, unit_ch=None):
    """Yield (chapter number, page node) for leaf pages."""
    for c in node.get("contents", []):
        n = chap_num(c.get("title", ""))
        if c.get("contents"):
            walk(c, out, n if n is not None else chap)
        else:
            out.append((chap, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="only show the licence check")
    args = ap.parse_args()
    ok, entries = licence_check()
    for e in entries:
        mark = "USE " if e.get("use") else ("skip" if e["uuid"] in BOOKS else "    ")
        print(f"{mark} {e['title'][:60]:60s} {e['licence']} {e['version'] or ''} ({e['state']})")
    missing = [BOOKS[u][0] for u in BOOKS if u not in ok]
    if missing:
        print("licence check failed, not fetched:", missing)
    if args.list:
        return 0
    docs = []
    for u, (b, arch, v, archive) in ok.items():
        slug, subject, chapters, cls = BOOKS[u]
        authors = [a["value"]["name"] for a in b.get("authors", []) if a.get("type") == "author"
                   and a["value"].get("senior_author")] or [a["value"]["name"] for a in b.get("authors", [])][:4]
        rex = (b.get("webview_rex_link") or "").split("/pages/")[0]
        pages = walk(arch["tree"], [])
        n_take = 0
        for ch, p in pages:
            title = plain(p["title"])
            if ch not in chapters or SKIP_PAGES.match(re.sub(r"^[\d.]+\s*", "", title)):
                continue
            pid = p["id"].split("@")[0]
            url = f"https://openstax.org{archive}/contents/{u}@{v}:{pid}.json"
            raw = cached(OUT / slug / f"{pid}.json", lambda: __import__("json").dumps(get_json(url, gap=0.5)))
            pg = __import__("json").loads(raw)
            text = tidy(to_text(pg["content"], skip))
            if len(text.split()) < 60:
                continue
            n_take += 1
            docs.append({
                "doc_id": f"openstax:{slug}:{pid}", "src": "openstax_cc_by", "source_name": "OpenStax",
                "book": arch["title"], "title": f"{arch['title']}: {title}", "chapter": ch,
                "url": f"{rex}/pages/{p.get('slug', pid)}" if rex else url,
                "licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": f"{arch['title']} by {', '.join(authors)}, OpenStax (Rice University), "
                               f"CC BY 4.0. Access for free at {rex or 'openstax.org'}. Text only; images not used."
                               + (f" OpenStax licence note: {arch['title']} {b['license_text'].strip()}." if b.get("license_text") else ""),
                "share_alike": False, "lang": "en", "subject": subject, "class_hint": cls,
                "checked": TODAY, "text": text})
        print(f"{slug}: {n_take} pages")
    n = write_jsonl(OUT / "docs.jsonl", docs)
    words = sum(len(d["text"].split()) for d in docs)
    print(f"openstax: {n} pages, {words:,} words -> {OUT / 'docs.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
