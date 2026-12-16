"""A few school-level books from Hindi Wikibooks and Hindi Wikiversity (CC BY-SA 4.0), as plain text.

Same rules as fetch_wiki.py: the wiki's own API states the licence first (saved to
data/edtech/open/wikibooks/licence_check.json), MediaWiki API only, about one request a second, maxlag.
Run it after fetch_wiki.py, not at the same time (one stream of requests to Wikimedia at a time).

Chosen books (a book = a page and its sub-pages):
  hi.wikibooks   हिंदी व्याकरण, हिंदी भाषा का व्यावहारिक व्याकरण, अंग्रेज़ी व्याकरण (English grammar taught in Hindi)
  hi.wikiversity गुरुत्वाकर्षण, आवर्त सारणी, सौर मंडल
Left out on purpose: the "कक्षा ... का गणित" books on hi.wikibooks (chapter names follow NCERT's
Math-Magic books, so the text may follow NCERT's), and general-studies / current-affairs books.

    python -X utf8 edtech/data/fetch_wikibooks.py
"""
from __future__ import annotations

import json
import sys
import urllib.parse

import fetch_wiki as W
from common import OPEN, TODAY, cached, safe_name, save_licence_check, write_jsonl

OUT = OPEN / "wikibooks"
W.WIKIS.update({"hiwb": "hi.wikibooks.org", "hiwv": "hi.wikiversity.org"})
NAME = {"hiwb": "Hindi Wikibooks (विकिपुस्तक)", "hiwv": "Hindi Wikiversity (विकिविश्वविद्यालय)"}
BOOKS = [
    ("hiwb", "हिंदी व्याकरण", "hindi", "व्याकरण: शब्द और पद", "6-10"),
    ("hiwb", "हिंदी भाषा का व्यावहारिक व्याकरण", "hindi", "व्याकरण: वाक्य, वर्ण, विराम", "8-10"),
    ("hiwb", "अंग्रेज़ी व्याकरण", "english", "grammar: parts of speech", "6-10"),
    ("hiwv", "गुरुत्वाकर्षण", "science", "force and laws of motion", "9"),
    ("hiwv", "आवर्त सारणी", "science", "periodic classification of elements", "10"),
    ("hiwv", "सौर मंडल", "science", "stars and the solar system", "6-8"),
]


def pages_of(wiki: str, book: str) -> list[str]:
    key = OUT / "cache" / wiki / "list" / (safe_name(book) + ".json")
    def fetch():
        titles, cont = [book], {}
        while True:
            d = W.api(wiki, action="query", list="allpages", apprefix=book + "/", apnamespace="0",
                      aplimit="max", **cont)
            titles += [p["title"] for p in d["query"]["allpages"]]
            if "continue" not in d:
                return json.dumps(titles, ensure_ascii=False)
            cont = d["continue"]
    return json.loads(cached(key, fetch))


def main():
    wikis = sorted({b[0] for b in BOOKS})
    entries = []
    for w in wikis:
        ri = W.api(w, action="query", meta="siteinfo", siprop="rightsinfo")["query"]["rightsinfo"]
        entries.append({"wiki": W.WIKIS[w], "licence": ri.get("text"), "licence_url": ri.get("url"),
                        "evidence_url": f"https://{W.WIKIS[w]}/w/api.php?action=query&meta=siteinfo&siprop=rightsinfo",
                        "use": ri.get("text") == W.WANT})
    save_licence_check("wikibooks", entries)
    if not all(e["use"] for e in entries):
        raise SystemExit("licence check failed")
    W.OUT = OUT  # cache extracts under wikibooks/
    docs = []
    for w, book, subject, topic, cls in BOOKS:
        for t in pages_of(w, book):
            x = W.extract(w, t)
            if not x:
                continue
            text = W.clean(x["text"], 3000)
            if len(text.split()) < 60:
                continue
            host = W.WIKIS[w]
            url = f"https://{host}/wiki/" + urllib.parse.quote(x["title"].replace(" ", "_"))
            perma = f"https://{host}/w/index.php?oldid={x['revid']}" if x.get("revid") else url
            docs.append({
                "doc_id": f"{w}:{x['pageid']}", "src": "wikibooks_wikiversity", "source_name": NAME[w],
                "title": x["title"], "url": url, "revision_url": perma, "licence": "CC BY-SA 4.0",
                "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "attribution": f"\"{x['title']}\", {NAME[w]}, contributors, CC BY-SA 4.0, {perma} "
                               f"(plain text extract, split into parts).",
                "share_alike": True, "lang": "hi", "subject": subject, "topic": topic, "class_hint": cls,
                "checked": TODAY, "text": text})
        print(f"{w} {book}: {sum(1 for d in docs if d['title'].startswith(book))} pages", flush=True)
    n = write_jsonl(OUT / "docs.jsonl", docs)
    print(f"wikibooks: {n} pages, {sum(len(d['text'].split()) for d in docs):,} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
