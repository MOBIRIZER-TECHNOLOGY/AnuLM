"""Fetch Class 6-10 topic articles from English, Simple English and Hindi Wikipedia as plain text.

Licence: every Wikipedia's text is CC BY-SA 4.0. The fetcher asks each wiki's own API
(meta=siteinfo&siprop=rightsinfo) first and stops unless it says "Creative Commons Attribution-Share Alike 4.0";
the answer, the URL and the date go to data/edtech/open/wikipedia/licence_check.json.

Only the articles named in topics.py are fetched (no dumps), through the MediaWiki API:
  1. titles -> canonical page, redirects, disambiguation flag, Hindi language link (50 titles a request)
  2. article text with its revision id for attribution: the latest wikitext, 20 articles a request,
     turned into plain text by wikitext.py (a first run used one plain-text extract per article; those
     cached extracts are still used where present)
Etiquette: User-Agent "AnuLM-edu-research/0.1" (no personal details), one request every GAP seconds
(Wikimedia rate-limits anonymous clients), Retry-After obeyed, maxlag=5, and a disk cache so a rebuild
does not refetch.

Cleaning: reference / "See also" / external-link sections are dropped, "== X ==" becomes "## X", and an
article is cut at a word cap (the lead and first sections carry the school-level part). Output:
data/edtech/open/wikipedia/docs.jsonl, one row per article with attribution, licence and share-alike note.

    python -X utf8 edtech/data/fetch_wiki.py [--wikis en,simple,hi] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse

from common import OPEN, TODAY, cached, get_json, safe_name, save_licence_check, write_jsonl
import topics
import wikitext

OUT = OPEN / "wikipedia"
WIKIS = {"en": "en.wikipedia.org", "simple": "simple.wikipedia.org", "hi": "hi.wikipedia.org"}
LANG = {"en": "en", "simple": "en", "hi": "hi"}
SRC = {"en": "english_wikipedia", "simple": "simple_english_wikipedia", "hi": "hindi_wikipedia"}
NAME = {"en": "English Wikipedia", "simple": "Simple English Wikipedia", "hi": "Hindi Wikipedia (हिन्दी विकिपीडिया)"}
CAP = {"en": 1600, "simple": 2500, "hi": 3000}   # words kept per article
WANT = "Creative Commons Attribution-Share Alike 4.0"
# Wikimedia answers an anonymous User-Agent (no contact details, on purpose) with HTTP 429 above a few
# requests a minute, so: one request every GAP seconds, Retry-After is obeyed (common.http), and article
# text comes 20 articles per request as wikitext (wikitext.py) instead of one plain-text extract each.
GAP = 8.0
BATCH = 20
DROP_SECTIONS = re.compile(
    r"^(see also|references|notes|external links|further reading|bibliography|sources|gallery|citations|"
    r"footnotes|works cited|explanatory notes|related pages|other websites|"
    r"सन्दर्भ|संदर्भ|सन्दर्भ ग्रन्थ|सन्दर्भ सूची|बाहरी कड़ियाँ|बाहरी कडियाँ|बाह्य कड़ियाँ|इन्हें भी देखें|इन्हे भी देखें|"
    r"टिप्पणियाँ|टीका टिप्पणी|स्रोत|ग्रन्थसूची|ग्रंथसूची|यह भी देखें|सन्दर्भ और टिप्पणियाँ|बाहरी सूत्र|"
    r"चित्रदीर्घा|संबंधित लेख)\s*$", re.I)


def api(wiki: str, **params) -> dict:
    params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
    url = f"https://{WIKIS[wiki]}/w/api.php?" + urllib.parse.urlencode(params)
    for k in range(6):
        d = get_json(url, gap=GAP)
        err = d.get("error", {})
        if err.get("code") == "maxlag":
            time.sleep(5 * (k + 1))
            continue
        if err:
            raise RuntimeError(f"{wiki} API error {err}")
        return d
    raise RuntimeError(f"{wiki}: servers busy (maxlag) for {url}")


def licence_check(wikis):
    entries = []
    for w in wikis:
        url = f"https://{WIKIS[w]}/w/api.php?action=query&meta=siteinfo&siprop=rightsinfo&format=json"
        ri = api(w, action="query", meta="siteinfo", siprop="rightsinfo")["query"]["rightsinfo"]
        entries.append({"wiki": WIKIS[w], "evidence_url": url, "licence": ri.get("text"), "licence_url": ri.get("url"),
                        "terms_url": "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
                        "use": ri.get("text") == WANT})
    save_licence_check("wikipedia", entries)
    bad = [e["wiki"] for e in entries if not e["use"]]
    if bad:
        raise SystemExit(f"licence is not {WANT!r} on {bad}: stop")
    return entries


def resolve(wiki: str, titles: list[str], want_hi: bool) -> dict:
    """title -> {title, pageid, missing, disambig, hi}"""
    out = {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        key = OUT / "cache" / wiki / "resolve" / (safe_name("|".join(batch), 40) + ".json")
        params = dict(action="query", titles="|".join(batch), redirects="1", prop="info|pageprops",
                      ppprop="disambiguation")
        if want_hi:
            params.update(prop="info|pageprops|langlinks", lllang="hi", lllimit="max")
        d = json.loads(cached(key, lambda: json.dumps(_all(wiki, params))))
        norm = {x["from"]: x["to"] for x in d.get("normalized", [])}
        redir = {x["from"]: x["to"] for x in d.get("redirects", [])}
        pages = {p["title"]: p for p in d.get("pages", [])}
        for t in batch:
            c = norm.get(t, t)
            c = redir.get(c, c)
            p = pages.get(c, {"missing": True})
            ll = [x["title"] for x in p.get("langlinks", []) if x.get("lang") == "hi"]
            out[t] = {"title": c, "pageid": p.get("pageid"), "missing": bool(p.get("missing") or p.get("invalid")),
                      "disambig": "disambiguation" in p.get("pageprops", {}), "hi": ll[0] if ll else None}
    return out


def _all(wiki, params):
    """Run a query with continuation and merge pages (langlinks can continue)."""
    merged, cont = {"pages": {}, "normalized": [], "redirects": []}, {}
    while True:
        d = api(wiki, **params, **cont)
        q = d.get("query", {})
        merged["normalized"] += q.get("normalized", [])
        merged["redirects"] += q.get("redirects", [])
        for p in q.get("pages", []):
            m = merged["pages"].setdefault(p["title"], p)
            if m is not p:
                m.setdefault("langlinks", []).extend(p.get("langlinks", []))
        if "continue" not in d:
            break
        cont = d["continue"]
    merged["pages"] = list(merged["pages"].values())
    return merged


def fetch_texts(wiki: str, titles: list[str]) -> dict:
    """title -> {title, pageid, revid, text} for many titles: cached single extracts first (older runs),
    the rest as the latest wikitext, BATCH titles a request (with API continuation)."""
    out, need = {}, []
    for t in titles:
        key = OUT / "cache" / wiki / "text" / (safe_name(t) + ".json")
        if key.exists():
            x = extract(wiki, t)
            if x:
                out[t] = x
            continue
        need.append(t)
    for i in range(0, len(need), BATCH):
        batch = need[i:i + BATCH]
        key = OUT / "cache" / wiki / "wikitext" / (safe_name("|".join(batch), 40) + ".json")
        def fetch():
            pages, norm, redir, cont = {}, [], [], {}
            while True:
                d = api(wiki, action="query", prop="revisions|info", rvprop="content|ids", rvslots="main",
                        titles="|".join(batch), redirects="1", **cont)
                q = d.get("query", {})
                norm += q.get("normalized", [])
                redir += q.get("redirects", [])
                for p in q.get("pages", []):
                    m = pages.setdefault(p["title"], p)
                    if m is not p and p.get("revisions"):
                        m["revisions"] = p["revisions"]
                if "continue" not in d:
                    break
                cont = d["continue"]
            return json.dumps({"pages": list(pages.values()), "normalized": norm, "redirects": redir},
                              ensure_ascii=False)
        d = json.loads(cached(key, fetch))
        nm = {x["from"]: x["to"] for x in d["normalized"]}
        rd = {x["from"]: x["to"] for x in d["redirects"]}
        pages = {p["title"]: p for p in d["pages"]}
        for t in batch:
            c = rd.get(nm.get(t, t), nm.get(t, t))
            p = pages.get(c)
            if not p or p.get("missing") or not p.get("revisions"):
                continue
            rv = p["revisions"][0]
            wt = rv.get("slots", {}).get("main", {}).get("content", "")
            out[t] = {"title": p["title"], "pageid": p.get("pageid"), "revid": rv.get("revid"),
                      "text": wikitext.to_text(wt)}
        print(f"  {wiki}: {min(i + BATCH, len(need))}/{len(need)} articles fetched", flush=True)
    return out


def extract(wiki: str, title: str) -> dict | None:
    key = OUT / "cache" / wiki / "text" / (safe_name(title) + ".json")
    d = json.loads(cached(key, lambda: json.dumps(api(
        wiki, action="query", prop="extracts|info", explaintext="1", exsectionformat="wiki", titles=title,
        redirects="1"))))
    pages = d.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    p = pages[0]
    return {"title": p["title"], "pageid": p.get("pageid"), "revid": p.get("lastrevid"), "text": p.get("extract", "")}


def clean(text: str, cap: int) -> str:
    out, words, drop = [], 0, False
    for block in re.split(r"\n(?=={2,}[^=])", text):
        m = re.match(r"(={2,})\s*(.*?)\s*\1\s*\n?", block)
        if m:
            head = m.group(2).strip()
            level = len(m.group(1))
            if DROP_SECTIONS.match(head):
                drop = level  # drop this section and its sub-sections
                continue
            if drop and level > drop:
                continue
            drop = False
            body = block[m.end():]
        else:
            head, body = None, block
        if drop:
            continue
        paras = [re.sub(r"\s+", " ", x).strip() for x in body.split("\n")]
        paras = [x for x in paras if len(x.split()) >= 4 or re.search(r"[.।:]$", x)]
        if not paras:
            continue
        if head:
            out.append(f"## {head}")
        for x in paras:
            out.append(x)
            words += len(x.split())
        if words >= cap:
            break
    text = "\n\n".join(out)
    text = re.sub(r"\{\\displaystyle[^}]*\}", "", text)          # stray TeX from math templates
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikis", default="en,simple,hi")
    ap.add_argument("--limit", type=int, default=0, help="only the first N English titles (testing)")
    args = ap.parse_args()
    wikis = args.wikis.split(",")
    licence_check(wikis)
    en = topics.en_titles()
    if args.limit:
        en = en[:args.limit]
    hi_direct = topics.hi_titles() if not args.limit else topics.hi_titles()[:max(1, args.limit // 5)]
    titles = [t for t, _ in en]
    top_of = {t: tp for t, tp in en}
    jobs = []   # (wiki, title, topic)
    res_en = resolve("en", titles, want_hi="hi" in wikis)
    skipped = {"missing": [], "disambig": []}
    for t in titles:
        r = res_en[t]
        if r["missing"] or r["disambig"]:
            skipped["missing" if r["missing"] else "disambig"].append(f"en:{t}")
            continue
        if "en" in wikis:
            jobs.append(("en", r["title"], top_of[t]))
        if "hi" in wikis and r["hi"]:
            jobs.append(("hi", r["hi"], top_of[t]))
    if "simple" in wikis:
        res_s = resolve("simple", titles, want_hi=False)
        for t in titles:
            r = res_s[t]
            if not r["missing"] and not r["disambig"]:
                jobs.append(("simple", r["title"], top_of[t]))
    if "hi" in wikis:
        res_h = resolve("hi", [t for t, _ in hi_direct], want_hi=False)
        for t, tp in hi_direct:
            r = res_h[t]
            if r["missing"] or r["disambig"]:
                skipped["missing" if r["missing"] else "disambig"].append(f"hi:{t}")
            else:
                jobs.append(("hi", r["title"], tp))
    seen, uniq = set(), []
    for w, title, tp in jobs:
        if (w, title) not in seen:
            seen.add((w, title))
            uniq.append((w, title, tp))
    texts = {}
    for w in wikis:
        got = fetch_texts(w, [t for ww, t, _ in uniq if ww == w])
        texts.update({(w, t): x for t, x in got.items()})
    docs, seen_page = [], set()
    for i, (w, title, tp) in enumerate(uniq):
        x = texts.get((w, title))
        if x and (w, x["pageid"]) in seen_page:
            continue
        if x:
            seen_page.add((w, x["pageid"]))
        if not x:
            skipped["missing"].append(f"{w}:{title}")
            continue
        text = clean(x["text"], CAP[w])
        if len(text.split()) < 60:
            skipped.setdefault("too_short", []).append(f"{w}:{title}")
            continue
        host = WIKIS[w]
        url = f"https://{host}/wiki/" + urllib.parse.quote(x["title"].replace(" ", "_"))
        perma = f"https://{host}/w/index.php?oldid={x['revid']}" if x.get("revid") else url
        docs.append({
            "doc_id": f"{w}wiki:{x['pageid']}", "src": SRC[w], "source_name": NAME[w], "title": x["title"],
            "url": url, "revision_url": perma, "licence": "CC BY-SA 4.0",
            "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "attribution": f"\"{x['title']}\", {NAME[w]}, Wikipedia contributors, CC BY-SA 4.0, {perma} "
                           f"(plain text extract, shortened and split into parts).",
            "share_alike": True, "lang": LANG[w], "subject": tp["subject"], "topic": tp["topic"],
            "class_hint": tp["cls"], "checked": TODAY, "text": text})
    n = write_jsonl(OUT / "docs.jsonl", docs)
    (OUT / "skipped.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {}
    for d in docs:
        k = d["src"]
        by.setdefault(k, [0, 0])
        by[k][0] += 1
        by[k][1] += len(d["text"].split())
    for k, (a, b) in sorted(by.items()):
        print(f"{k}: {a} articles, {b:,} words")
    print(f"skipped: " + ", ".join(f"{k} {len(v)}" for k, v in skipped.items()))
    print(f"wikipedia: {n} docs -> {OUT / 'docs.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
