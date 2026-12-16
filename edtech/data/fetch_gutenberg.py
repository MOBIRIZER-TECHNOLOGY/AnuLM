"""Public-domain English readers (stories and poems for reading practice) from Project Gutenberg.

A book is taken only when it is CLEARLY public domain in BOTH the USA and India:
  - USA: first published before 1931 (works published in 1930 or earlier are public domain in 2026);
  - India (Copyright Act 1957, s.22: life + 60 years, counted from the next 1 January): every author,
    translator and editor of the text died in 1965 or earlier. Death years come from Project Gutenberg's
    own catalogue (pg_catalog.csv, "Authors" column); a book whose text contributors lack a death year
    is skipped (e.g. Ellen C. Babbitt's Jataka Tales, Heidi in Marion Edwards' translation, and
    Tagore story collections translated by several unnamed people).
The check and its evidence (catalogue row, first-publication year, rule) go to
data/edtech/open/gutenberg/licence_check.json.

Access: Project Gutenberg asks robots not to use www.gutenberg.org pages; it allows its catalogue feed and
its mirrors. So the catalogue comes from the PG mirror gutenberg.pglaf.org (cache/epub/feeds/pg_catalog.csv)
and each book's plain text from the same mirror (cache/epub/<n>/pg<n>.txt), a few files, one at a time.
The Project Gutenberg licence header/footer and every line naming Project Gutenberg are removed: what is
left is the public-domain text, which PG's licence page says may then be used without restriction.

    python -X utf8 edtech/data/fetch_gutenberg.py
"""
from __future__ import annotations

import csv
import io
import re
import sys

from common import OPEN, TODAY, cached, http, save_licence_check, write_jsonl

OUT = OPEN / "gutenberg"
MIRROR = "https://gutenberg.pglaf.org"
CATALOG = f"{MIRROR}/cache/epub/feeds/pg_catalog.csv"
# PG number -> (first published, class hint, note). Text contributors' death years are read from the catalogue.
BOOKS = {
    19994: (1919, "6-7", "Aesop's fables retold for children (anonymous adaptation)"),
    18442: (1896, "6-7", "Fifty Famous Stories Retold, James Baldwin"),
    6168: (1912, "6-7", "Fifty Famous People, James Baldwin"),
    7128: (1892, "6-8", "Indian Fairy Tales, Joseph Jacobs"),
    11310: (1919, "6-8", "Hindu Tales from the Sanskrit, tr. S. M. Mitra, ed. N. D'Anvers"),
    236: (1894, "6-8", "The Jungle Book, Rudyard Kipling"),
    2781: (1902, "6-7", "Just So Stories, Rudyard Kipling"),
    902: (1888, "6-8", "The Happy Prince and Other Tales, Oscar Wilde"),
    11: (1865, "6-8", "Alice's Adventures in Wonderland, Lewis Carroll"),
    136: (1885, "6-7", "A Child's Garden of Verses, R. L. Stevenson"),
    6520: (1913, "6-8", "The Crescent Moon, Rabindranath Tagore (his own translation)"),
    7164: (1912, "9-10", "Gitanjali, Rabindranath Tagore (his own translation), intro W. B. Yeats"),
    680: (1905, "8-10", "The Golden Threshold, Sarojini Naidu, intro Arthur Symons"),
    23245: (1882, "8-10", "Ancient Ballads and Legends of Hindustan, Toru Dutt, intro Edmund Gosse"),
    573: (1807, "8-10", "Tales from Shakespeare, Charles and Mary Lamb"),
}
ROLES_IGNORED = ("Illustrator",)   # pictures are not used, so illustrators do not matter
US_CUTOFF, INDIA_LAST_DEATH = 1931, 1965


def contributors(authors: str):
    """'Kipling, Rudyard, 1865-1936; Winter, Milo, 1888-1956 [Illustrator]' -> [(name, death, role)]"""
    out = []
    for a in authors.split(";"):
        a = a.strip()
        if not a:
            continue
        role = re.search(r"\[(.*?)\]", a)
        role = role.group(1) if role else "Author"
        m = re.search(r"(\d{3,4})\??\s*BCE?-(\d{3,4})\??\s*BCE?", a)
        if m:
            out.append((a, -int(m.group(2)), role))
            continue
        m = re.search(r",\s*(\d{4})\??-(\d{4})\??", a)
        out.append((re.sub(r"\s*\[.*?\]", "", a), int(m.group(2)) if m else None, role))
    return out


def strip_pg(text: str) -> str:
    text = text.replace("\r\n", "\n")
    s = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.I)
    e = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if not s or not e:
        raise ValueError("PG markers not found")
    body = text[s.end():e.start()]
    lines = [l for l in body.split("\n") if not re.search(r"gutenberg", l, re.I)]
    body = "\n".join(lines)
    body = re.sub(r"\[Illustration[^\]]*\]", "", body, flags=re.S)
    body = re.sub(r"\[Footnote[^\]]*\]", "", body, flags=re.S)
    body = re.sub(r"_([^_\n]+)_", r"\1", body)          # _italics_
    paras = []
    for p in re.split(r"\n\s*\n", body):
        raw = p.strip("\n")
        if not raw.strip():
            continue
        ls = [l.strip() for l in raw.split("\n")]
        # poems: short lines stay as lines; prose: wrapped lines are joined
        if len(ls) > 1 and sum(len(l) for l in ls) / len(ls) < 45:
            paras.append("\n".join(ls))
        else:
            paras.append(re.sub(r"\s+", " ", " ".join(ls)))
    return "\n\n".join(paras)


def main():
    cat = cached(OUT / "pg_catalog.csv", lambda: http(CATALOG, gap=2.0, timeout=300).decode("utf-8"))
    rows = {int(r["Text#"]): r for r in csv.DictReader(io.StringIO(cat)) if r["Text#"].isdigit()}
    checks, docs = [], []
    for n, (year, cls, note) in BOOKS.items():
        r = rows.get(n)
        if not r:
            checks.append({"pg": n, "use": False, "why": "not in catalogue"})
            continue
        people = [c for c in contributors(r["Authors"]) if c[2] not in ROLES_IGNORED]
        deaths = [d for _, d, _ in people]
        india = bool(people) and all(d is not None and d <= INDIA_LAST_DEATH for d in deaths)
        us = year < US_CUTOFF
        ok = india and us and r["Language"] == "en"
        checks.append({"pg": n, "title": r["Title"], "authors": r["Authors"], "first_published": year,
                       "us_public_domain": us, "india_public_domain": india,
                       "rule": f"US: published before {US_CUTOFF}; India: all text contributors died by "
                               f"{INDIA_LAST_DEATH} (life + 60)",
                       "evidence_url": CATALOG, "landing_page": f"https://www.gutenberg.org/ebooks/{n}",
                       "pg_licence_page": "https://www.gutenberg.org/policy/license.html", "checked": TODAY, "use": ok})
        if not ok:
            print(f"skip {n} {r['Title'][:50]}: us={us} india={india}")
            continue
        raw = cached(OUT / "raw" / f"pg{n}.txt",
                     lambda: http(f"{MIRROR}/cache/epub/{n}/pg{n}.txt", gap=3.0, timeout=180).decode("utf-8", "replace"))
        text = strip_pg(raw)
        title = r["Title"].split("\n")[0].strip()
        who = "; ".join(f"{re.sub(r',\s*\d.*$', '', nm)} ({role.lower()})" for nm, _, role in people)
        docs.append({
            "doc_id": f"gutenberg:{n}", "src": "gutenberg_pd", "source_name": "Public domain (Project Gutenberg text)",
            "title": title, "url": f"https://www.gutenberg.org/ebooks/{n}", "licence": "Public domain (USA and India)",
            "licence_url": "https://creativecommons.org/publicdomain/mark/1.0/",
            "attribution": f"{title} ({year}) by {who}. Public domain in the USA and India; text from Project "
                           f"Gutenberg eBook #{n}, licence header removed.",
            "share_alike": False, "lang": "en", "subject": "english", "topic": "reading: stories and poems",
            "class_hint": cls, "checked": TODAY, "text": text})
        print(f"{n} {title[:50]}: {len(text.split()):,} words")
    save_licence_check("gutenberg", checks)
    k = write_jsonl(OUT / "docs.jsonl", docs)
    print(f"gutenberg: {k} books, {sum(len(d['text'].split()) for d in docs):,} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
