"""Clean, chunk, tag, de-duplicate and eval-check the open study material.

Reads data/edtech/open/<source>/docs.jsonl (made by fetch_openstax.py, fetch_wiki.py, fetch_wikibooks.py,
fetch_diksha.py, fetch_gutenberg.py) and writes data/edtech/open/chunks.jsonl, one row per chunk:

  id, src (licence-manifest id), text, lang (hi/en), subject, topic, class_hint, words,
  title, url, source_name, licence, licence_url, attribution, share_alike, doc_id, part

- Chunks are 150-500 words, cut at paragraph (then sentence) boundaries; a short tail is merged into the
  previous chunk or the two are split evenly. Headings stay as plain lines.
- Every chunk carries its document's attribution (title, URL, licence, author / "Wikipedia contributors" /
  OpenStax book and authors / DIKSHA creator) and the share-alike flag.
- Language is re-checked per chunk from the script (Devanagari share). Subject/topic come from the
  topic list for Wikipedia; for other sources from the document's subject plus a keyword guess
  (topics.guess_topic); `syllabus_guess` = a CBSE Class 6 / Cambridge Stage 7 topic id from edtech/syllabus/
  when rare keywords clearly match (rough: about 2 in 3 right on a 30-row read; a hint, not a label).
- Duplicates: exact (normalised text) and near (at least half of a chunk's sampled 8-word runs already
  seen in a kept chunk) are dropped; sources are kept in the order of PRIORITY.
- Eval sets (every set named in CLAUDE.md, plus data/edtech/eval_private/): a chunk is dropped when it
  contains a whole eval string of 5+ words, or shares any 8-word run with one (label fields such as
  "topic" and runs made only of numbers are not counted as eval text). Only counts and chunk ids
  are written (data/edtech/open/eval_overlap.json); no eval text is copied anywhere.

    python -X utf8 edtech/data/clean_chunk.py
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from common import OPEN, ROOT, read_jsonl, write_jsonl
import topics

PRIORITY = ["openstax", "wikipedia", "wikibooks", "diksha", "gutenberg"]
SRC_ORDER = ["openstax_cc_by", "simple_english_wikipedia", "english_wikipedia", "hindi_wikipedia", "wikibooks_wikiversity", "diksha_cc_by",
             "gutenberg_pd"]
MIN_W, MAX_W = 150, 500
EVAL_GLOBS = [
    "mobile/eval/*.jsonl", "mobile/eval/**/*.jsonl",
    "data/omni/multistep_test.jsonl", "data/omni/multistep_reworded_test.jsonl",
    "data/omni/multistep_reworded_fresh_s41.jsonl", "data/omni/multiquery_eval_*.jsonl",
    "data/omni/*_test.jsonl", "data/omni/*_test.*.jsonl", "data/*_test*.jsonl", "data/edtech/*_test*.jsonl",
    "experiments/reasoning/reasoning_set.jsonl", "golden/*", "golden/**/*",
    "data/edtech/eval_private/*.jsonl", "data/edtech/eval_private/**/*.jsonl",
]
# metadata fields of eval rows (labels, not eval text): topic names like "linear equations in two variables"
# would otherwise knock out every chunk that names the topic
META_KEYS = {"id", "subject", "topic", "lang", "src", "class", "kind", "type", "category", "marks", "label", "split",
             "source", "file", "path", "image", "audio", "intent", "tool", "name", "chapter", "level", "difficulty"}
DEVA = re.compile(r"[ऀ-ॿ]")
SENT = re.compile(r"(?<=[.!?।])\s+")


# ------------------------------------------------------------------ text helpers
def norm(s: str) -> str:
    """case-fold; punctuation and symbols -> space (Devanagari vowel signs are kept)."""
    s = unicodedata.normalize("NFKC", s).casefold()
    s = "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def words(s: str) -> int:
    return len(s.split())


def lang_of(text: str, default: str) -> str:
    # count every Devanagari code point (vowel signs are not isalpha(), so counting only letters
    # under-counted Hindi and tagged Hindi chunks with some English in them as "en")
    deva = len(DEVA.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if not deva and not latin:
        return default
    return "hi" if deva >= latin else "en"


def split_long(p: str) -> list[str]:
    """A paragraph over MAX_W words -> pieces at sentence ends (or at word MAX_W as a last resort)."""
    if words(p) <= MAX_W:
        return [p]
    out, cur = [], []
    for s in SENT.split(p):
        if cur and words(" ".join(cur + [s])) > MAX_W:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    fixed = []
    for x in out:
        w = x.split()
        while len(w) > MAX_W:
            fixed.append(" ".join(w[:MAX_W // 2 + 100]))
            w = w[MAX_W // 2 + 100:]
        fixed.append(" ".join(w))
    return fixed


def even_split(paras: list[str]) -> list[list[str]]:
    """Split paragraphs into two parts of about equal words (both >= MIN_W when the total allows)."""
    total = sum(words(p) for p in paras)
    acc, i = 0, 0
    for i, p in enumerate(paras):
        if acc + words(p) > total / 2 and acc >= MIN_W:
            break
        acc += words(p)
    else:
        i = len(paras)
    a, b = paras[:i], paras[i:]
    if b and sum(words(p) for p in b) < MIN_W:  # paragraph sizes did not allow it: cut by sentences
        sents = [s for p in paras for s in SENT.split(p)]
        acc, j = 0, 0
        for j, s in enumerate(sents):
            if acc >= total / 2:
                break
            acc += words(s)
        a, b = [" ".join(sents[:j])], [" ".join(sents[j:])]
    return [x for x in (a, b) if x]


def chunk(text: str) -> list[str]:
    paras = []
    for p in text.split("\n\n"):
        p = p.strip()
        if not p:
            continue
        if p.startswith("## "):
            p = p[3:].strip()
            if not p:
                continue
            paras.append(("H", p))
        else:
            for x in split_long(p):
                paras.append(("P", x))
    chunks, cur, cw = [], [], 0
    for kind, p in paras:
        w = words(p)
        # a heading starts a new chunk when the current one is already long enough
        if (kind == "H" and cw >= MIN_W) or (cur and cw + w > MAX_W):
            if cw >= MIN_W or not chunks:
                chunks.append(cur)
            else:  # too short: give it to the previous chunk
                chunks[-1] = chunks[-1] + cur
            cur, cw = [], 0
        cur.append(p)
        cw += w
    if cur:
        chunks.append(cur)
    # fix sizes: short pieces merge back, long merged ones split evenly
    out = []
    for c in chunks:
        if out and sum(words(p) for p in c) < MIN_W:
            out[-1] = out[-1] + c
        else:
            out.append(c)
    final = []
    for c in out:
        n = sum(words(p) for p in c)
        if n > MAX_W:
            parts = even_split(c)
            for part in parts:
                if sum(words(p) for p in part) > MAX_W:
                    final += [[x] for x in split_long(" ".join(part))]
                else:
                    final.append(part)
        else:
            final.append(c)
    res = []
    for c in final:
        # a chunk that ends with a bare heading: move the heading out (drop it)
        while c and words(c[-1]) <= 12 and not re.search(r"[.!?।:]$", c[-1]) and len(c) > 1:
            c = c[:-1]
        t = "\n".join(c).strip()
        if MIN_W <= words(t) <= MAX_W:
            res.append(t)
    return res


# ------------------------------------------------------------------ syllabus map (edtech/syllabus/, read only)
SYL_SUBJ = {"social": "social_science"}
EN_STOP = set("""about above after also among and are as at be been being between both but by can does done each
for from give gives given how into its make makes made many more most much not of off on one only or other our out over
own same some such than that the their them then there these they this those through to two under using very was way
ways what when where which while who why with within without word words your simple basic different kinds types
things thing using use used uses""".split())
HI_STOP = set("""और का की के को में से पर है हैं एक यह वह इस उस तथा या भी तो कि जो कैसे क्या कौन क्यों लिए साथ द्वारा
होना होता होती होते करना करते करती अपने अपनी अपना उनके उनकी जैसे बीच तक नहीं सरल अलग प्रकार""".split())


def _kw(text: str, hi: bool) -> set:
    if hi:
        ws = re.findall(r"[\u0900-\u0963\u0971-\u097f]+", text)
        return {w for w in ws if len(w) >= 3 and w not in HI_STOP}
    ws = re.findall(r"[a-z]+", text.lower())
    return {w.rstrip("s") if len(w) > 4 else w for w in ws if len(w) >= 4 and w not in EN_STOP}


def syllabus_map():
    """Topics from edtech/syllabus/*.json (CBSE Class 6 and Cambridge Stage 7 maps written by another
    helper, our own wording): [(subject, class, topic id, en keywords, hi keywords)]. Used only to add a
    `syllabus` id to chunks that clearly match one topic; the files are read, never changed."""
    d = ROOT / "edtech" / "syllabus"
    out = []
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        cls = str(doc.get("class") or ("7" if "stage" in doc else ""))
        for sub in doc.get("subjects") or []:
            if not isinstance(sub, dict):
                continue
            subj = SYL_SUBJ.get(sub.get("subject"), sub.get("subject"))
            tops = list(sub.get("topics") or [])
            for ch in sub.get("chapters") or []:
                tops += ch.get("topics") or []
            for t in tops:
                if isinstance(t, dict) and t.get("id"):
                    out.append((subj, cls, t["id"], _kw(t.get("en", ""), False), _kw(t.get("hi", ""), True)))
    return out


def syllabus_matcher(syl):
    """chunk -> best topic id, scored by rare shared keywords (idf); None unless clearly matched."""
    import math
    df = collections.Counter(w for x in syl for w in x[3] | x[4])
    n = max(len(syl), 1)
    idf = {w: math.log(n / c) for w, c in df.items()}

    def match(text: str, title: str, subject: str | None, lang: str):
        hi = lang == "hi"
        toks = _kw(f"{title} {text}", hi)
        best, sc, second = None, 0.0, 0.0
        for subj, cls, tid, en, hk in syl:
            if subject and subj and subj != subject:
                continue
            kws = hk if hi else en
            if not kws:
                continue
            hit = kws & toks
            if len(hit) < 4:
                continue
            v = sum(idf[w] for w in hit) / (sum(idf[w] for w in kws) or 1)
            if v > sc:
                best, sc, second = tid, v, sc
            elif v > second:
                second = v
        return best if best and sc >= 0.6 and sc >= second + 0.15 else None
    return match


def eval_strings():
    files = sorted({f for g in EVAL_GLOBS for f in glob.glob(str(ROOT / g), recursive=True) if Path(f).is_file()})
    strs = set()
    for f in files:
        try:
            lines = open(f, encoding="utf-8").read().splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for line in lines:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            stack = [r]
            while stack:
                v = stack.pop()
                if isinstance(v, dict):
                    stack += [x for k, x in v.items() if k not in META_KEYS]
                elif isinstance(v, list):
                    stack += v
                elif isinstance(v, str) and len(v) >= 6 and not re.search(r"\.(jpg|png|wav|flac|mp3|pt|pte)$", v):
                    for part in v.split("\n"):
                        n = norm(part)
                        if n:
                            strs.add(n)
    return strs, [str(Path(f).relative_to(ROOT)) for f in files]


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def trivial(g: str) -> bool:
    """A run of numbers / single letters ("1 2 3 4 5 6 7 8") says nothing about the eval item."""
    return all(t.isdigit() or len(t) == 1 for t in g.split())


def grams(ws: list[str], n: int = 8):
    return [" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)]


# ------------------------------------------------------------------ main
def main():
    ev, ev_files = eval_strings()
    ev_grams = {h64(g) for e in ev for g in grams(e.split()) if not trivial(g)}
    ev_long = [e for e in ev if len(e.split()) >= 5 and not trivial(e)]
    ev_first = collections.defaultdict(list)   # first word -> eval strings, for containment checks
    for e in ev_long:
        ev_first[e.split()[0]].append(e)
    print(f"eval: {len(ev):,} strings from {len(ev_files)} files, {len(ev_grams):,} 8-word runs")
    syl = syllabus_map()
    if syl:
        print(f"syllabus map: {len(syl)} topics from edtech/syllabus/")
    syl_match = syllabus_matcher(syl) if syl else None

    docs = []
    for s in PRIORITY:
        p = OPEN / s / "docs.jsonl"
        if p.exists():
            docs += list(read_jsonl(p))
    docs.sort(key=lambda d: (SRC_ORDER.index(d["src"]) if d["src"] in SRC_ORDER else 99, d["doc_id"]))
    print(f"{len(docs):,} documents")

    seen_exact, seen_near = set(), set()
    stats = collections.Counter()
    drops = collections.defaultdict(list)
    out = []
    for d in docs:
        parts = chunk(d["text"])
        if not parts:
            stats[f"doc_no_chunk:{d['src']}"] += 1
        for i, t in enumerate(parts):
            n = norm(t)
            ws = n.split()
            cid = f"{d['doc_id']}#{i}"
            key = hashlib.sha1(n.encode("utf-8")).hexdigest()
            if key in seen_exact:
                stats[f"dup_exact:{d['src']}"] += 1
                drops["dup_exact"].append(cid)
                continue
            gs = [h64(g) for g in grams(ws)]
            # eval overlap: shared 8-word run, or a whole eval string inside the chunk
            hit = next((1 for g in gs if g in ev_grams), None)
            if not hit:
                padded = f" {n} "
                for w in set(ws):
                    for e in ev_first.get(w, ()):
                        if f" {e} " in padded:
                            hit = 2
                            break
                    if hit:
                        break
            if hit:
                stats[f"eval_overlap:{d['src']}"] += 1
                drops["eval_8gram" if hit == 1 else "eval_contained"].append(cid)
                continue
            sample = [g for g in gs if g % 8 == 0] or gs[:5]
            if sample and sum(1 for g in sample if g in seen_near) >= 0.5 * len(sample):
                stats[f"dup_near:{d['src']}"] += 1
                drops["dup_near"].append(cid)
                continue
            seen_exact.add(key)
            seen_near.update(sample)
            lang = lang_of(t, d["lang"])
            subject, topic, cls = d.get("subject"), d.get("topic"), d.get("class_hint")
            if not topic:
                probe = f"{d['title']}\n{d['title']}\n{t}"   # the page title counts double
                g = topics.guess_topic(probe, subject) or (topics.guess_topic(probe) if not subject else None)
                if g:
                    subject = subject or g[0]
                    topic = g[1]
                    cls = cls or g[2]
            out.append({
                "id": cid, "src": d["src"], "text": t, "lang": lang, "subject": subject or "general",
                "topic": topic or "other", "class_hint": cls, "words": len(t.split()), "title": d["title"],
                "url": d["url"], "source_name": d["source_name"], "licence": d["licence"],
                "licence_url": d["licence_url"], "attribution": d["attribution"], "share_alike": d["share_alike"],
                "doc_id": d["doc_id"], "part": i,
                "syllabus_guess": (syl_match(t, d["title"], subject, lang)
                                   if syl_match and d["src"] != "gutenberg_pd" else None)})
            stats[f"kept:{d['src']}"] += 1
    n = write_jsonl(OPEN / "chunks.jsonl", out)
    (OPEN / "eval_overlap.json").write_text(json.dumps({
        "eval_files": ev_files, "eval_strings": len(ev), "eval_8grams": len(ev_grams),
        "dropped_chunk_ids": {k: v for k, v in drops.items()}, "counts": dict(stats)},
        ensure_ascii=False, indent=1), encoding="utf-8")
    for k in sorted(stats):
        print(f"  {k}: {stats[k]}")
    by = collections.defaultdict(lambda: [0, 0])
    for r in out:
        by[(r["src"], r["lang"])][0] += 1
        by[(r["src"], r["lang"])][1] += r["words"]
    for (s, l), (c, w) in sorted(by.items()):
        print(f"{s:26s} {l}  {c:6,} chunks {w:10,} words")
    print(f"total {n:,} chunks, {sum(r['words'] for r in out):,} words -> {OPEN / 'chunks.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
