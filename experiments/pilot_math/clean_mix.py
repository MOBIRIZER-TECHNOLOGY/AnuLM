"""Filters for the 1B math decay slice: the heuristics of MIX_NOTES.md section 5 as code.

    python -I experiments/pilot_math/clean_mix.py --measure         # sample, filter, write data/pilot_math/clean/measure.{json,md}
    python -I experiments/pilot_math/clean_mix.py --apply-sample    # the same, plus the kept documents encoded with
                                                                    # data/multi32k_digits.json as clean/sample_{finemath,hindi}.u16

Library (a later build imports these; the CLI only measures them on samples):

    hindi_ok(text, wiki=False) -> (bool, reason)   F1 film/entertainment, F2 adult, F3 chrome; wiki=True adds the
                                                   biography-lead rule MIX_NOTES reserves for Hindi Wikipedia.
                                                   General prose only: it raises ValueError on a Hindi math QA
                                                   document (is_hindi_math_qa), so word problems about films, songs
                                                   and cricket matches can never be dropped by F1
    hindi_math_qa_ok(text)     -> (bool, reason)   the filter for Hindi math QA (hindi_math, GSM8K translations):
                                                   F2 adult and F3 chrome only, never F1
    filter_doc(kind, text)     -> (bool, reason)   dispatch by source class (FILTERS): the one entry point a build
                                                   should use; "hindi_math_qa" maps to hindi_math_qa_ok
    english_ok(text)           -> (bool, reason)   F3 chrome only (fineweb-edu is otherwise clean, MIX_NOTES section 4)
    strip_chrome(text)         -> str              FineMath forum chrome lines and \\phantom{\\rule..} junk removed
    finemath_ok(text, ids=None, **thresholds) -> (bool, reason)
                                                   >= 20-digit numbers, digit-token density, repeated 8-grams, repeated
                                                   lines; `ids` = digit-tokenizer encoding of `text`, else encoded here
    clean_finemath(text)       -> (ok, reason, clean_text, ids)   strip, encode, check: what a build should call per document

FineMath loop thresholds (review 2026-12-15, experiments/pilot_math/REVIEW.md item 4): the strict MIX_NOTES values
8 / 3 stay the defaults. A hand check of 100 random documents kept at the proposed 16 / 6 found 12 in the 8/3..16/6
band, 7 of them junk (a repeated essay-service ad, a MATLAB Cody listing, two GeeksforGeeks code dumps of backtick
debris, a matrix page whose formulas were lost leaving "Thus, is a symmetric matrix." x4, a tutor profile, an NRICH
"Stage: 2 Challenge Level:" listing); 100 random documents kept at 8 / 3 had none (max 8-gram repeat 7, max line
repeat 2). 16 / 6 keeps 78% of FineMath tokens, 8 / 3 51%: cleaner over more.

Every threshold and regex is a module constant named in the measurement report. Where MIX_NOTES gives a regex it is
copied verbatim; where it gives only a description the pattern is written here and marked "written here". Two
translations of the notes' FineMath rules to whole documents are made explicit:

  * the n-gram and line loop rules are evaluated per 1024-token window (stride 512), the unit MIX_NOTES section 3
    measured them on ("... hits 24% of FineMath-like windows, so start strict at >= 8x"); a document is dropped when
    any of its windows fires. Counted over whole documents instead, a long document accumulates repeats that are not
    loops (the measurement reports both);
  * the digit-density rule is evaluated over the whole document but exempts documents under DIGIT_DENSITY_MIN_TOKENS
    (512) tokens: a GSM8K item is ~150 tokens and 26% digit tokens by nature (notes, section 2), so without the floor
    the rule removes 11% of GSM8K; the pages the rule targets (number-property tables, base conversions, spreadsheet
    dumps) are long.

Sampling for --measure: FineMath-4+ documents come from the pinned shard files already in data/pilot_math/raw
(no download); Hindi and English documents come from the source regions of data/v2/train.u16 (build_v2.py wrote the
sources one after another, so data/v2/meta.json gives each region's offsets), decoded with multi32k like
build_mix.docs_from_u16 does. Downloaded parquet is read with pyarrow only; run this with `python -I`.

Reviewed 2026-12-15 (experiments/pilot_math/REVIEW.md).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "pilot_math" / "clean"
RAW = ROOT / "data" / "pilot_math" / "raw"
V2 = ROOT / "data" / "v2"
TOK_NEW = ROOT / "data" / "multi32k_digits.json"
TOK_OLD = ROOT / "data" / "multi32k.json"
EOS = 32767
FINEMATH_SHARDS = ("train-00000-of-00064.parquet", "train-00001-of-00064.parquet")
V2_SOURCE_ORDER = ("english", "hindi_web", "hindi_wiki", "python")   # build_v2.SOURCES, written in this order
RULES_VERSION = "2026-12-15.3"

# ----------------------------------------------------------------------------------------------------------------------
# Hindi general text (MIX_NOTES section 5, item 1)
# ----------------------------------------------------------------------------------------------------------------------

# F1 film / entertainment. All three patterns verbatim from MIX_NOTES.
FILM = re.compile(r"फ़?िल्म|सिनेमा|बॉलीवुड|बॉलीवूड|बॉलिवुड|निर्देशक|निर्देशन|निर्देशित|अभिनेता|अभिनेत्री|अभिनीत|पटकथा|बॉक्स ?ऑफ़?िस|ब्लॉकबस्टर|ट्रेलर")
FILM_DENSITY = 1.0          # drop if FILM hits * 1000 / len(text) >= 1 (one hit per 1,000 characters)
FILM_MIN_HITS = 1           # the notes have no floor; --measure reports the effect of 2
ENT = re.compile(r"अभिनेत्री|अभिनेता|एक्टर|एक्ट्रेस|स्टार|सेलिब्रिटी|टीवी शो|सीरियल|गाना|गाने|एल्बम|आईपीएल|क्रिकेट|खिलाड़ी|मैच|बिग बॉस|भोजपुरी")
ENT_HITS = 5                # drop if >= 5 ENT hits
LEAD = re.compile(r"(भारतीय|हिन्दी|हिंदी|तमिल|तेलुगु|मलयालम|कन्नड़|बंगाली|मराठी|पंजाबी|भोजपुरी)[^।\n]{0,80}फ़?िल्म है"
                  r"|\b(1[89]|20)\d\d (की|में) (एक )?(भारतीय|हिन्दी|हिंदी|बॉलीवुड|तमिल|तेलुगु)[^।\n]{0,80}फ़?िल्म"
                  r"|फ़?िल्म है,? (जो|जिस)|एक भारतीय [^।\n]{0,60}फ़?िल्म है|द्वारा निर्देशित|मुख्य भूमिका(ओं)? में")
# Hindi Wikipedia only (hindi_ok(..., wiki=True)): a biography lead = BIO (verbatim) together with "भारतीय" and a role
# word. MIX_NOTES names no role list; BIO_ROLE is written here: the occupations Hindi Wikipedia biography leads use.
BIO = re.compile(r"\(जन्म|जन्म[^।\n]{0,60}(1[89]|20)\d\d")
BIO_ROLE = re.compile(r"अभिनेता|अभिनेत्री|गायक|गायिका|निर्देशक|निर्माता|लेखक|लेखिका|कवि|कवयित्री|राजनीतिज्ञ|राजनेता|नेता|क्रिकेटर|खिलाड़ी"
                      r"|संगीतकार|पत्रकार|वैज्ञानिक|उद्योगपति|कलाकार|मॉडल|गीतकार|नर्तक|नृत्यांगना|चित्रकार|इतिहासकार|समाजसेवी")

# F2 adult: verbatim; IGNORECASE so that XXX / Sex Story count too (Devanagari has no case, so it changes nothing there).
ADULT = re.compile(r"चूत|लंड|चुदाई|चोद|सेक्सी|सेक्स कहानी|चुद|गांड|बूब्स|नंगी|नंगा|हस्तमैथुन|पोर्न|xxx|sex story|सेक्स स्टोरी", re.IGNORECASE)
ADULT_HITS = 2              # drop if >= 2 hits

# F3 chrome: >= 12 "||" (table dumps), or >= 8 chrome words at >= 3.5 per 1,000 characters. MIX_NOTES lists the English
# words up to "read more|..."; the full list is written here as PHRASES, not bare nouns: "cookies", "comments",
# "copyright", "advertisement", "विज्ञापन", "टिप्पणी" are content words in recipes, law pages, news and in word problems
# ("12 विज्ञापन on the first web page": 3 GSM8K-Hindi items hit a first draft that counted the bare noun).
CHROME_WORDS = re.compile(
    r"click here|sign in|sign up|log ?in|log ?out|subscribe|privacy policy|terms of (?:use|service)|cookie policy|accept cookies"
    r"|uses? cookies|all rights reserved|copyright ©|© ?(?:19|20)\d\d|share this|share on|posted by|posted on|posted in|read more"
    r"|continue reading|leave a (?:reply|comment)|post a comment|no comments|\d+ comments?\b|comments? (?:are closed|section|feed|off)"
    r"|view all|home ?page|contact us|about us|follow us|related (?:posts|articles|news|stories)|skip to (?:main )?content"
    r"|back to top|powered by|filed under|tagged with|permalink|rss feed"
    r"|यहाँ क्लिक करें|यहां क्लिक करें|क्लिक करें|लॉग ?इन|लॉगिन|साइन ?इन|सब्सक्राइब|शेयर करें|और पढ़ें|पूरा पढ़ें|आगे पढ़ें|पूरी खबर"
    r"|यह भी पढ़ें|ये भी पढ़ें|इसे भी पढ़ें|टिप्पणी करें|कमेंट करें|कमेंट्स|टिप्पणियाँ|टिप्पणियां|सर्वाधिकार सुरक्षित|कॉपीराइट|गोपनीयता नीति"
    r"|होम ?पेज|मुख्य पृष्ठ|संपर्क करें|हमारे बारे में|हमें फॉलो करें|फॉलो करें|डाउनलोड करें|ऐप डाउनलोड|अगला लेख|पिछला लेख|विज्ञापन हटाएं",
    re.IGNORECASE)
PIPES = 12                  # drop if text.count("||") >= 12
CHROME_HITS = 8             # drop if >= 8 chrome-word hits ...
CHROME_DENSITY = 3.5        # ... at >= 3.5 hits per 1,000 characters

# Optional news cap (MIX_NOTES: cap documents with >= 4 news markers at one third of the Hindi slice). Classifier only,
# never a drop rule here; is_hindi_news() lets a build apply the cap, --measure reports the rate.
NEWS = re.compile(r"नई दिल्ली|संवाददाता|पुलिस|सरकार|मुख्यमंत्री|प्रधानमंत्री|कांग्रेस|भाजपा|रिपोर्ट|खबर|थाना|आरोपी|घटना|विधायक|सांसद|अधिकारी|बैठक")
NEWS_HITS = 4

# What-if variants reported by --measure, NOT applied. The notes' regexes contain sub-words that also match non-target
# words: स्टार in स्टार्ट ("start"), लंड inside transliterated names (लंडन, यूलंडा, पोलंड), and निर्देशक|निर्देशन|निर्देशित,
# which are also the administrative "director / under the direction of / instructed" ("पुलिस अधीक्षक के निर्देशन में").
ENT_VARIANT = re.compile(ENT.pattern.replace("स्टार", "स्टार(?!्ट)"))
ADULT_VARIANT = re.compile(ADULT.pattern.replace("लंड", "लंड(?![ािीुूेैोौन])"), re.IGNORECASE)
FILM_CORE = re.compile(FILM.pattern.replace("निर्देशक|निर्देशन|निर्देशित|", ""))


def hindi_scores(text: str) -> dict:
    """Every quantity the Hindi rules look at, so a caller can rank near-misses as well as decide."""
    n = max(len(text), 1)
    film_hits = len(FILM.findall(text))
    film_core = len(FILM_CORE.findall(text))
    ent_hits = len(ENT.findall(text))
    lead = LEAD.search(text)
    adult_hits = len(ADULT.findall(text))
    chrome_hits = len(CHROME_WORDS.findall(text))
    bio = BIO.search(text) is not None and "भारतीय" in text and BIO_ROLE.search(text) is not None
    return {
        "n_chars": len(text),
        "film_hits": film_hits, "film_density": film_hits * 1000 / n,
        "film_hits_core": film_core, "film_density_core": film_core * 1000 / n,
        "ent_hits": ent_hits, "ent_hits_variant": len(ENT_VARIANT.findall(text)),
        "lead": lead.group(0) if lead else None,
        "adult_hits": adult_hits, "adult_hits_variant": len(ADULT_VARIANT.findall(text)),
        "pipes": text.count("||"),
        "chrome_hits": chrome_hits, "chrome_density": chrome_hits * 1000 / n,
        "bio_lead": bio,
        "news_hits": len(NEWS.findall(text)),
    }


def _hindi_decide(sc: dict, wiki: bool = False, film_min_hits: int = FILM_MIN_HITS, film_key: str = "film_density",
                  ent_key: str = "ent_hits", adult_key: str = "adult_hits") -> tuple[bool, str]:
    """The decision from a scores dict; the keyword arguments select the what-if variants for --measure."""
    hits_key = "film_hits_core" if film_key == "film_density_core" else "film_hits"
    if sc[film_key] >= FILM_DENSITY and sc[hits_key] >= film_min_hits:
        return False, "film_density"
    if sc[ent_key] >= ENT_HITS:
        return False, "ent_hits"
    if sc["lead"]:
        return False, "film_lead"
    if wiki and sc["bio_lead"]:
        return False, "bio_lead"
    if sc[adult_key] >= ADULT_HITS:
        return False, "adult"
    if sc["pipes"] >= PIPES:
        return False, "chrome_pipes"
    if sc["chrome_hits"] >= CHROME_HITS and sc["chrome_density"] >= CHROME_DENSITY:
        return False, "chrome_words"
    return True, ""


def hindi_ok(text: str, wiki: bool = False) -> tuple[bool, str]:
    """(keep?, reason) for a Hindi general-text document. reason is "" when kept, else the first rule that fired, in the
    order film_density, ent_hits, film_lead, [bio_lead], adult, chrome_pipes, chrome_words. Raises ValueError on a Hindi
    math QA document: those go through hindi_math_qa_ok (or filter_doc("hindi_math_qa", ...)), never through F1."""
    if is_hindi_math_qa(text):
        raise ValueError("Hindi math QA document passed to hindi_ok; use hindi_math_qa_ok / filter_doc('hindi_math_qa', text)")
    return _hindi_decide(hindi_scores(text), wiki)


def is_hindi_news(text: str) -> bool:
    """MIX_NOTES's hi_news class: >= 4 news markers. For an optional cap, not a filter."""
    return len(NEWS.findall(text)) >= NEWS_HITS


# A Hindi math QA document: the worked frame of build_hindi_math.py / build_worked_v2.py ("प्रश्न: ..." then an
# "उत्तर" line) or the GSM8K-Hindi rendering gsm8k_hindi_texts() feeds the measurement. Such text is never general
# prose: F1 (film / entertainment) drops 103 of 7,473 Hindi GSM8K word problems ("फिल्म", "गाने", "मैच", measure.md).
HINDI_MATH_QA = re.compile(r"\A\s*(?:प्रश्न|सवाल)\s*:[\s\S]*\n\s*(?:उत्तर|हल)\s*(?::|है)")


def is_hindi_math_qa(text: str) -> bool:
    return bool(HINDI_MATH_QA.match(text))


def hindi_math_qa_ok(text: str) -> tuple[bool, str]:
    """(keep?, reason) for a Hindi math QA document: F2 adult (ADULT_VARIANT, which does not fire on names such as
    यूलंडा) and F3 chrome only. F1 (film / entertainment) never
    applies: a word problem about a film ticket or a cricket match is still a word problem."""
    sc = hindi_scores(text)
    if sc["adult_hits_variant"] >= ADULT_HITS:            # ADULT_VARIANT: "लंड" inside a name (यूलंडा) is not a hit
        return False, "adult"
    if sc["pipes"] >= PIPES:
        return False, "chrome_pipes"
    if sc["chrome_hits"] >= CHROME_HITS and sc["chrome_density"] >= CHROME_DENSITY:
        return False, "chrome_words"
    return True, ""


def english_ok(text: str) -> tuple[bool, str]:
    """F3 chrome only: fineweb-edu English has no film or adult text to speak of (MIX_NOTES section 4)."""
    n = max(len(text), 1)
    if text.count("||") >= PIPES:
        return False, "chrome_pipes"
    hits = len(CHROME_WORDS.findall(text))
    if hits >= CHROME_HITS and hits * 1000 / n >= CHROME_DENSITY:
        return False, "chrome_words"
    return True, ""


# ----------------------------------------------------------------------------------------------------------------------
# FineMath (MIX_NOTES section 5, item 3)
# ----------------------------------------------------------------------------------------------------------------------

LONG_NUMBER = re.compile(r"\d{20,}")      # verbatim: one number of >= 20 digits
LONG_NUMBER_DIGITS = 20
DIGIT_DENSITY = 0.30                      # digit tokens (the 57 digit tokens of multi32k_digits) / all tokens >= 30% ...
DIGIT_DENSITY_MIN_TOKENS = 512            # ... over a document of >= 512 tokens (see the module docstring)
NGRAM_N, NGRAM_REPEATS, NGRAM_DISTINCT = 8, 8, 3   # an 8-token n-gram with >= 3 distinct tokens occurring >= 8 times ...
LINE_MIN_CHARS, LINE_REPEATS = 15, 3               # ... or the same stripped line of >= 15 chars >= 3 times ...
WINDOW, STRIDE = 1024, 512                         # ... inside one 1024-token window (stride 512; a short document is one window)

# strip_chrome. Verbatim from the notes: the date line and `### user`. Read here as the Physics Forums post header,
# "1. May 4, 2012" followed (after a blank line) by "### <poster name>": 343 of 410 date lines in 3,000 calibration
# documents are followed by such a line, and `### user` never occurs literally. So a `### ...` line is stripped only
# when it is the next non-empty line after a date line (headings like "### Exponentiation" elsewhere stay).
DATE_LINE = re.compile(r"^\d+\. \w{3} \d+, \d{4}$")
USER_LINE = re.compile(r"^### user$")
POSTER_LINE = re.compile(r"^### \S.*$")
# Chrome-word lines (notes: `Posted by|Reply|Share|Related|Read More|comments|views`). Applied to short lines only
# (<= CHROME_LINE_MAX characters) that START with the phrase, after an optional count / bullet / heading prefix, and
# whose shape is a widget label rather than a sentence: "27 views", "2k views", "Originally Posted by x",
# "##### Share on other sites", "0 Comments", "Comment goes here.", "### Related Questions". Unanchored, the notes' words
# hit long lines of prose (median matching line in the calibration set: 52 chars, 75th percentile 200) and short lines
# of math text ("Share of profit = 3/5 x 1200", "Comment: the proof also works for n = 0", "He gets 20 comments per day").
CHROME_LINE = re.compile(r"""
    ^[#*•\-\s]*                                   # heading marks, bullets
    (?:[\d,.]+\s*[kKmM]?\s+)?                     # a count: "27 views", "2k views", "0 Comments"
    (?:
        (?:Originally\ )?Posted\ by\b.*           # "Originally Posted by duckegg911", "posted by ."
      | Repl(?:y|ies)\b.*                         # "Reply With Quote", "Replies: 3"
      | Shares?(?:\ this|\ on|\ via|\ with|\ to|\ and|\ it|:|\s*$).*   # "Share:", "Share on other sites"
      | Related(?:\ \S+){0,5}:?\s*$               # "Related Questions", "More Related Questions" (<= 5 more words)
      | Read\ More\b.*                            # "Read More", "Read more »"
      | Comments?(?:\ \(\d+\))?[:.]?\s*$          # "Comments", "0 Comments", "Comments (3)"
      | Comment\ goes\ here\.?\s*$ | Comments\ are\ closed\.?\s*$ | Be\ the\ first\ to\ comment!?\s*$
      | (?:Leave|Add|Post)\ a\ comment\b.*$ | No\ comments(?:\ yet)?[:.]?\s*$
      | (?:Total\ )?Views(?::?\s*[\d,.]*\s*[kKmM]?)?\s*$   # "Views", "Views: 1,234", "Total views", "27 views"
    )""", re.IGNORECASE | re.VERBOSE)
CHROME_LINE_MAX = 60
# "menus" (notes, section 3), written here: exact forum / GMAT Club menu lines seen on >= 1% of the calibration
# documents, GMAT Club post titles ("Re: British India - Who [#permalink]", repeated once per reply) and user-box
# fields ("Joined: 26 Mar 2006", "Posts: 172", "Kudos [?]: 26"), and separator rules of underscores.
MENU_LINES = frozenset({
    "### Show Tags", "### Hide Tags", "### HideShow timer Statistics", "### GMAT Club Daily Prep", "Author Message",
    "Display posts from previous: Sort by", "View Full Document", "Open Detailed Calendar", "Bookmark it",
    "{[ snackBarMessage ]}", "{[ promptMessage ]}", "Similar topics Replies Last post", "# Events & Promotions",
    "Question Stats:", "Last edited:",
})
MENU_LINE = re.compile(r"^(?:Re: .*\[#permalink\]|(?:Joined|Posts|Followers|Kudos \[\?\]|Location|Concentration|Schools|GPA|WE|Status): .*)$")
RULE_LINE = re.compile(r"^_{5,}$")
# \phantom junk (notes: `\phantom{\rule{0.277em}{0ex}}`); any lengths inside the two braces.
PHANTOM = re.compile(r"\\phantom\{\\rule\{[^{}]*\}\{[^{}]*\}\}")
BLANKS = re.compile(r"\n{3,}")


def strip_chrome_stats(text: str) -> tuple[str, dict]:
    """strip_chrome plus counts: lines seen / removed, characters removed, \\phantom occurrences removed."""
    lines = text.split("\n")
    out, removed, after_date = [], 0, False
    for raw in lines:
        s = raw.strip()
        drop = False
        if s:
            if DATE_LINE.match(s):
                drop, after_date = True, True
            elif after_date and POSTER_LINE.match(s):
                drop, after_date = True, False
            else:
                after_date = False
                drop = bool(USER_LINE.match(s) or s in MENU_LINES or RULE_LINE.match(s)
                            or (len(s) <= CHROME_LINE_MAX and (CHROME_LINE.match(s) or MENU_LINE.match(s))))
        if drop:
            removed += 1
        else:
            out.append(raw)
    clean, n_phantom = PHANTOM.subn("", "\n".join(out))
    clean = BLANKS.sub("\n\n", clean).strip("\n")
    return clean, {"lines": len(lines), "lines_removed": removed, "chars": len(text),
                   "chars_removed": len(text) - len(clean), "phantom": n_phantom}


def strip_chrome(text: str) -> str:
    """The document without forum chrome lines (dates, poster headers, menu lines, short "views"/"Posted by"/"Share"
    lines) and without \\phantom{\\rule..} junk; runs of 3+ newlines collapsed to 2."""
    return strip_chrome_stats(text)[0]


_TOK = _OLD = None
_DIGIT_IDS = None


def tokenizer():
    """data/multi32k_digits.json, loaded on first use (also inside pool workers)."""
    global _TOK
    if _TOK is None:
        from anulm.bpe import BPE
        _TOK = BPE.load(TOK_NEW)
    return _TOK


def old_tokenizer():
    """data/multi32k.json, the tokenizer of data/v2."""
    global _OLD
    if _OLD is None:
        from anulm.bpe import BPE
        _OLD = BPE.load(TOK_OLD)
    return _OLD


def digit_ids() -> np.ndarray:
    """The ids whose token is one digit (any script) with optional leading whitespace: 57 in multi32k_digits."""
    global _DIGIT_IDS
    if _DIGIT_IDS is None:
        tok = tokenizer()
        ids = []
        for i, b in tok.vocab.items():
            s = b.decode("utf-8", errors="replace").strip()
            if len(s) == 1 and s.isdecimal():
                ids.append(i)
        _DIGIT_IDS = np.asarray(sorted(ids), dtype=np.uint16)
    return _DIGIT_IDS


def token_windows(n: int, window: int = WINDOW, stride: int = STRIDE) -> list[tuple[int, int]]:
    """[start, end) of the windows a document of n tokens is checked in: full windows every `stride` tokens plus one
    ending at the last token; a document shorter than a window is one window."""
    if n <= window:
        return [(0, n)]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    return [(s, s + window) for s in starts]


def max_ngram_repeat(ids, n: int = NGRAM_N, min_distinct: int = NGRAM_DISTINCT):
    """(count, gram) of the most repeated n-gram with >= min_distinct distinct tokens; (0, None) if none repeats."""
    if len(ids) < n:
        return 0, None
    counts = Counter(zip(*(ids[i:] for i in range(n))))
    for gram, c in counts.most_common():
        if c < 2:
            break
        if len(set(gram)) >= min_distinct:
            return c, gram
    return 0, None


def max_line_repeat(text: str, min_chars: int = LINE_MIN_CHARS):
    """(count, line) of the most repeated stripped line of >= min_chars characters."""
    c = Counter(s for s in (l.strip() for l in text.split("\n")) if len(s) >= min_chars)
    if not c:
        return 0, None
    line, n = c.most_common(1)[0]
    return n, line


def _longest_true_run(mask: np.ndarray) -> int:
    if not len(mask) or not mask.any():
        return 0
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[::2]).max())


def finemath_scores(text: str, ids) -> dict:
    """Every quantity the FineMath rules look at (and the what-if variants --measure reports).
    `ids`: digit-tokenizer encoding of `text` (no EOS)."""
    ids = list(ids)
    tok = tokenizer()
    arr = np.asarray(ids, dtype=np.uint16)
    isd = np.isin(arr, digit_ids()) if len(arr) else np.zeros(0, bool)
    longest = max((m.end() - m.start() for m in re.finditer(r"\d+", text)), default=0)
    ng_win = ln_win = 0
    ng_gram = ln_line = None
    dens_win = 0.0
    for a, b in token_windows(len(ids)):
        c, gram = max_ngram_repeat(ids[a:b])
        if c > ng_win:
            ng_win, ng_gram = c, gram
        l, line = max_line_repeat(tok.decode(ids[a:b]))
        if l > ln_win:
            ln_win, ln_line = l, line
        if b - a >= DIGIT_DENSITY_MIN_TOKENS:
            dens_win = max(dens_win, float(isd[a:b].mean()))
    ng_doc, _ = max_ngram_repeat(ids)
    ln_doc, _ = max_line_repeat(text)
    return {"n_chars": len(text), "n_tokens": len(ids), "longest_number": longest,
            "digit_density": float(isd.mean()) if len(arr) else 0.0, "digit_density_win": dens_win,
            "digit_run": _longest_true_run(isd),
            "ngram_win": ng_win, "ngram_win_text": tok.decode(ng_gram) if ng_gram else None, "ngram_doc": ng_doc,
            "line_win": ln_win, "line_win_text": ln_line, "line_doc": ln_doc}


def _finemath_decide(sc: dict, long_number_digits: int = LONG_NUMBER_DIGITS, digit_density: float = DIGIT_DENSITY,
                     digit_density_min_tokens: int = DIGIT_DENSITY_MIN_TOKENS, ngram_repeats: int = NGRAM_REPEATS,
                     line_repeats: int = LINE_REPEATS) -> tuple[bool, str]:
    if sc["longest_number"] >= long_number_digits:
        return False, "long_number"
    if sc["digit_density"] >= digit_density and sc["n_tokens"] >= digit_density_min_tokens:
        return False, "digit_density"
    if sc["ngram_win"] >= ngram_repeats:
        return False, "ngram_loop"
    if sc["line_win"] >= line_repeats:
        return False, "line_loop"
    return True, ""


def finemath_ok(text: str, ids=None, **thresholds) -> tuple[bool, str]:
    """(keep?, reason) for a FineMath document, ideally after strip_chrome. `ids` is the multi32k_digits encoding of
    exactly this text (a build has it anyway); without it the text is encoded here. Rules in order: long_number,
    digit_density, ngram_loop, line_loop. thresholds: long_number_digits, digit_density, digit_density_min_tokens,
    ngram_repeats, line_repeats (defaults: the module constants)."""
    if ids is None:
        ids = tokenizer().encode(text)
    return _finemath_decide(finemath_scores(text, ids), **thresholds)


def clean_finemath(text: str, **thresholds):
    """strip_chrome, encode with multi32k_digits, finemath_ok: (ok, reason, clean_text, ids without EOS)."""
    clean = strip_chrome(text)
    ids = tokenizer().encode(clean)
    ok, reason = finemath_ok(clean, ids, **thresholds)
    return ok, reason, clean, ids


def _finemath_filter(text: str) -> tuple[bool, str]:
    ok, reason, _, _ = clean_finemath(text)
    return ok, reason


# Source class -> filter. The only route for Hindi math QA is hindi_math_qa_ok; hindi_ok refuses it.
FILTERS = {
    "hindi_web": lambda t: hindi_ok(t),
    "hindi_wiki": lambda t: hindi_ok(t, wiki=True),
    "hindi_math_qa": hindi_math_qa_ok,
    "english": english_ok,
    "finemath": _finemath_filter,
}


def filter_doc(kind: str, text: str) -> tuple[bool, str]:
    """(keep?, reason) for a document of source class `kind` (a FILTERS key). A Hindi math QA document filed under
    hindi_web or hindi_wiki raises (hindi_ok) instead of being film-filtered."""
    if kind not in FILTERS:
        raise KeyError(f"unknown source class {kind!r}; one of {sorted(FILTERS)}")
    return FILTERS[kind](text)


# ----------------------------------------------------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------------------------------------------------

def finemath_sample(n_docs: int, rng: random.Random, shards=FINEMATH_SHARDS, groups_per_shard: int = 4):
    """n_docs FineMath texts: per shard, groups_per_shard random row groups (1,000 rows each), equal random rows from
    each. Reads only those row groups. Returns (texts, where)."""
    import pyarrow.parquet as pq
    per_shard = n_docs // len(shards)
    per_group = per_shard // groups_per_shard
    texts, where = [], []
    for sh in shards:
        pf = pq.ParquetFile(RAW / "finemath-4plus" / sh)
        groups = sorted(rng.sample(range(pf.metadata.num_row_groups), groups_per_shard))
        for g in groups:
            col = pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
            idx = sorted(rng.sample(range(len(col)), min(per_group, len(col))))
            texts.extend(col[i] for i in idx)
            where.append({"shard": sh, "row_group": g, "rows": len(idx)})
    return texts, where


def v2_regions() -> dict[str, tuple[int, int]]:
    """[start, end) token offsets of each source in data/v2/train.u16, from meta.json and the build order."""
    meta = json.loads((V2 / "meta.json").read_text(encoding="utf-8"))
    regions, off = {}, 0
    for name in V2_SOURCE_ORDER:
        n = meta["sources"][name]["train_tokens"]
        regions[name] = (off, off + n)
        off += n
    assert off == meta["train_tokens"], "data/v2/meta.json sources do not add up to train_tokens"
    return regions


def v2_sample(region: tuple[int, int], n_docs: int, rng: random.Random, blocks: int = 50, block_tokens: int = 200_000):
    """n_docs whole documents (> 8 tokens, like build_mix.docs_from_u16) from `blocks` random 200k-token blocks inside
    region, an equal random share of each block's documents. Returns (list of uint16 arrays, block starts)."""
    mm = np.memmap(V2 / "train.u16", dtype=np.uint16, mode="r")
    lo, hi = region
    per = -(-n_docs // blocks)
    docs, starts = [], []
    while len(docs) < n_docs:
        start = rng.randrange(lo, hi - block_tokens)
        block = np.asarray(mm[start:start + block_tokens])
        ends = np.flatnonzero(block == EOS)
        ds = [block[a + 1:b] for a, b in zip(ends[:-1], ends[1:]) if b - a - 1 > 8]
        if len(ds) < per:
            continue
        docs.extend(rng.sample(ds, min(per, n_docs - len(docs))))
        starts.append(int(start))
    return docs, starts


def gsm8k_texts() -> list[str]:
    """All 7,473 GSM8K train rows in the format build_mix.gsm8k_text feeds the model (calculator marks removed)."""
    import pyarrow.parquet as pq
    rows = pq.read_table(RAW / "main/train-00000-of-00001.parquet").to_pylist()
    out = []
    for r in rows:
        steps, _, final = r["answer"].rpartition("####")
        steps = re.sub(r"<<[^>]*>>", "", steps).strip()
        out.append(f"Question: {r['question'].strip()}\nAnswer: {steps}\nThe answer is {final.strip()}.")
    return out


def gsm8k_hindi_texts() -> list[str]:
    """The 7,473 Hindi GSM8K translations (therajasekhar/gsm8k-indic hi/train), question + answer, marks removed."""
    import pyarrow.parquet as pq
    rows = pq.read_table(RAW / "therajasekhar__gsm8k-indic/data/hi/train.parquet", columns=["question", "answer"]).to_pylist()
    out = []
    for r in rows:
        steps, _, final = r["answer"].rpartition("####")
        steps = re.sub(r"<<[^>]*>>", "", steps).strip()
        out.append(f"प्रश्न: {r['question'].strip()}\nउत्तर: {steps}\nउत्तर है {final.strip()}।")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Pool work units (module level for Windows spawn)
# ----------------------------------------------------------------------------------------------------------------------

def _fm_work(args):
    text, want_ids, thresholds = args
    clean, st = strip_chrome_stats(text)
    ids = tokenizer().encode(clean)
    sc = finemath_scores(clean, ids)
    ok, reason = _finemath_decide(sc, **thresholds)
    r = {"ok": ok, "reason": reason, "scores": sc, "strip": st, "n_tokens": len(ids)}
    if ok and want_ids:
        r["ids"] = np.asarray(ids + [EOS], dtype=np.uint16).tobytes()
    return r


def _hi_work(args):
    old_bytes, want_ids, wiki = args
    old = np.frombuffer(old_bytes, dtype=np.uint16)
    text = old_tokenizer().decode(old.tolist())
    sc = hindi_scores(text)
    ok, reason = hindi_math_qa_ok(text) if is_hindi_math_qa(text) else _hindi_decide(sc, wiki)
    r = {"ok": ok, "reason": reason, "scores": sc, "n_old": int(len(old)), "text": text}
    if ok and want_ids:
        ids = tokenizer().encode(text) + [EOS]
        r["ids"] = np.asarray(ids, dtype=np.uint16).tobytes()
        r["n_new"] = len(ids)
    return r


def _en_work(old_bytes):
    old = np.frombuffer(old_bytes, dtype=np.uint16)
    text = old_tokenizer().decode(old.tolist())
    sc = hindi_scores(text)            # the same quantities; only the chrome ones decide
    ok, reason = english_ok(text)
    return {"ok": ok, "reason": reason, "scores": sc, "n_old": int(len(old)), "text": text}


def _gsm_fm_work(args):
    text, thresholds = args
    clean, st = strip_chrome_stats(text)
    ids = tokenizer().encode(clean)
    sc = finemath_scores(clean, ids)
    ok, reason = _finemath_decide(sc, **thresholds)
    return {"ok": ok, "reason": reason, "stripped_lines": st["lines_removed"], "n_tokens": len(ids), "scores": sc}


def run(fn, items, workers: int, chunksize: int = 8):
    if workers <= 1:
        return [fn(x) for x in items]
    with Pool(workers) as pool:
        return list(pool.imap(fn, items, chunksize=chunksize))


# ----------------------------------------------------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------------------------------------------------

def snippet(text: str, pos: int | None = None, width: int = 110, mask=None) -> str:
    """Whitespace-collapsed excerpt around pos (or the start); mask: regex whose matches are starred out."""
    if pos is None or pos < 0:
        pos = 0
    a, b = max(0, pos - width // 2), min(len(text), pos + width)
    s = re.sub(r"\s+", " ", text[a:b]).strip()
    if mask is not None:
        s = mask.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), s)
    return ("…" if a > 0 else "") + s + ("…" if b < len(text) else "")


def _first_pos(rx, text):
    m = rx.search(text)
    return m.start() if m else None


# rule name -> (description, fires(sc), score(sc) [higher = closer to firing], anchor(text, sc) -> position for examples)
HI_RULES = {
    "film_density": (f"FILM hits * 1000 / chars >= {FILM_DENSITY}", lambda s: s["film_density"] >= FILM_DENSITY,
                     lambda s: s["film_density"], lambda t, s: _first_pos(FILM, t)),
    "ent_hits": (f"ENT hits >= {ENT_HITS}", lambda s: s["ent_hits"] >= ENT_HITS, lambda s: s["ent_hits"],
                 lambda t, s: _first_pos(ENT, t)),
    "film_lead": ("any LEAD match", lambda s: s["lead"] is not None, lambda s: 1.0 if s["film_hits"] else 0.0,
                  lambda t, s: _first_pos(LEAD, t) if s["lead"] else _first_pos(FILM, t)),
    "bio_lead": ("BIO match + भारतीय + BIO_ROLE (hindi_wiki only, not applied here)", lambda s: s["bio_lead"],
                 lambda s: 1.0 if s["bio_lead"] else 0.0, lambda t, s: _first_pos(BIO, t)),
    "adult": (f"ADULT hits >= {ADULT_HITS}", lambda s: s["adult_hits"] >= ADULT_HITS, lambda s: s["adult_hits"],
              lambda t, s: _first_pos(ADULT, t)),
    "chrome_pipes": (f'text.count("||") >= {PIPES}', lambda s: s["pipes"] >= PIPES, lambda s: s["pipes"],
                     lambda t, s: t.find("||")),
    "chrome_words": (f"CHROME_WORDS hits >= {CHROME_HITS} and hits * 1000 / chars >= {CHROME_DENSITY}",
                     lambda s: s["chrome_hits"] >= CHROME_HITS and s["chrome_density"] >= CHROME_DENSITY,
                     lambda s: min(s["chrome_hits"] / CHROME_HITS, s["chrome_density"] / CHROME_DENSITY),
                     lambda t, s: _first_pos(CHROME_WORDS, t)),
}
FM_RULES = {
    "long_number": (f"a run of >= {LONG_NUMBER_DIGITS} digits (\\d{{20,}})", lambda s: s["longest_number"] >= LONG_NUMBER_DIGITS,
                    lambda s: s["longest_number"],
                    lambda t, s: _first_pos(re.compile(r"\d{%d,}" % max(1, min(s["longest_number"], LONG_NUMBER_DIGITS))), t)),
    "digit_density": (f"digit tokens / tokens >= {DIGIT_DENSITY} over >= {DIGIT_DENSITY_MIN_TOKENS} tokens",
                      lambda s: s["digit_density"] >= DIGIT_DENSITY and s["n_tokens"] >= DIGIT_DENSITY_MIN_TOKENS,
                      lambda s: s["digit_density"] if s["n_tokens"] >= DIGIT_DENSITY_MIN_TOKENS else 0.0, lambda t, s: 0),
    "ngram_loop": (f"an {NGRAM_N}-token n-gram with >= {NGRAM_DISTINCT} distinct tokens repeated >= {NGRAM_REPEATS} times in a {WINDOW}-token window",
                   lambda s: s["ngram_win"] >= NGRAM_REPEATS, lambda s: s["ngram_win"],
                   lambda t, s: t.find(s["ngram_win_text"]) if s["ngram_win_text"] else 0),
    "line_loop": (f"a stripped line of >= {LINE_MIN_CHARS} chars repeated >= {LINE_REPEATS} times in a {WINDOW}-token window",
                  lambda s: s["line_win"] >= LINE_REPEATS, lambda s: s["line_win"],
                  lambda t, s: t.find(s["line_win_text"]) if s["line_win_text"] else 0),
}
# Threshold sweep for the FineMath rules: label -> fires(sc). Reported on the FineMath sample (docs, tokens) and on
# GSM8K (items dropped), so the thresholds can be chosen with both in view. "(applied)" marks the module defaults.
FM_SWEEP = {
    "long_number >= 12 digits": lambda s: s["longest_number"] >= 12,
    "long_number >= 16 digits": lambda s: s["longest_number"] >= 16,
    "long_number >= 20 digits (applied)": lambda s: s["longest_number"] >= 20,
    "digit_density >= 0.30, whole document, no length floor": lambda s: s["digit_density"] >= 0.30,
    "digit_density >= 0.30 over >= 512 tokens (applied)": lambda s: s["digit_density"] >= 0.30 and s["n_tokens"] >= 512,
    "digit_density >= 0.40 over >= 512 tokens": lambda s: s["digit_density"] >= 0.40 and s["n_tokens"] >= 512,
    "digit_density >= 0.50 over >= 512 tokens": lambda s: s["digit_density"] >= 0.50 and s["n_tokens"] >= 512,
    "digit_density >= 0.30 in any window of >= 512 tokens": lambda s: s["digit_density_win"] >= 0.30,
    "digit_run >= 12 consecutive digit tokens (lists count; not a notes rule)": lambda s: s["digit_run"] >= 12,
    "digit_run >= 16": lambda s: s["digit_run"] >= 16,
    "digit_run >= 20": lambda s: s["digit_run"] >= 20,
    "digit_run >= 32": lambda s: s["digit_run"] >= 32,
    "ngram_loop >= 5 in a window": lambda s: s["ngram_win"] >= 5,
    "ngram_loop >= 8 in a window (applied)": lambda s: s["ngram_win"] >= 8,
    "ngram_loop >= 12 in a window": lambda s: s["ngram_win"] >= 12,
    "ngram_loop >= 16 in a window": lambda s: s["ngram_win"] >= 16,
    "ngram_loop >= 24 in a window": lambda s: s["ngram_win"] >= 24,
    "ngram_loop >= 32 in a window": lambda s: s["ngram_win"] >= 32,
    "ngram_loop >= 8 over the whole document (notes, literal)": lambda s: s["ngram_doc"] >= 8,
    "ngram_loop >= 16 over the whole document": lambda s: s["ngram_doc"] >= 16,
    "line_loop >= 3 in a window (applied)": lambda s: s["line_win"] >= 3,
    "line_loop >= 4 in a window": lambda s: s["line_win"] >= 4,
    "line_loop >= 6 in a window": lambda s: s["line_win"] >= 6,
    "line_loop >= 8 in a window": lambda s: s["line_win"] >= 8,
    "line_loop >= 3 over the whole document (notes, literal)": lambda s: s["line_doc"] >= 3,
    "line_loop >= 6 over the whole document": lambda s: s["line_doc"] >= 6,
}
# Hindi what-if variants: label -> keyword arguments of _hindi_decide.
HI_WHAT_IF = {
    "film_density with FILM hits >= 2 (floor for short documents)": {"film_min_hits": 2},
    "FILM without निर्देशक|निर्देशन|निर्देशित": {"film_key": "film_density_core"},
    "ENT with स्टार(?!्ट)": {"ent_key": "ent_hits_variant"},
    "ADULT with लंड(?![ािीुूेैोौन])": {"adult_key": "adult_hits_variant"},
}


def rule_table(results, texts, rules, tok_key, applied=None, masks=None):
    """Per rule: independent hit counts (docs, tokens), first-reason counts, 3 removal examples, 2 borderline keeps."""
    n_docs = len(results)
    n_tok = sum(r[tok_key] for r in results)
    table = {}
    for name, (desc, fires, score, anchor) in rules.items():
        hit = [i for i, r in enumerate(results) if fires(r["scores"])]
        mask = (masks or {}).get(name)
        examples = []
        for i in hit[:3]:
            sc = results[i]["scores"]
            ex = {"snippet": snippet(texts[i], anchor(texts[i], sc), mask=mask)}
            ex.update(_rule_values(name, sc))
            examples.append(ex)
        kept = [i for i, r in enumerate(results) if r["ok"] and not fires(r["scores"])]
        kept.sort(key=lambda i: -score(results[i]["scores"]))
        borderline = []
        for i in kept[:2]:
            sc = results[i]["scores"]
            ex = {"snippet": snippet(texts[i], anchor(texts[i], sc), mask=mask)}
            ex.update(_rule_values(name, sc))
            borderline.append(ex)
        table[name] = {
            "rule": desc,
            "applied": True if applied is None else name in applied,
            "docs": len(hit), "docs_pct": round(100 * len(hit) / max(n_docs, 1), 2),
            "tokens": int(sum(results[i][tok_key] for i in hit)),
            "tokens_pct": round(100 * sum(results[i][tok_key] for i in hit) / max(n_tok, 1), 2),
            "first_reason_docs": sum(1 for r in results if r["reason"] == name),
            "examples_removed": examples, "examples_borderline_kept": borderline,
        }
    return table, n_docs, n_tok


def _rule_values(name, sc):
    keys = {"film_density": ("film_hits", "film_density", "n_chars"), "ent_hits": ("ent_hits",), "film_lead": ("lead",),
            "bio_lead": ("bio_lead",), "adult": ("adult_hits",), "chrome_pipes": ("pipes",),
            "chrome_words": ("chrome_hits", "chrome_density", "n_chars"), "long_number": ("longest_number",),
            "digit_density": ("digit_density", "n_tokens"), "ngram_loop": ("ngram_win", "ngram_win_text"),
            "line_loop": ("line_win", "line_win_text")}
    out = {}
    for k in keys.get(name, ()):
        v = sc[k]
        if isinstance(v, float):
            v = round(v, 3)
        if isinstance(v, str):
            v = re.sub(r"\s+", " ", v)[:80]
        out[k] = v
    return out


def fm_sweep(fm, gsm):
    n_docs = len(fm)
    n_tok = sum(r["n_tokens"] for r in fm)
    rows = []
    for label, fires in FM_SWEEP.items():
        hit = [r for r in fm if fires(r["scores"])]
        rows.append({"variant": label, "docs_pct": round(100 * len(hit) / n_docs, 2),
                     "tokens_pct": round(100 * sum(r["n_tokens"] for r in hit) / max(n_tok, 1), 2),
                     "gsm8k_dropped": sum(1 for r in gsm if fires(r["scores"]))})
    return rows


def measure(args) -> tuple[dict, dict]:
    t0 = time.time()
    workers = max(1, args.workers)
    thresholds = {"long_number_digits": args.long_number_digits, "digit_density": args.digit_density,
                  "digit_density_min_tokens": args.digit_density_min_tokens, "ngram_repeats": args.ngram_repeats,
                  "line_repeats": args.line_repeats}
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"date": _dt.date.today().isoformat(), "rules_version": RULES_VERSION, "seed": args.seed, "workers": workers,
              "tokenizer": "data/multi32k_digits.json", "finemath_thresholds": thresholds}

    def log(msg):
        print(f"  {msg}  ({time.time() - t0:.0f}s)", flush=True)

    # --- FineMath -----------------------------------------------------------------------------------------------------
    fm_texts, fm_where = finemath_sample(args.n_finemath, random.Random(args.seed))
    log(f"finemath sample: {len(fm_texts)} docs from {len(fm_where)} row groups of {len(FINEMATH_SHARDS)} shards")
    fm = run(_fm_work, [(t, args.apply_sample, thresholds) for t in fm_texts], workers)
    fm_clean_texts = [strip_chrome(t) for t in fm_texts]    # cheap; the examples quote the text the rules saw
    fm_table, n, ntok = rule_table(fm, fm_clean_texts, FM_RULES, "n_tokens")
    kept = [r for r in fm if r["ok"]]
    strip_lines = sum(r["strip"]["lines"] for r in fm)
    strip_removed = sum(r["strip"]["lines_removed"] for r in fm)
    strip_chars = sum(r["strip"]["chars"] for r in fm)
    strip_chars_removed = sum(r["strip"]["chars_removed"] for r in fm)
    stripped_examples = []
    for t, clean in zip(fm_texts, fm_clean_texts):
        if len(stripped_examples) >= 12:
            break
        if clean != t:
            kept_lines = set(l.strip() for l in clean.split("\n"))
            gone = [l.strip() for l in t.split("\n") if l.strip() and l.strip() not in kept_lines]
            stripped_examples.extend(g[:70] for g in gone[:3])
    report["finemath"] = {
        "sample": {"docs": n, "tokens": ntok, "where": fm_where, "mean_chars": round(sum(map(len, fm_texts)) / n, 1),
                   "mean_tokens": round(ntok / n, 1)},
        "kept_docs": len(kept), "kept_docs_pct": round(100 * len(kept) / n, 2),
        "kept_tokens": int(sum(r["n_tokens"] for r in kept)),
        "kept_tokens_pct": round(100 * sum(r["n_tokens"] for r in kept) / max(ntok, 1), 2),
        "dropped_by_first_reason": dict(Counter(r["reason"] for r in fm if not r["ok"])),
        "strip_chrome": {"lines": strip_lines, "lines_removed": strip_removed,
                         "lines_removed_pct": round(100 * strip_removed / max(strip_lines, 1), 2),
                         "chars": strip_chars, "chars_removed": strip_chars_removed,
                         "chars_removed_pct": round(100 * strip_chars_removed / max(strip_chars, 1), 2),
                         "docs_touched": sum(1 for r in fm if r["strip"]["chars_removed"]),
                         "phantom_removed": sum(r["strip"]["phantom"] for r in fm),
                         "removed_line_examples": stripped_examples[:12]},
        "rules": fm_table,
    }
    log(f"finemath: kept {len(kept)}/{n} docs, {report['finemath']['kept_tokens_pct']}% of tokens; "
        f"chrome {report['finemath']['strip_chrome']['lines_removed_pct']}% of lines, "
        f"{report['finemath']['strip_chrome']['chars_removed_pct']}% of chars")

    # --- Hindi web ----------------------------------------------------------------------------------------------------
    regions = v2_regions()
    hi_docs, hi_starts = v2_sample(regions["hindi_web"], args.n_hindi, random.Random(args.seed + 1))
    log(f"hindi_web sample: {len(hi_docs)} docs from {len(hi_starts)} blocks in [{regions['hindi_web'][0]}, {regions['hindi_web'][1]})")
    hi = run(_hi_work, [(d.tobytes(), args.apply_sample, False) for d in hi_docs], workers)
    hi_texts = [r["text"] for r in hi]
    hi_table, n, ntok = rule_table(hi, hi_texts, HI_RULES, "n_old", applied={k for k in HI_RULES if k != "bio_lead"},
                                   masks={"adult": ADULT})
    kept = [r for r in hi if r["ok"]]
    news = [r for r in hi if r["scores"]["news_hits"] >= NEWS_HITS]
    news_kept = [r for r in kept if r["scores"]["news_hits"] >= NEWS_HITS]
    report["hindi_web"] = {
        "sample": {"docs": n, "old_tokens": ntok, "blocks": len(hi_starts), "block_starts": hi_starts,
                   "region": list(regions["hindi_web"]), "mean_chars": round(sum(map(len, hi_texts)) / n, 1),
                   "token_unit": "multi32k tokens as stored in data/v2 (what build_mix's budget counts)"},
        "kept_docs": len(kept), "kept_docs_pct": round(100 * len(kept) / n, 2),
        "kept_tokens": int(sum(r["n_old"] for r in kept)),
        "kept_tokens_pct": round(100 * sum(r["n_old"] for r in kept) / max(ntok, 1), 2),
        "dropped_by_first_reason": dict(Counter(r["reason"] for r in hi if not r["ok"])),
        "rules": hi_table,
        "news_classifier": {"rule": f"NEWS hits >= {NEWS_HITS} (optional cap, not a filter)",
                            "docs_pct": round(100 * len(news) / n, 2),
                            "tokens_pct": round(100 * sum(r["n_old"] for r in news) / max(ntok, 1), 2),
                            "share_of_kept_tokens_pct": round(100 * sum(r["n_old"] for r in news_kept) / max(sum(r["n_old"] for r in kept), 1), 2)},
    }
    if args.apply_sample:
        report["hindi_web"]["kept_new_tokens"] = int(sum(r["n_new"] for r in kept))
    log(f"hindi_web: kept {len(kept)}/{n} docs, {report['hindi_web']['kept_tokens_pct']}% of tokens")

    # --- English (chrome rule only) -----------------------------------------------------------------------------------
    en_docs, en_starts = v2_sample(regions["english"], args.n_english, random.Random(args.seed + 2), blocks=25)
    en = run(_en_work, [d.tobytes() for d in en_docs], workers)
    en_texts = [r["text"] for r in en]
    en_table, n, ntok = rule_table(en, en_texts, {k: HI_RULES[k] for k in ("chrome_pipes", "chrome_words", "film_density", "adult")},
                                   "n_old", applied={"chrome_pipes", "chrome_words"}, masks={"adult": ADULT})
    kept = [r for r in en if r["ok"]]
    report["english"] = {
        "sample": {"docs": n, "old_tokens": ntok, "blocks": len(en_starts), "region": list(regions["english"])},
        "kept_docs": len(kept), "kept_docs_pct": round(100 * len(kept) / n, 2),
        "kept_tokens_pct": round(100 * sum(r["n_old"] for r in kept) / max(ntok, 1), 2),
        "rules": en_table,
    }
    log(f"english: kept {len(kept)}/{n} docs, {report['english']['kept_tokens_pct']}% of tokens (chrome rule only)")

    # --- GSM8K false positives ----------------------------------------------------------------------------------------
    g_en = gsm8k_texts()
    g_fm = run(_gsm_fm_work, [(t, thresholds) for t in g_en], workers, chunksize=64)
    g_hi = gsm8k_hindi_texts()
    g_hi_sc = [hindi_scores(t) for t in g_hi]
    assert all(is_hindi_math_qa(t) for t in g_hi), "every Hindi GSM8K row must be recognised as math QA"
    g_hi_res = [_hindi_decide(sc) for sc in g_hi_sc]          # what F1-F3 WOULD do (hindi_ok refuses these rows)
    g_hi_qa = [hindi_math_qa_ok(t) for t in g_hi]               # what is applied: hindi_math_qa_ok
    g_hi_fm = run(_gsm_fm_work, [(t, thresholds) for t in g_hi], workers, chunksize=64)
    hi_drops = [(t, r, sc) for t, r, sc in zip(g_hi, g_hi_res, g_hi_sc) if not r[0]]
    fm_drops = [(t, r) for t, r in zip(g_en, g_fm) if not r["ok"]]
    report["gsm8k"] = {
        "english_train_rows": len(g_en),
        "english_tokens": {"mean": round(sum(r["n_tokens"] for r in g_fm) / len(g_fm), 1), "max": max(r["n_tokens"] for r in g_fm)},
        "finemath_ok_kept": sum(r["ok"] for r in g_fm),
        "finemath_ok_dropped_by_reason": dict(Counter(r["reason"] for r in g_fm if not r["ok"])),
        "finemath_dropped_examples": [{"reason": r["reason"], "snippet": snippet(t, 0, 160), **_rule_values(r["reason"], r["scores"])}
                                      for t, r in fm_drops[:5]],
        "strip_chrome_lines_removed": sum(r["stripped_lines"] for r in g_fm),
        "strip_chrome_rows_touched": sum(1 for r in g_fm if r["stripped_lines"]),
        "max_digit_density": round(max(r["scores"]["digit_density"] for r in g_fm), 3),
        "rows_digit_density_ge_0.30": sum(1 for r in g_fm if r["scores"]["digit_density"] >= 0.30),
        "max_longest_number": max(r["scores"]["longest_number"] for r in g_fm),
        "max_digit_run": max(r["scores"]["digit_run"] for r in g_fm),
        "max_ngram_repeats": max(r["scores"]["ngram_win"] for r in g_fm),
        "hindi_train_rows": len(g_hi),
        "hindi_math_qa_ok_kept": sum(1 for r in g_hi_qa if r[0]),
        "hindi_math_qa_ok_dropped_by_reason": dict(Counter(r[1] for r in g_hi_qa if not r[0])),
        "hindi_ok_refuses_math_qa": True,
        "hindi_ok_kept": sum(1 for r in g_hi_res if r[0]),
        "hindi_ok_dropped_by_reason": dict(Counter(r[1] for r in g_hi_res if not r[0])),
        "hindi_dropped_examples": [{"reason": r[1], "snippet": snippet(t, 0, 200, mask=ADULT if r[1] == "adult" else None),
                                    **_rule_values(r[1], sc)} for t, r, sc in hi_drops[:8]],
        "hindi_dropped_ent_terms": dict(Counter(m for t, r, _ in hi_drops if r[1] == "ent_hits" for m in ENT.findall(t))),
        "hindi_dropped_film_terms": dict(Counter(m for t, r, _ in hi_drops if r[1] == "film_density" for m in FILM.findall(t))),
        "hindi_max_film_density": round(max(sc["film_density"] for sc in g_hi_sc), 3),
        "hindi_max_ent_hits": max(sc["ent_hits"] for sc in g_hi_sc),
        "hindi_finemath_ok_kept": sum(r["ok"] for r in g_hi_fm),
        "hindi_finemath_ok_dropped_by_reason": dict(Counter(r["reason"] for r in g_hi_fm if not r["ok"])),
    }
    log(f"gsm8k: finemath_ok keeps {report['gsm8k']['finemath_ok_kept']}/{len(g_en)}; "
        f"hindi_ok keeps {report['gsm8k']['hindi_ok_kept']}/{len(g_hi)} Hindi rows")

    # --- Sweeps and what-ifs ------------------------------------------------------------------------------------------
    report["finemath"]["sweep"] = fm_sweep(fm, g_fm)
    what_if = {}
    hi_tok = sum(r["n_old"] for r in hi)
    for label, kw in HI_WHAT_IF.items():
        saved = [i for i, r in enumerate(hi) if not r["ok"] and _hindi_decide(r["scores"], **kw)[0]]
        newly = [i for i, r in enumerate(hi) if r["ok"] and not _hindi_decide(r["scores"], **kw)[0]]
        rx = FILM if "FILM" in label or "film" in label else ENT if "ENT" in label else ADULT
        what_if[label] = {
            "hindi_web_docs_no_longer_dropped": len(saved),
            "hindi_web_tokens_no_longer_dropped_pct": round(100 * sum(hi[i]["n_old"] for i in saved) / max(hi_tok, 1), 2),
            "hindi_web_docs_newly_dropped": len(newly),
            "examples_no_longer_dropped": [snippet(hi_texts[i], _first_pos(rx, hi_texts[i]), mask=ADULT if rx is ADULT else None) for i in saved[:3]],
            "gsm8k_hindi_dropped": sum(1 for sc in g_hi_sc if not _hindi_decide(sc, **kw)[0]),
        }
    report["hindi_web"]["what_if"] = what_if

    # --- Kept-token estimate for a cleaned general slice --------------------------------------------------------------
    pilot = {"english": 114e6, "hindi": 87e6, "python": 14e6}       # MIX_NOTES section 5 yield line (215M general)
    k_hi = report["hindi_web"]["kept_tokens_pct"] / 100
    k_en = report["english"]["kept_tokens_pct"] / 100
    k_fm = report["finemath"]["kept_tokens_pct"] / 100
    c_fm = 1 - report["finemath"]["strip_chrome"]["chars_removed_pct"] / 100
    est = {"english": pilot["english"] * k_en, "hindi": pilot["hindi"] * k_hi, "python": pilot["python"]}
    report["estimate"] = {
        "basis": "MIX_NOTES: pilot general slice 215M = English 114M + Hindi 87M + Python 14M; notes estimated ~200M kept",
        "keep_rates": {"english_tokens": round(k_en, 4), "hindi_tokens": round(k_hi, 4), "python": 1.0,
                       "finemath_docs_tokens": round(k_fm, 4), "finemath_chrome_chars": round(c_fm, 4)},
        "general_kept_M": {k: round(v / 1e6, 1) for k, v in est.items()},
        "general_kept_total_M": round(sum(est.values()) / 1e6, 1),
        "general_kept_pct": round(100 * sum(est.values()) / 215e6, 1),
        "finemath_75M_kept_M": round(75 * k_fm * c_fm, 1),
    }
    report["elapsed_s"] = round(time.time() - t0, 1)
    return report, {"fm": fm, "hi": hi}


def write_md(rep: dict, path: Path):
    L = []
    w = L.append
    w(f"# clean_mix measurement, {rep['date']} (rules {rep['rules_version']}, seed {rep['seed']})\n")
    w("Produced by `python -I experiments/pilot_math/clean_mix.py --measure`; every number here is also in measure.json. "
      "Rules implement MIX_NOTES.md section 5; regexes marked (notes) are copied from it, (here) were written in clean_mix.py. "
      f"FineMath thresholds of this run: {rep['finemath_thresholds']}.\n")
    fm, hi, en, g, est = rep["finemath"], rep["hindi_web"], rep["english"], rep["gsm8k"], rep["estimate"]

    w("## Samples\n")
    w(f"- FineMath-4+: {fm['sample']['docs']} documents, {fm['sample']['tokens']:,} multi32k_digits tokens after strip_chrome "
      f"(mean {fm['sample']['mean_tokens']} tokens, {fm['sample']['mean_chars']} chars); "
      + "; ".join(f"{x['shard']} row group {x['row_group']} ({x['rows']} rows)" for x in fm['sample']['where']))
    w(f"- hindi_web (fineweb-2 hin_Deva region of data/v2/train.u16, offsets {hi['sample']['region'][0]:,}-{hi['sample']['region'][1]:,}): "
      f"{hi['sample']['docs']} documents from {hi['sample']['blocks']} random 200k-token blocks, {hi['sample']['old_tokens']:,} multi32k tokens, mean {hi['sample']['mean_chars']} chars")
    w(f"- english (fineweb-edu region, chrome rule only): {en['sample']['docs']} documents from {en['sample']['blocks']} blocks, {en['sample']['old_tokens']:,} tokens")
    w(f"- GSM8K: {g['english_train_rows']} English train rows (build_mix format; mean {g['english_tokens']['mean']} tokens, max {g['english_tokens']['max']}) "
      f"and {g['hindi_train_rows']} Hindi rows (therajasekhar/gsm8k-indic hi/train)\n")

    def table(rules, unit):
        w(f"| rule | fires when | docs | % docs | % {unit} | first reason (docs) |")
        w("|---|---|---|---|---|---|")
        for name, r in rules.items():
            tag = "" if r["applied"] else " (not applied)"
            w(f"| {name}{tag} | {r['rule']} | {r['docs']} | {r['docs_pct']} | {r['tokens_pct']} | {r['first_reason_docs']} |")
        w("")

    def examples(rules):
        for name, r in rules.items():
            w(f"**{name}**: removes")
            for ex in r["examples_removed"]:
                vals = ", ".join(f"{k}={v}" for k, v in ex.items() if k != "snippet")
                w(f"- ({vals}) {ex['snippet']}")
            if not r["examples_removed"]:
                w("- (no document in the sample fires this rule)")
            w(f"{name}: borderline keeps")
            for ex in r["examples_borderline_kept"]:
                vals = ", ".join(f"{k}={v}" for k, v in ex.items() if k != "snippet")
                w(f"- ({vals}) {ex['snippet']}")
            w("")

    w("## FineMath\n")
    w(f"Kept {fm['kept_docs']}/{fm['sample']['docs']} documents ({fm['kept_docs_pct']}%), {fm['kept_tokens_pct']}% of tokens. "
      f"Dropped by first reason: {fm['dropped_by_first_reason']}.\n")
    w("Rules are evaluated on the document after `strip_chrome` (what a build would keep). The n-gram and line rules are "
      f"checked inside {WINDOW}-token windows (stride {STRIDE}), the unit MIX_NOTES section 3 measured them on; the density "
      f"rule over the whole document, exempting documents under {DIGIT_DENSITY_MIN_TOKENS} tokens (a GSM8K item is "
      f"{g['english_tokens']['mean']} tokens on average and digit-dense by nature). Digit tokens are the 57 single-digit tokens of multi32k_digits.\n")
    table(fm["rules"], "tokens")
    sc = fm["strip_chrome"]
    w(f"`strip_chrome` removed {sc['lines_removed']:,} of {sc['lines']:,} lines ({sc['lines_removed_pct']}%) and "
      f"{sc['chars_removed_pct']}% of characters, touching {sc['docs_touched']} documents; {sc['phantom_removed']} `\\phantom{{\\rule..}}` removed. "
      f"Patterns: date line `{DATE_LINE.pattern}` (notes); `{USER_LINE.pattern}` (notes), read as the `### <poster>` line that follows a date line; "
      f"short lines (<= {CHROME_LINE_MAX} chars) shaped like the notes' `Posted by|Reply|Share|Related|Read More|comments|views` widgets "
      f"(CHROME_LINE in clean_mix.py, anchoring written here); {len(MENU_LINES)} exact menu lines, `{MENU_LINE.pattern}` and `{RULE_LINE.pattern}` (here); "
      f"`{PHANTOM.pattern}` (notes).")
    w("Removed lines, examples: " + " | ".join(f"`{x}`" for x in sc["removed_line_examples"]) + "\n")
    w("### FineMath threshold sweep\n")
    w("Each row is one rule variant on its own: share of the FineMath sample it would drop, and how many of the 7,473 GSM8K items it would drop.\n")
    w("| variant | % docs | % tokens | GSM8K items dropped |")
    w("|---|---|---|---|")
    for row in fm["sweep"]:
        w(f"| {row['variant']} | {row['docs_pct']} | {row['tokens_pct']} | {row['gsm8k_dropped']} |")
    w("")
    w("### FineMath examples\n")
    examples(fm["rules"])

    w("## Hindi web\n")
    w(f"Kept {hi['kept_docs']}/{hi['sample']['docs']} documents ({hi['kept_docs_pct']}%), {hi['kept_tokens_pct']}% of tokens "
      f"({hi['sample']['token_unit']}). Dropped by first reason: {hi['dropped_by_first_reason']}.\n")
    w("Regexes (notes unless marked):\n")
    w(f"- FILM = `{FILM.pattern}`")
    w(f"- ENT = `{ENT.pattern}`")
    w(f"- LEAD = `{LEAD.pattern}`")
    w(f"- BIO = `{BIO.pattern}` with भारतीय and BIO_ROLE = `{BIO_ROLE.pattern}` (role list written here; hindi_wiki only)")
    w(f"- ADULT = `{ADULT.pattern}` (IGNORECASE)")
    w(f"- CHROME_WORDS = `{CHROME_WORDS.pattern}` (IGNORECASE; the notes give the list up to `read more|...`; written here as phrases, not bare nouns)")
    w(f"- NEWS = `{NEWS.pattern}` (classifier for the optional cap)\n")
    table(hi["rules"], "tokens")
    nw = hi["news_classifier"]
    w(f"News classifier ({nw['rule']}): {nw['docs_pct']}% of documents, {nw['tokens_pct']}% of tokens; {nw['share_of_kept_tokens_pct']}% of the kept tokens.\n")
    w("### Hindi what-if variants (not applied)\n")
    w("| variant | hindi_web docs no longer dropped | % tokens no longer dropped | docs newly dropped | GSM8K-Hindi items dropped |")
    w("|---|---|---|---|---|")
    for label, v in hi["what_if"].items():
        w(f"| {label} | {v['hindi_web_docs_no_longer_dropped']} | {v['hindi_web_tokens_no_longer_dropped_pct']} | {v['hindi_web_docs_newly_dropped']} | {v['gsm8k_hindi_dropped']} |")
    w("")
    for label, v in hi["what_if"].items():
        if v["examples_no_longer_dropped"]:
            w(f"{label}, documents it would keep:")
            for s in v["examples_no_longer_dropped"]:
                w(f"- {s}")
            w("")
    w("### Hindi examples (adult terms starred out)\n")
    examples(hi["rules"])

    w("## English (fineweb-edu), chrome rule only\n")
    w(f"Kept {en['kept_docs']}/{en['sample']['docs']} documents, {en['kept_tokens_pct']}% of tokens.\n")
    table(en["rules"], "tokens")

    w("## GSM8K false positives\n")
    w(f"- `clean_finemath` on {g['english_train_rows']} GSM8K train rows: kept {g['finemath_ok_kept']}, dropped {g['finemath_ok_dropped_by_reason']}; "
      f"strip_chrome removed {g['strip_chrome_lines_removed']} lines in {g['strip_chrome_rows_touched']} rows; "
      f"max digit density {g['max_digit_density']} ({g['rows_digit_density_ge_0.30']} rows >= 0.30, all under {DIGIT_DENSITY_MIN_TOKENS} tokens), "
      f"longest number {g['max_longest_number']} digits, longest digit-token run {g['max_digit_run']}, max 8-gram repeats {g['max_ngram_repeats']}.")
    for ex in g["finemath_dropped_examples"]:
        vals = ", ".join(f"{k}={v}" for k, v in ex.items() if k not in ("snippet", "reason"))
        w(f"  - dropped ({ex['reason']}; {vals}): {ex['snippet']}")
    w(f"- Hindi GSM8K rows are math QA: `hindi_ok` refuses them (ValueError) and `filter_doc('hindi_math_qa', ...)` routes them to "
      f"`hindi_math_qa_ok` (adult and chrome only): kept {g['hindi_math_qa_ok_kept']} of {g['hindi_train_rows']}, dropped "
      f"{g['hindi_math_qa_ok_dropped_by_reason']}. For the record, what the general-prose rules would have done:")
    w(f"- (not applied) F1-F3 on {g['hindi_train_rows']} Hindi GSM8K rows: kept {g['hindi_ok_kept']}, dropped {g['hindi_ok_dropped_by_reason']}; "
      f"max film density {g['hindi_max_film_density']}, max ENT hits {g['hindi_max_ent_hits']}. "
      f"FILM terms in the dropped rows: {g['hindi_dropped_film_terms']}; ENT terms: {g['hindi_dropped_ent_terms']}.")
    for ex in g["hindi_dropped_examples"]:
        vals = ", ".join(f"{k}={v}" for k, v in ex.items() if k not in ("snippet", "reason"))
        w(f"  - dropped ({ex['reason']}; {vals}): {ex['snippet']}")
    w(f"- `clean_finemath` on the Hindi GSM8K rows (for a future Hindi math slice): kept {g['hindi_finemath_ok_kept']}, dropped {g['hindi_finemath_ok_dropped_by_reason']}.\n")

    w("## Kept-token estimate\n")
    w(f"{est['basis']}. Measured keep rates by tokens: English {est['keep_rates']['english_tokens']}, Hindi {est['keep_rates']['hindi_tokens']}, "
      f"Python 1.0 (unfiltered). Cleaned general slice: {est['general_kept_M']} -> **{est['general_kept_total_M']}M of 215M ({est['general_kept_pct']}%)**. "
      f"FineMath: {est['keep_rates']['finemath_docs_tokens']} of tokens survive the drop rules at this run's thresholds and strip_chrome keeps "
      f"{est['keep_rates']['finemath_chrome_chars']} of the characters, so a 75M shard slice yields about {est['finemath_75M_kept_M']}M.\n")
    w(f"Elapsed {rep['elapsed_s']}s with {rep['workers']} workers.")
    path.write_text("\n".join(L), encoding="utf-8")


def write_sample(rep: dict, res: dict, args):
    """clean/sample_finemath.u16 and sample_hindi.u16: a leading EOS, then every kept document followed by EOS (the
    pilot's layout), encoded with multi32k_digits; meta.json describes both."""
    files = {}
    for name, key in (("sample_finemath.u16", "fm"), ("sample_hindi.u16", "hi")):
        parts = [np.asarray([EOS], dtype=np.uint16)] + [np.frombuffer(r["ids"], dtype=np.uint16) for r in res[key] if r["ok"]]
        arr = np.concatenate(parts)
        arr.tofile(OUT / name)
        files[name] = {"docs": len(parts) - 1, "tokens": int(len(arr))}
    tok = tokenizer()
    for name in files:
        sample = np.fromfile(OUT / name, dtype=np.uint16)[:300_000]
        files[name]["bytes_per_token"] = round(len(tok.decode(sample.tolist()).encode("utf-8")) / len(sample), 3)
    meta = {
        "format": "uint16", "vocab_size": 32768, "eos_id": EOS, "tokenizer": "data/multi32k_digits.json",
        "layout": "EOS, then each document followed by EOS (as data/pilot_math/train.u16)",
        "files": files,
        "rules_version": RULES_VERSION, "seed": args.seed, "date": rep["date"],
        "finemath": {"source": "HuggingFaceTB/finemath finemath-4plus (ODC-BY), pinned shards in data/pilot_math/raw/finemath-4plus",
                     "sampled": rep["finemath"]["sample"], "thresholds": rep["finemath_thresholds"],
                     "kept_docs": rep["finemath"]["kept_docs"],
                     "dropped_by_first_reason": rep["finemath"]["dropped_by_first_reason"],
                     "strip_chrome_chars_removed_pct": rep["finemath"]["strip_chrome"]["chars_removed_pct"],
                     "pipeline": "clean_finemath(text): strip_chrome -> encode -> finemath_ok"},
        "hindi": {"source": "data/v2/train.u16 hindi_web region (fineweb-2 hin_Deva, ODC-BY), decoded with data/multi32k.json",
                  "sampled": {k: v for k, v in rep["hindi_web"]["sample"].items() if k != "block_starts"},
                  "block_starts": rep["hindi_web"]["sample"]["block_starts"],
                  "kept_docs": rep["hindi_web"]["kept_docs"], "dropped_by_first_reason": rep["hindi_web"]["dropped_by_first_reason"],
                  "old_tokens_kept": rep["hindi_web"]["kept_tokens"], "pipeline": "hindi_ok(text) -> encode"},
        "built_by": "experiments/pilot_math/clean_mix.py --apply-sample",
        "measurement": "measure.json / measure.md in this folder",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return files


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--measure", action="store_true", help="sample, filter, write clean/measure.json and measure.md")
    ap.add_argument("--apply-sample", action="store_true",
                    help="also write the kept documents as clean/sample_finemath.u16, sample_hindi.u16 + meta.json")
    ap.add_argument("--n-finemath", type=int, default=2000)
    ap.add_argument("--n-hindi", type=int, default=2000)
    ap.add_argument("--n-english", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=2, help="pool size for encoding (2: other jobs share this machine)")
    fm = ap.add_argument_group("FineMath thresholds (defaults: MIX_NOTES; the sweep in measure.md shows the alternatives)")
    fm.add_argument("--long-number-digits", type=int, default=LONG_NUMBER_DIGITS)
    fm.add_argument("--digit-density", type=float, default=DIGIT_DENSITY)
    fm.add_argument("--digit-density-min-tokens", type=int, default=DIGIT_DENSITY_MIN_TOKENS)
    fm.add_argument("--ngram-repeats", type=int, default=NGRAM_REPEATS)
    fm.add_argument("--line-repeats", type=int, default=LINE_REPEATS)
    args = ap.parse_args()
    if not (args.measure or args.apply_sample):
        ap.error("choose --measure and/or --apply-sample")
    rep, res = measure(args)
    if args.apply_sample:
        rep["sample_files"] = write_sample(rep, res, args)
        print(f"  wrote {rep['sample_files']}")
    (OUT / "measure.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    write_md(rep, OUT / "measure.md")
    print(f"wrote {OUT / 'measure.json'} and measure.md in {rep['elapsed_s']}s")


if __name__ == "__main__":
    main()
