"""Hindi (Devanagari) worked-solution text for the 1B math recipe, in build_worked_v2.py's frame
("प्रश्न: … / हल: / one step per line / उत्तर: N" + EOS 32767), from the three Hindi word-problem sets of
raw/DOWNLOADS.md "2026-12-14, second batch". Builds data/pilot_math/hindi_math/.

    python -I experiments/pilot_math/build_hindi_math.py
    python -I experiments/pilot_math/build_hindi_math.py --out some/dir --seed 2026 --val-frac 0.02 --orca-max-share 0.5

Sources (all MIT; revisions pinned in raw/DOWNLOADS.json and listed in the output folder's LICENSES.md):
  gsm8k_indic  therajasekhar/gsm8k-indic data/hi/train.parquet, 7,473 rows, NLLB-200 translation of GSM8K train;
               `index` is the GSM8K train row (checked against source_question). Dropped: translation_status
               partial_source_fallback (the solution stayed English), quality_flags target_script_missing, and rows
               that keep a stray '<', '>', '\\' or '#' once the <<...>> marks are removed (the '<<<' typo is handled).
               Variants: main (the steps as given, marks removed, one step per line; the `machine` rows hold the
               whole solution in one paragraph, which is split at sentence ends: '।', or '.' after a letter) and
               terse (the arithmetic lines "a op b = c" from the calculator marks, re-evaluated exactly as
               build_worked_v2.arithmetic_lines does; when the Hindi marks are missing or broken the English
               source_answer's marks are used, counted; no terse variant when the last result is not the final).
               Nothing is dropped for the other quality_flags (math_marker_mismatch, a displaced calculator mark,
               is on 46% of the kept rows and reads "12/60 = $ कमाता है 0.2 प्रति मिनट"); each gsm8k_indic line of
               index.jsonl carries the row's flags so a stricter slice can be cut without a rebuild.
  gsm8k_hindi  bingbangboom/gsm8k-hindi train_main and train_socratic, 7,473 rows each, IndicTrans2 translation of
               GSM8K train in GSM8K's row order (checked by the multiset of numbers in the question, also at shifted
               offsets). A row is kept when its final answer parses and equals the GSM8K answer of the same row: the
               last '####' or '###' marker (with or without a space; '###N' is a frequent artefact; the translator
               sometimes moves it into the last sentence, "p = $1000 ####1000 मिलता है": the token is cut out), or,
               without a marker, the last number of the answer when the question's numbers also agree with the
               GSM8K row. Broken calculator marks ('<48/2 = 24>>', '<<...>', '<...') are removed; a row left with
               '<', '>', '\\', '#' or '= =' is dropped (LaTeX fragments, a second '###'), as is a train_main row
               with '* *'. Socratic answers
               use ' * * ' as the sub-question marker (the original '**'; newlines are lost): a row is kept when,
               after an artefact leading marker is dropped, its marker count equals the English socratic row's and
               it ends with a step; each "step. next sub-question?" segment becomes two lines, as worked_v2, or
               stays one line when the translation dropped the punctuation between them (counted).
  orca_hindi   GenVRadmin/Aryabhatta-Orca-Maths-Hindi, 200,000 rows, a translation of
               microsoft/orca-math-word-problems-200k (200,035 rows) at the same row index (checked by question
               numbers: 86% identical, the rest number words vs digits; nothing matches at a shifted index, so no
               drift). No answer marker: the final answer is the last number of the English answer, taken only when
               (a) it is a plain number (not part of a fraction, ratio, exponent or word), (b) it also appears in
               the Hindi answer (rows passing a+b are stats.json's "qualify" figure) and (c) it is also the LAST
               number of the Hindi answer (stricter than b: in sampled rows the English last number was a restated
               given, "20 quarters in 5 dollars" -> 5). Also dropped: an English answer whose tail calls the problem
               inconsistent or unanswerable ("please check the details", "cannot determine": its last number is no
               answer), no Devanagari in question or answer, a
               translator placeholder, LaTeX or markdown left in the Hindi text ('<ID3', '<<<<', '\\frac', '* *':
               any '<', '>', '\\', '#' or '* *'), Hindi question numbers not a sub-multiset of the English
               question's (translation typos), a 2-8 word phrase repeated 3+ times in a row (translation loops), a
               Hindi answer shorter than half the English one (truncation; the median ratio is 0.8), an English
               question sharing an exact or word 13-gram match with GSM8K test (the 10 rows DOWNLOADS.md lists,
               recomputed). Capped at --orca-cap kept rows (seed). The Hindi answer is written as given (one
               paragraph), then the answer line.

Decontamination of every source against the Hindi GSM8K test renderings (nvidia/GSM8K-Hi test.jsonl,
ai4bharat/indic-gsm8k Hindi columns, therajasekhar hi/test, bingbangboom test_main and test_socratic): exact match on
the stripped question, match on the normalised question (case, punctuation, Devanagari digits and whitespace folded),
near-duplicates by word 5-gram Jaccard >= --jaccard (0.5), and the signature match DOWNLOADS.md describes: the multiset
of the question's numbers plus the final answer, for every Hindi rendering and the English GSM8K test question, applied
when the question has at least --sig-min-numbers numbers (2: with one number most hits are short-problem coincidences,
DOWNLOADS.md's "background rate"; hits at 1, 2 and 3 are all counted in stats.json). Drops are counted per source.

Output, in the layout of data/pilot_math/worked_v2 (train.py's load_memmap needs meta["train"], meta["val"],
"vocab_size", "tokenizer", "bytes_per_token"):
  train.u16, val.u16   uint16 token ids, a leading EOS then shuffled examples, each ending in EOS
  meta.json            as worked_v2, plus "shards", "sources" per source.variant and "downloads"
  shards/<split>.<source>.<variant>.u16   the same examples grouped by source and variant, in stream order
  index.jsonl          one line per example: split, token offset, length, source, variant, pid (source row), lang,
                       and for gsm8k_indic the row's quality_flags
  stats.json           counts per source (read, kept, dropped by reason), decontamination drops, tokens, verification
  samples.txt          six examples decoded back from train.u16, two per source
  LICENSES.md          the three sources, their licences and pinned revisions
Val holds out 2% of the problems, all variants of a problem in one split. For the two GSM8K-derived sources these are
the problems worked_v2 holds out (its index.jsonl, so no GSM8K problem is in worked_v2's val and this corpus's train or
the other way round; a random 2% of GSM8K rows when that file is absent or --val-pids none); for Orca a random 2%.

Review 2026-12-15 (experiments/pilot_math/REVIEW.md items 5 and 6), what this build does on top of the above. Output
goes to data/pilot_math/hindi_math_clean/ (data/pilot_math/hindi_math/ is the first build, left as it was):
  * gsm8k_indic: a row whose question numbers differ from its English source_question is dropped; the prose (main)
    variant of a math_marker_mismatch row (displaced calculator mark) is stripped, and so is any prose variant with a
    dangling "=", a broken decimal ("80 x. 8") or an "a op b = c" that does not evaluate to c (prose_math_problem); the
    terse variant, rebuilt from the re-evaluated marks, stays. The flags are no longer needed downstream.
  * gsm8k_hindi: train_socratic is not built (--with-socratic restores it); main rows need equal question numbers and
    pass prose_math_problem.
  * orca_hindi: only rows whose English question is a GSM8K train question (normalised) and whose answer equals GSM8K's
    gold (no text-only answer rule reaches 99% precision, see build_orca_en.trust_measurement); question numbers must
    equal the English ones; prose_math_problem; at most --orca-max-share (0.5) of all examples. Each such row follows
    its GSM8K problem's split.
  * every source: a GSM8K train row whose English question matches an English eval question
    (build_worked_v2.english_eval_questions: exact, normalised, 5-gram Jaccard, 13-gram, signature) is dropped
    (cross-lingual decontamination); the reasoning set joins the Hindi decontamination lists; an example with an
    untranslated English word (3+ lower-case Latin letters) is dropped; every example passes
    clean_mix.filter_doc("hindi_math_qa", ...) (adult and chrome only, never the film filter).
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(HERE))
from build_worked_v2 import (ANSWER_LINE_RE, EOS, FOLD, FRAMES, JACCARD, RAW, REASONING_SET, TOK_NEW, Decontaminator,
                             arithmetic_lines, body_lines, english_eval_questions, fmt_number, gsm8k_gold, prose_arithmetic_wrong,
                             make_text, norm_question, normalise_final, one_line, shingles)
from anulm.bpe import BPE

OUT = ROOT / "data" / "pilot_math" / "hindi_math_clean"         # the reviewed build; data/pilot_math/hindi_math is the first
WORKED_V2_INDEX = ROOT / "data" / "pilot_math" / "worked_v2_clean" / "index.jsonl"
LANG = "hi"
SEED = 2026
VAL_FRAC = 0.02
ORCA_CAP = 60_000
ORCA_MAX_SHARE = 0.5          # Orca-Hindi (machine-translated) examples at most this share of all examples (review item 5a)
SIG_MIN_NUMBERS = 2
LEN_RATIO_MIN = 0.5

# source name -> (hub repo, local folder under raw/)
SOURCES = {"gsm8k_indic": ("therajasekhar/gsm8k-indic", "therajasekhar__gsm8k-indic"),
           "gsm8k_hindi": ("bingbangboom/gsm8k-hindi", "bingbangboom__gsm8k-hindi"),
           "orca_hindi": ("GenVRadmin/Aryabhatta-Orca-Maths-Hindi", "GenVRadmin__Aryabhatta-Orca-Maths-Hindi")}
UPSTREAM = ("openai/gsm8k", "microsoft/orca-math-word-problems-200k")
EVAL_ONLY = ("nvidia/GSM8K-Hi", "ai4bharat/indic-gsm8k")

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")          # a number token; '60-15' gives 60 and 15, not -15
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
# punctuation for the normalised question: everything but word characters, Devanagari (danda '।' '॥' excluded) and
# a decimal point between digits
PUNCT_RE = re.compile(r"[^\w\sऀ-ॣ०-ॿ.]|(?<!\d)\.|\.(?!\d)")
# '।' ends a sentence, so does '.' after a letter or ')'; not after a digit ('10. 50') or an operator ('44 *. 25')
SENTENCE_SPLIT_RE = re.compile(r"(?<=[।?!])\s+|(?<=[A-Za-zऀ-ॿ)]\.)\s+")
SOCRATIC_SEG_RE = re.compile(r"^(.*(?:[।?!]|[A-Za-zऀ-ॿ)]\.))\s+([^।?!]*\?)$", re.S)  # step sentences, then the next sub-question
ANN_LOOSE_RE = re.compile(r"<{2,}[^<>]*>{2,}")                  # therajasekhar: <<...>> and the '<<<...>>' typo
MARK_RE = re.compile(r"<{1,3}\s*[\d\s+\-*/().,=%$x×÷]*>{1,3}")  # bingbangboom: complete or half-broken marks
HASH_FINAL_RE = re.compile(r"#{3,4}\s*(-?[\d,]*\.?\d+)")
STAR_RE = re.compile(r"\*\s\*")
LOOP_RE = re.compile(r"(\S+(?:\s+\S+){1,7})(?:\s+\1){2,}")      # a 2-8 word phrase, three or more times in a row
STRAY_RE = re.compile(r"[<>\\#]")     # what no cleaned text may keep: half marks, '<ID3' placeholders, '<<<<' runs, LaTeX, '#'
# Prose arithmetic in a translated solution (review item 5c). A "=" with no number after it is a calculator mark the
# translator moved away from its result ("12/60 = $ कमाता है 0.2 प्रति मिनट"); an "a op b = c" whose value is not c is
# a translation that dropped a digit or a decimal point ("1500*8=$" for 1500*.8). Either makes the prose wrong.
DANGLING_EQ_RE = re.compile(r"=(?![\s$₹]*[-.\d])")
BROKEN_DECIMAL_RE = re.compile(r"(?:\b[x×*]|[-+/])\s*\.\s+\d")     # "80 x. 8 = 64": the translation split ".8" off its operator
# Untranslated English left in a Hindi example: a word with 3+ lower-case Latin letters ("pies", "stuffed animals",
# "iPhone", "Ziggy"). All-capital acronyms (MPH, NYC, COVID) and single letters (x, A, B) are allowed.
LATIN_WORD_RE = re.compile(r"[A-Za-z]*[a-z]{3,}[A-Za-z]*")
# Orca-Math's GPT-4 sometimes ends by calling the problem inconsistent or unanswerable ("it seems there may be a mistake
# in the information provided. Please check the details"); its last number is then a restated given, not an answer.
# Checked on the tail of the English answer only: "I made a mistake ... what is the correct result?" is a common
# legitimate problem template.
DOUBT_RE = re.compile(r"please (?:check|provide|re-?\w+|verify|clarify)|there (?:seems|appears|might|may) to be|there (?:might|may) be|"
                      r"cannot (?:be )?determine|can't (?:be )?determine|not possible|impossible|does ?n[o']t make sense|inconsistent|"
                      r"contradict|error in the|mistake in the|must be an error|typo|re-?evaluate|re-?check|clarif|"
                      r"not enough information|insufficient information|no solution|incorrect information|missing information")
DOUBT_TAIL = 300
FRACTION_CHARS = set("/:{}^_\\")
WORD_RE = re.compile(r"\w+")
NGRAM = 13


# ---------------- text ----------------

def numbers(s: str) -> list[str]:
    """Canonical number tokens of a text, Devanagari digits as ASCII, thousands commas removed."""
    return [fmt_number(x) for x in NUMBER_RE.findall(THOUSANDS_RE.sub("", s.translate(DEV_DIGITS)))]


def prose_math_problem(text: str):
    """None when every '=' in the text has a number after it and every plain 'a op b = c' evaluates to c (to the cent
    or 0.1%); else the reason ("dangling_equals" or "wrong_arithmetic")."""
    t = text.translate(DEV_DIGITS)
    if DANGLING_EQ_RE.search(t):
        return "dangling_equals"
    if BROKEN_DECIMAL_RE.search(t):
        return "broken_decimal"
    if prose_arithmetic_wrong(t):
        return "wrong_arithmetic"
    return None


def has_devanagari(s: str) -> bool:
    return bool(DEVANAGARI_RE.search(s))


def norm_hi(q: str) -> str:
    """Normalised Hindi question: folded quotes/dashes, Devanagari digits as ASCII, lower case, punctuation (danda
    included) removed, whitespace collapsed. Not build_worked_v2.norm_question: \\w+ splits a Devanagari word at
    every vowel sign."""
    return " ".join(PUNCT_RE.sub(" ", one_line(q).translate(FOLD).translate(DEV_DIGITS).lower()).split())


def sentences(line: str) -> list[str]:
    return [s for s in SENTENCE_SPLIT_RE.split(line) if s.strip()]


def step_lines(body: str) -> list[str]:
    """One sentence per line: the given lines, each split at sentence ends."""
    return [s for line in body_lines(body) for s in sentences(line)]


def en_words(q: str) -> list[str]:
    return WORD_RE.findall(q.lower())


def read_parquet(path: Path, columns=None):
    import pyarrow.parquet as pq            # the parquet files are downloads: pyarrow only, no pickles
    return pq.read_table(path, columns=columns).to_pylist()


def gsm8k_final(answer: str):
    f = normalise_final(answer.rpartition("####")[2])
    return fmt_number(f) if f is not None else None


# ---------------- decontamination ----------------

class HindiDecontaminator:
    """Hindi renderings of the GSM8K test questions: exact (stripped text), normalised (norm_hi) and near-duplicate
    by word 5-gram Jaccard, as build_worked_v2.Decontaminator, plus the (question numbers, final answer) signature
    match of raw/DOWNLOADS.md for questions with at least min_numbers numbers."""

    def __init__(self, questions, signatures, jaccard: float, min_numbers: int):
        self.jaccard, self.min_numbers = jaccard, min_numbers
        self.signatures = signatures
        self.exact = {q.strip() for q in questions}
        self.by_norm, self.shingles, self.index, self.texts = {}, [], defaultdict(set), []
        for q in dict.fromkeys(questions):
            n, i = norm_hi(q), len(self.shingles)
            self.by_norm.setdefault(n, i)
            sh = shingles(n)
            self.shingles.append(sh)
            self.texts.append(one_line(q))
            for s in sh:
                self.index[s].add(i)

    def check(self, q: str, final: str, q_numbers=None):
        """(kind, test index, jaccard); kind None when the question is no match."""
        if q.strip() in self.exact:
            return "exact", None, 1.0
        n = norm_hi(q)
        if n in self.by_norm:
            return "normalised", self.by_norm[n], 1.0
        sh = shingles(n)
        hits = Counter(i for s in sh for i in self.index.get(s, ()))
        best, best_i = 0.0, None
        for i, c in hits.items():
            j = c / (len(sh) + len(self.shingles[i]) - c)
            if j > best:
                best, best_i = j, i
        if best >= self.jaccard:
            return "near_duplicate", best_i, best
        nums = tuple(sorted(numbers(q) if q_numbers is None else q_numbers))
        if len(nums) >= self.min_numbers and (nums, final) in self.signatures:
            return "signature", None, best
        return None, best_i, best


def load_hindi_tests(raw: Path, stats: dict):
    """Questions and (question numbers, final) signatures of every Hindi GSM8K test rendering plus the English test
    questions' signatures. The final is GSM8K main/test's at the same row (DOWNLOADS.md: same order for all of them)
    and, where the Hindi answer carries a '####'/'###' marker, that number too."""
    gt = read_parquet(raw / "main" / "test-00000-of-00001.parquet", ["question", "answer"])
    finals = [gsm8k_final(r["answer"]) for r in gt]
    sets = {}
    nv = [json.loads(l) for l in (raw / "nvidia__GSM8K-Hi" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sets["nvidia/GSM8K-Hi test.jsonl"] = [(r["question"], r["answer"]) for r in nv]
    a4 = read_parquet(raw / "ai4bharat__indic-gsm8k" / "test.parquet", ["question_Hindi_translation", "answer_Hindi_translation"])
    sets["ai4bharat/indic-gsm8k test.parquet Hindi columns"] = [(r["question_Hindi_translation"], r["answer_Hindi_translation"]) for r in a4]
    tj = read_parquet(raw / "therajasekhar__gsm8k-indic" / "data" / "hi" / "test.parquet", ["question", "answer"])
    sets["therajasekhar/gsm8k-indic hi/test"] = [(r["question"], r["answer"]) for r in tj]
    for name in ("test_main", "test_socratic"):
        rows = read_parquet(raw / "bingbangboom__gsm8k-hindi" / "data" / f"{name}-00000-of-00001.parquet", ["question", "answer"])
        sets[f"bingbangboom/gsm8k-hindi {name}"] = [(r["question"], r["answer"]) for r in rows]
    questions, sig_all = [], {k: set() for k in (1, 2, 3)}
    for name, rows in sets.items():
        for i, (q, a) in enumerate(rows):
            questions.append(q)
            fins = {finals[i]} if i < len(finals) and finals[i] else set()
            m = HASH_FINAL_RE.findall(a)
            if m:
                fins.add(fmt_number(m[-1]))
            nums = tuple(sorted(numbers(q)))
            for k in sig_all:
                if len(nums) >= k:
                    sig_all[k].update((nums, f) for f in fins)
    for i, r in enumerate(gt):
        nums = tuple(sorted(numbers(r["question"])))
        for k in sig_all:
            if len(nums) >= k and finals[i]:
                sig_all[k].add((nums, finals[i]))
    # the reasoning set (experiments/reasoning, every language): its own answers, not GSM8K's row order
    if REASONING_SET.exists():
        rs = [json.loads(l) for l in REASONING_SET.read_text(encoding="utf-8").splitlines() if l.strip()]
        sets["experiments/reasoning/reasoning_set.jsonl"] = [(r["q"], "") for r in rs]
        for r in rs:
            questions.append(r["q"])
            nums, f = tuple(sorted(numbers(r["q"]))), normalise_final(str(r.get("answer", "")))
            for k in sig_all:
                if f is not None and len(nums) >= k:
                    sig_all[k].add((nums, fmt_number(f)))
    stats["decontamination"] = {"test_sets": {k: len(v) for k, v in sets.items()}, "gsm8k_main_test_rows": len(gt),
                                "distinct_hindi_test_questions": len(set(q.strip() for q in questions)),
                                "signatures_by_min_numbers": {str(k): len(v) for k, v in sig_all.items()}}
    return questions, sig_all, gt


# ---------------- sources ----------------

def build_gsm8k_indic(raw: Path, gsm8k_train, decon: HindiDecontaminator, stats: dict, en_bad: dict):
    rows = read_parquet(raw / "therajasekhar__gsm8k-indic" / "data" / "hi" / "train.parquet",
                        ["index", "question", "answer", "final_answer", "source_question", "source_answer",
                         "translation_status", "quality_flags"])
    drops, terse_drops, main_drops, info = Counter(), Counter(), Counter(), Counter()
    st = stats["gsm8k_indic"] = {"file": "therajasekhar__gsm8k-indic/data/hi/train.parquet", "read": len(rows),
                                 "translation_status": dict(Counter(r["translation_status"] for r in rows)),
                                 "quality_flags": dict(Counter(f for r in rows for f in (r["quality_flags"] or [])))}
    problems = []
    for r in rows:
        pid, flags = int(r["index"]), r["quality_flags"] or []
        if not (0 <= pid < len(gsm8k_train)) or gsm8k_train[pid]["question"].strip() != r["source_question"].strip():
            drops["index_not_gsm8k_row"] += 1
            continue
        if r["translation_status"] == "partial_source_fallback":
            drops["solution_in_english"] += 1
            continue
        if "target_script_missing" in flags:
            drops["target_script_missing"] += 1
            continue
        if pid in en_bad:                                   # the English source row matches an eval question
            drops[f"english_source_{en_bad[pid]}"] += 1
            continue
        if Counter(numbers(r["question"])) != Counter(numbers(r["source_question"])):
            drops["question_numbers_differ_from_english"] += 1   # a number changed or lost in translation ($1200 -> $200)
            continue
        steps, sep, final_raw = r["answer"].rpartition("####")
        final = normalise_final(final_raw) if sep else None
        if final is None or fmt_number(final) != fmt_number(r["final_answer"]):
            drops["bad_final"] += 1
            continue
        final = fmt_number(final)
        question = one_line(r["question"])
        kind, ti, j = decon.check(question, final)
        if kind:
            drops[kind] += 1
            continue
        body = ANN_LOOSE_RE.sub("", steps)
        if STRAY_RE.search(question + body) or STAR_RE.search(body):
            drops["unrepairable_marks"] += 1
            continue
        lines = step_lines(body)
        if not lines or not has_devanagari(body):
            drops["empty_or_non_devanagari_solution"] += 1
            continue
        # the prose (main) variant: stripped when its calculator marks were displaced by the translation (the
        # math_marker_mismatch flag) or its arithmetic does not check; the terse variant, rebuilt from the marks and
        # re-evaluated, stays
        if "math_marker_mismatch" in flags:
            main_drops["displaced_calculator_mark"] += 1
            lines = []
        else:
            why_prose = prose_math_problem(body)
            if why_prose:
                main_drops[why_prose] += 1
                lines = []
        if "\n" not in steps.strip():
            info["one_paragraph_rows_split_at_sentences"] += 1
        if re.search(r"[०-९]", r["answer"]):
            info["devanagari_digits_in_answer"] += 1
        terse, why = arithmetic_lines(steps)
        if why in ("no_annotation", "bad_annotation"):      # the translation lost or garbled the marks
            terse2, why2 = arithmetic_lines(r["source_answer"].rpartition("####")[0])
            if not why2:
                terse, why, info["terse_from_source_marks"] = terse2, None, info["terse_from_source_marks"] + 1
        if not why and terse[-1].rpartition(" = ")[2] != final:
            terse, why = None, "final_not_computed"           # the last step was prose: the lines would not reach the answer
        if why:
            terse_drops[why] += 1
        if not lines and not terse:
            drops["no_variant_left"] += 1
            continue
        problems.append({"source": "gsm8k_indic", "pid": pid, "question": question, "final": final,
                         "variants": {"main": lines, "terse": terse or []}, "flags": sorted(flags)})
    st.update({"kept_problems": len(problems), "dropped": dict(drops), "terse_variant_missing": dict(terse_drops),
               "main_variant_stripped": dict(main_drops),
               "kept_variants": {v: sum(1 for pr in problems if pr["variants"][v]) for v in ("main", "terse")},
               "kept_by_quality_flags": {",".join(k) or "(none)": v for k, v in
                                         Counter(tuple(pr["flags"]) for pr in problems).most_common()},
               "notes": dict(info)})
    return problems


def parse_bb_final(answer: str):
    """(final, body, how) from a bingbangboom answer: the last '####'/'###' marker (how 'marker' at the end,
    'marker_embedded' when the translator moved it into the last sentence, "p = $1000 ####1000 मिलता है": the
    token is cut out and the words stay), else the last number of the last line; (None, None, reason) when there
    is none or there are several markers."""
    marks = list(HASH_FINAL_RE.finditer(answer))
    if marks:
        m = marks[-1]
        tail = answer[m.end():]
        if "###" in answer[:m.start()] or "###" in tail:
            return None, None, "multiple_markers"
        embedded = bool(tail.strip(" .।\"'"))
        return fmt_number(m.group(1)), answer[:m.start()] + " " + tail, "marker_embedded" if embedded else "marker"
    nums = numbers(answer.strip().split("\n")[-1])
    if not nums:
        return None, None, "no_final"
    return nums[-1], answer, "last_number"


def socratic_lines(body: str, n_sub: int, info: Counter):
    """(lines, None) for a cleaned bingbangboom socratic answer, or (None, reason). body holds 'Q1? * * step1
    Q2? * * step2 …'; n_sub is the number of '**' sub-questions in the English socratic row. A middle segment
    becomes a step line and a sub-question line when a sentence end precedes its trailing question; when the
    translation dropped that punctuation ("…6 पृष्ठ लिखते हैं वह हर सप्ताह कितने पृष्ठ लिखते हैं?") or the question
    mark, the segment stays one line (counted in info). The first segment may be an imperative ("एक चर को
    परिभाषित करें", GSM8K's "Define a variable"); the last must be a step, not a question."""
    body = body.strip()
    if body.startswith("* *"):                               # artefact: a marker before the first sub-question
        body = body[3:]
    segs = [" ".join(s.split()) for s in STAR_RE.split(body)]
    if len(segs) - 1 != n_sub:
        return None, "socratic_marker_count"
    if n_sub == 0 or not segs[0] or not segs[-1] or segs[-1].endswith("?"):
        return None, "socratic_structure"
    lines, unsplit = [segs[0]], 0
    for seg in segs[1:-1]:
        m = SOCRATIC_SEG_RE.match(seg)
        if m:
            lines += [m.group(1).strip(), m.group(2).strip()]
        elif seg:
            lines.append(seg)
            unsplit += 1
        else:
            return None, "socratic_structure"
    lines.append(segs[-1])
    if unsplit:
        info["socratic_rows_with_unsplit_segment"] += 1
        info["socratic_unsplit_segments"] += unsplit
    return lines, None


def build_gsm8k_hindi(raw: Path, gsm8k_train, gsm8k_soc, decon: HindiDecontaminator, stats: dict, en_bad: dict,
                      with_socratic: bool = False):
    folder = raw / "bingbangboom__gsm8k-hindi" / "data"
    main_rows = read_parquet(folder / "train_main-00000-of-00001.parquet", ["question", "answer"])
    soc_rows = read_parquet(folder / "train_socratic-00000-of-00001.parquet", ["question", "answer"])
    assert len(main_rows) == len(soc_rows) == len(gsm8k_train) == len(gsm8k_soc), "row counts"
    st = stats["gsm8k_hindi"] = {"files": ["bingbangboom__gsm8k-hindi/data/train_main", "bingbangboom__gsm8k-hindi/data/train_socratic"],
                                 "read": {"train_main": len(main_rows), "train_socratic": len(soc_rows)}}
    # alignment with GSM8K train, by the multiset of numbers in the question, at offset 0 and shifted
    en_nums = [Counter(numbers(g["question"])) for g in gsm8k_train]
    hi_nums = [Counter(numbers(r["question"])) for r in main_rows]
    same = sum(a == b for a, b in zip(hi_nums, en_nums))
    shifted = {}
    for k in (-2, -1, 1, 2):
        shifted[str(k)] = sum(1 for i, h in enumerate(hi_nums) if sum(h.values()) >= 2 and h != en_nums[i]
                              and 0 <= i + k < len(en_nums) and h == en_nums[i + k])
    st["alignment"] = {"same_index_question_numbers": same, "rows": len(main_rows),
                       "matches_at_shifted_index_only": shifted,
                       "socratic_question_differs_from_main": sum(norm_hi(a["question"]) != norm_hi(b["question"]) for a, b in zip(main_rows, soc_rows)),
                       "gsm8k_socratic_question_equals_main": sum(a["question"].strip() == b["question"].strip() for a, b in zip(gsm8k_train, gsm8k_soc))}
    assert same / len(main_rows) >= 0.8, f"bingbangboom rows do not align with GSM8K train ({same}/{len(main_rows)})"
    drops = {"main": Counter(), "socratic": Counter()}
    final_how = {"main": Counter(), "socratic": Counter()}
    problem_drops, info = Counter(), Counter()
    problems = []
    for i, (mr, sr, g, gs) in enumerate(zip(main_rows, soc_rows, gsm8k_train, gsm8k_soc)):
        gfinal = gsm8k_final(g["answer"])
        if gfinal is None:
            problem_drops["gsm8k_final_not_numeric"] += 1
            continue
        if i in en_bad:                                     # the English source row matches an eval question
            problem_drops[f"english_source_{en_bad[i]}"] += 1
            continue
        if hi_nums[i] != en_nums[i]:
            problem_drops["question_numbers_differ_from_english"] += 1   # a number changed or lost in translation
            continue
        question = one_line(mr["question"])
        kind, ti, j = decon.check(question, gfinal, list(hi_nums[i].elements()))
        if kind:
            problem_drops[kind] += 1
            continue
        aligned = hi_nums[i] == en_nums[i] or (
            sum((hi_nums[i] & en_nums[i]).values()) / max(1, sum((hi_nums[i] | en_nums[i]).values())) >= 0.5)
        variants = {}
        for variant, row in (("main", mr), ("socratic", sr)) if with_socratic else (("main", mr),):
            final, body, how = parse_bb_final(row["answer"])
            if final is None:
                drops[variant][how] += 1
                continue
            if final != gfinal:
                drops[variant][f"final_disagrees_gsm8k_{how}"] += 1
                continue
            if how == "last_number" and not aligned:
                drops[variant]["unaligned_row"] += 1
                continue
            body = MARK_RE.sub("", body)
            if STRAY_RE.search(question + body) or "= =" in body:
                drops[variant]["unrepairable_marks"] += 1
                continue
            if variant == "main":
                if STAR_RE.search(body):
                    drops[variant]["star_artefact"] += 1
                    continue
                lines = step_lines(body)
                if not lines or not has_devanagari(body):
                    drops[variant]["empty_or_non_devanagari_solution"] += 1
                    continue
                why_prose = prose_math_problem(body)
                if why_prose:
                    drops[variant][why_prose] += 1
                    continue
            else:
                lines, why = socratic_lines(body, gs["answer"].count("**"), info)
                if why:
                    drops[variant][why] += 1
                    continue
            final_how[variant][how] += 1
            variants[variant] = lines
        if not variants:
            problem_drops["no_variant_kept"] += 1
            continue
        problems.append({"source": "gsm8k_hindi", "pid": i, "question": question, "final": gfinal,
                         "variants": {"main": variants.get("main", []), "socratic": variants.get("socratic", [])}})
    kept = {v: sum(1 for p in problems if p["variants"][v]) for v in ("main", "socratic")}
    st["socratic_shard"] = ("built (--with-socratic)" if with_socratic else
                            "not built: 3,035 of its kept rows ran a step and the next sub-question together on one line "
                            "(review item 5b); --with-socratic restores it")
    st.update({"kept_problems": len(problems), "kept_rows": kept,
               "keep_rate": {v: round(kept[v] / len(main_rows), 3) for v in kept},
               "dropped_problem": dict(problem_drops), "dropped_rows": {v: dict(c) for v, c in drops.items()},
               "final_parsed_from": {v: dict(c) for v, c in final_how.items()}, "notes": dict(info)})
    return problems


def english_final(answer: str):
    """(final, None) from the last number of an Orca-Math English answer, or (None, reason)."""
    a = THOUSANDS_RE.sub("", answer.strip())
    ms = list(NUMBER_RE.finditer(a))
    if not ms:
        return None, "no_number_in_english_answer"
    s, e = ms[-1].span()
    before, after = a[:s].rstrip()[-1:], a[e:].lstrip()[:1]
    if before in FRACTION_CHARS or after in FRACTION_CHARS:
        return None, "english_final_in_fraction_or_ratio"
    if a[s - 1:s].isalpha() or a[e:e + 1].isalpha():
        return None, "english_final_glued_to_word"
    return fmt_number(ms[-1].group()), None


def build_orca_hindi(raw: Path, gsm8k_test, decon: HindiDecontaminator, stats: dict, rng: random.Random, cap: int,
                     gold: dict, en_decon: Decontaminator):
    hi = read_parquet(raw / "GenVRadmin__Aryabhatta-Orca-Maths-Hindi" / "data" / "train-00000-of-00001.parquet", ["Question", "Answer"])
    en = read_parquet(raw / "microsoft__orca-math-word-problems-200k" / "data" / "train-00000-of-00001.parquet", ["question", "answer"])
    assert len(hi) <= len(en), (len(hi), len(en))
    st = stats["orca_hindi"] = {"file": "GenVRadmin__Aryabhatta-Orca-Maths-Hindi/data/train-00000-of-00001.parquet",
                                "english_file": "microsoft__orca-math-word-problems-200k/data/train-00000-of-00001.parquet",
                                "read": len(hi), "english_rows": len(en)}
    test_norm, test_grams = set(), set()
    for r in gsm8k_test:
        w = en_words(r["question"])
        test_norm.add(" ".join(w))
        test_grams.update(" ".join(w[i:i + NGRAM]) for i in range(len(w) - NGRAM + 1))
    drops, info = Counter(), Counter()
    same_index = 0
    kept, gsm8k_hits = [], []
    for i, h in enumerate(hi):
        e = en[i]
        q_hi, a_hi = one_line(h["Question"]), h["Answer"]
        q_hi_nums, q_en_nums = Counter(numbers(q_hi)), Counter(numbers(e["question"]))
        same_index += q_hi_nums == q_en_nums
        # trusted answers only (review item 6): the Orca row must repeat a GSM8K train question (normalised) and the
        # derived final must equal GSM8K's gold; no derivation rule reaches 99% precision on its own (stats.json of
        # orca_en_clean: GPT-4's own solution is wrong on ~5% of the gold-labelled rows)
        g = gold.get(norm_question(e["question"]))
        if g is None:
            drops["no_gsm8k_gold_answer"] += 1
            continue
        final, why = english_final(e["answer"])
        if why:
            drops[why] += 1
            continue
        if final != g[1]:
            drops["derived_final_disagrees_with_gsm8k_gold"] += 1
            continue
        hi_nums = numbers(a_hi)
        if final not in hi_nums:
            drops["english_final_not_in_hindi_answer"] += 1
            continue
        info["qualify_english_final_in_hindi_answer"] += 1
        if DOUBT_RE.search(e["answer"][-DOUBT_TAIL:].lower()):
            drops["english_answer_calls_problem_unanswerable"] += 1
            continue
        if hi_nums[-1] != final:
            drops["english_final_not_last_number_of_hindi_answer"] += 1
            continue
        if not has_devanagari(q_hi) or not has_devanagari(a_hi):
            drops["no_devanagari"] += 1
            continue
        if STRAY_RE.search(q_hi + a_hi) or STAR_RE.search(q_hi + a_hi):
            drops["markup_or_placeholder_artefact"] += 1
            continue
        if q_hi_nums != q_en_nums:                           # equal, not just a sub-multiset: no number may be lost either
            drops["question_numbers_differ_from_english"] += 1
            continue
        if LOOP_RE.search(a_hi):
            drops["repeated_phrase_loop"] += 1
            continue
        if len(a_hi) < LEN_RATIO_MIN * len(e["answer"]):
            drops["hindi_answer_truncated"] += 1
            continue
        w = en_words(e["question"])
        if " ".join(w) in test_norm or any(" ".join(w[k:k + NGRAM]) in test_grams for k in range(len(w) - NGRAM + 1)):
            drops["gsm8k_test_exact_or_13gram"] += 1
            gsm8k_hits.append(i)
            continue
        ekind, _, _ = en_decon.check(e["question"], final)
        if ekind:
            drops[f"english_question_{ekind}"] += 1
            continue
        kind, ti, j = decon.check(q_hi, final, list(q_hi_nums.elements()))
        if kind:
            drops[kind] += 1
            continue
        why_prose = prose_math_problem(a_hi)
        if why_prose:
            drops[why_prose] += 1
            continue
        kept.append({"source": "orca_hindi", "pid": i, "gsm8k_pid": g[0], "question": q_hi, "final": final,
                     "variants": {"main": body_lines(a_hi)}})
    info["kept_before_cap"] = len(kept)
    rng.shuffle(kept)
    if len(kept) > cap:
        drops["over_cap"] = len(kept) - cap
        kept = kept[:cap]
    st.update({"alignment": {"same_index_question_numbers": same_index, "rows": len(hi)},
               "kept_problems": len(kept), "cap": cap, "dropped": dict(drops), "notes": dict(info),
               "gsm8k_test_overlap_rows": gsm8k_hits})
    return kept


# ---------------- build ----------------

def pinned_revisions(raw: Path) -> dict:
    """repo -> {"revision", "licence", "url"} from raw/DOWNLOADS.json (summary.sources), {} when it is absent."""
    path = raw / "DOWNLOADS.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("summary", {}).get("sources", {})


def write_licenses(out: Path, revisions: dict):
    def rev(repo):
        r = revisions.get(repo, {})
        return r.get("revision", "unknown (DOWNLOADS.json missing)"), r.get("licence", "see card")
    rows = []
    for name, (repo, folder) in SOURCES.items():
        revision, licence = rev(repo)
        rows.append(f"| `{name}` | [{repo}](https://huggingface.co/datasets/{repo}/tree/{revision}) | `{revision}` | {licence} | `raw/{folder}/` |")
    notes = {"openai/gsm8k": "the two GSM8K translations (`gsm8k_indic`, `gsm8k_hindi`) are derived from GSM8K train "
                             "(Copyright (c) 2021 OpenAI; cite Cobbe et al. 2021, \"Training Verifiers to Solve Math Word Problems\")",
             "microsoft/orca-math-word-problems-200k": "`orca_hindi` is a translation of it and its English answers were read to "
                             "derive the final answers (solutions are model-generated; cite Mitra et al. 2024, \"Orca-Math\", arXiv:2402.14830)"}
    up = "\n".join(f"- **{repo}** (revision `{rev(repo)[0]}`, {rev(repo)[1]}): {notes[repo]}." for repo in UPSTREAM)
    ev = "\n".join(f"- {repo}: revision `{rev(repo)[0]}`, {rev(repo)[1]}" for repo in EVAL_ONLY)
    text = f"""# Licences: data/pilot_math/hindi_math

Built by `experiments/pilot_math/build_hindi_math.py` from the downloads in `data/pilot_math/raw` (`DOWNLOADS.md`,
"2026-12-14, second batch"; revisions and hashes in `DOWNLOADS.json`). The training text in this folder is derived from
the three sources below, all MIT. Redistribution of this folder or of anything derived from it must keep their MIT
notices (`raw/therajasekhar__gsm8k-indic/LICENSE` is the only one shipped as a file; the other two state MIT on their
dataset cards) and the upstream notices listed after the table.

| Source (this build) | Repository | Pinned revision | Licence | Local copy |
|---|---|---|---|---|
{chr(10).join(rows)}

Upstream notices that travel with the data:
{up}

Read only as decontamination lists, no text of theirs is included (evaluation sets, never for training):
{ev}
- therajasekhar/gsm8k-indic `data/hi/test.parquet` and bingbangboom/gsm8k-hindi `test_main`, `test_socratic`
  (the GSM8K test split in Hindi).
"""
    (out / "LICENSES.md").write_text(text, encoding="utf-8")


def load_val_pids(path: Path):
    """GSM8K train rows worked_v2 holds out as val, from its index.jsonl; None when the file is absent."""
    if not path.exists():
        return None
    pids = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") == "val":
                pids.add(int(r["pid"]))
    return pids


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw", type=Path, default=RAW, help=f"raw download root (default {RAW})")
    p.add_argument("--out", type=Path, default=OUT, help=f"output folder (default {OUT})")
    p.add_argument("--tokenizer", type=Path, default=TOK_NEW)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--val-frac", type=float, default=VAL_FRAC, help="share of problems held out as val")
    p.add_argument("--jaccard", type=float, default=JACCARD, help="near-duplicate threshold on word 5-gram Jaccard")
    p.add_argument("--sig-min-numbers", type=int, default=SIG_MIN_NUMBERS,
                   help="numbers a question needs for the (numbers, final) signature match to count")
    p.add_argument("--orca-cap", type=int, default=ORCA_CAP, help="kept Orca rows at most")
    p.add_argument("--orca-max-share", type=float, default=ORCA_MAX_SHARE,
                   help="Orca-Hindi examples at most this share of all examples (machine translation; review item 5a)")
    p.add_argument("--with-socratic", action="store_true",
                   help="also build bingbangboom's train_socratic shard (off: run-together step/sub-question lines)")
    p.add_argument("--val-pids", default=str(WORKED_V2_INDEX),
                   help="worked_v2 index.jsonl whose val problems are held out here too, or 'none' for a random 2%% (default: that file if present)")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    rng = random.Random(args.seed)
    out = args.out
    (out / "shards").mkdir(parents=True, exist_ok=True)
    revisions = pinned_revisions(args.raw)
    stats = {"seed": args.seed, "val_frac": args.val_frac, "jaccard": args.jaccard, "sig_min_numbers": args.sig_min_numbers,
             "orca_cap": args.orca_cap, "orca_max_share": args.orca_max_share, "with_socratic": args.with_socratic, "lang": LANG, "frame": dict(zip(("question", "solution", "answer"), FRAMES[LANG])),
             "sources_revisions": {repo: revisions.get(repo, {}).get("revision") for repo, _ in SOURCES.values()}}

    tok = BPE.load(args.tokenizer)
    assert tok.eos_id == EOS and tok.vocab_size == 32768, (tok.eos_id, tok.vocab_size)
    assert tok.digits, "the digit tokenizer is expected (data/multi32k_digits.json)"

    gsm8k_train = read_parquet(args.raw / "main" / "train-00000-of-00001.parquet", ["question", "answer"])
    gsm8k_soc = read_parquet(args.raw / "socratic" / "train-00000-of-00001.parquet", ["question", "answer"])
    test_questions, sig_all, gsm8k_test = load_hindi_tests(args.raw, stats)
    decon = HindiDecontaminator(test_questions, sig_all[min(3, max(1, args.sig_min_numbers))], args.jaccard, args.sig_min_numbers)
    print(f"{len(test_questions)} Hindi test questions ({stats['decontamination']['distinct_hindi_test_questions']} distinct), "
          f"{len(decon.signatures)} (numbers, final) signatures at >= {args.sig_min_numbers} numbers  ({time.time() - t0:.0f}s)", flush=True)

    # cross-lingual decontamination: a GSM8K-train row whose English question matches an English eval question (exact,
    # normalised, 5-gram Jaccard, signature; build_worked_v2.Decontaminator) is dropped from every Hindi source
    en_q, en_sigs = english_eval_questions(args.raw)
    en_decon = Decontaminator(en_q, args.jaccard, en_sigs)
    en_bad = {}
    for i, r in enumerate(gsm8k_train):
        k, _, _ = en_decon.check(r["question"], gsm8k_final(r["answer"]))
        if k:
            en_bad[i] = k
    stats["decontamination"]["english_source_rows_dropped"] = {"rows": len(en_bad), "by_kind": dict(Counter(en_bad.values())),
                                                               "english_eval_questions": len(set(en_q))}
    gold = gsm8k_gold([r for i, r in enumerate(gsm8k_train)])
    gold = {k: v for k, v in gold.items() if v[0] not in en_bad}
    print(f"english source rows matching an English eval question: {len(en_bad)} {dict(Counter(en_bad.values()))}", flush=True)

    problems = []
    problems += build_gsm8k_indic(args.raw, gsm8k_train, decon, stats, en_bad)
    s = stats["gsm8k_indic"]
    print(f"gsm8k_indic: {s['read']} rows -> {s['kept_problems']} problems; dropped {s['dropped']}; terse missing {s['terse_variant_missing']}; "
          f"{s['notes']}  ({time.time() - t0:.0f}s)", flush=True)
    problems += build_gsm8k_hindi(args.raw, gsm8k_train, gsm8k_soc, decon, stats, en_bad, args.with_socratic)
    s = stats["gsm8k_hindi"]
    print(f"gsm8k_hindi: alignment {s['alignment']}; kept rows {s['kept_rows']} (keep rate {s['keep_rate']}), {s['kept_problems']} problems; "
          f"problem drops {s['dropped_problem']}; row drops {s['dropped_rows']}  ({time.time() - t0:.0f}s)", flush=True)
    n_other = sum(1 for pr in problems for v in pr["variants"].values() if v)          # examples from the GSM8K translations
    share_cap = int(args.orca_max_share / (1 - args.orca_max_share) * n_other) if args.orca_max_share < 1 else args.orca_cap
    stats["orca_cap_effective"] = {"cap": args.orca_cap, "share_cap": share_cap, "other_examples": n_other,
                                   "applied": min(args.orca_cap, share_cap)}
    problems += build_orca_hindi(args.raw, gsm8k_test, decon, stats, rng, min(args.orca_cap, share_cap), gold, en_decon)
    s = stats["orca_hindi"]
    print(f"orca_hindi: {s['read']} rows, alignment {s['alignment']}; {s['notes']}; kept {s['kept_problems']}; dropped {s['dropped']}  "
          f"({time.time() - t0:.0f}s)", flush=True)
    # script mixing (review hand check): untranslated English words. A question with one drops the problem; a variant
    # with one drops that variant
    mix = Counter()
    kept_problems = []
    for pr in problems:
        if LATIN_WORD_RE.search(pr["question"]):
            mix[f"{pr['source']}.question"] += 1
            continue
        for v, lines in pr["variants"].items():
            if lines and any(LATIN_WORD_RE.search(l) for l in lines):
                mix[f"{pr['source']}.{v}"] += 1
                pr["variants"][v] = []
        if any(pr["variants"].values()):
            kept_problems.append(pr)
        else:
            mix[f"{pr['source']}.problem_left_without_variant"] += 1
    problems = kept_problems
    stats["dropped_untranslated_latin_words"] = dict(mix)
    print(f"untranslated Latin words: {dict(mix)}", flush=True)
    # signature hits at the other thresholds, for the record (the sources' kept questions only)
    sig_hits = {}
    for k, sigs in sig_all.items():
        c = Counter()
        for pr in problems:
            nums = tuple(sorted(numbers(pr["question"])))
            if len(nums) >= k and (nums, pr["final"]) in sigs:
                c[pr["source"]] += 1
        sig_hits[str(k)] = dict(c)
    stats["decontamination"]["signature_hits_among_kept_by_min_numbers"] = sig_hits
    stats["decontamination"]["drops"] = {src: {k: v for k, v in (stats[src].get("dropped") or stats[src].get("dropped_problem") or {}).items()
                                               if k in ("exact", "normalised", "near_duplicate", "signature", "gsm8k_test_exact_or_13gram")}
                                         for src in SOURCES}

    # --- split by problem ---
    val_pids = None if args.val_pids.lower() == "none" else load_val_pids(Path(args.val_pids))
    gsm8k_pids = sorted({pr["pid"] for pr in problems if pr["source"] != "orca_hindi"})
    if val_pids is None:
        order = gsm8k_pids[:]
        rng.shuffle(order)
        val_pids = set(order[:round(args.val_frac * len(order))])
        stats["val_pids_from"] = "random"
    else:
        stats["val_pids_from"] = str(Path(args.val_pids))
    orca_pids = [pr["pid"] for pr in problems if pr["source"] == "orca_hindi"]
    # every kept Orca row repeats a GSM8K train problem: it follows that problem's split, so no GSM8K problem is in
    # one corpus's val and another's train
    val_orca = {pr["pid"] for pr in problems if pr["source"] == "orca_hindi" and pr["gsm8k_pid"] in val_pids}
    examples = {"train": [], "val": []}
    for pr in problems:
        is_val = pr["pid"] in val_orca if pr["source"] == "orca_hindi" else pr["pid"] in val_pids
        split = "val" if is_val else "train"
        for variant, lines in pr["variants"].items():
            if lines:
                ex = {"source": pr["source"], "variant": variant, "pid": pr["pid"],
                      "text": make_text(LANG, pr["question"], lines, pr["final"])}
                if "flags" in pr:
                    ex["flags"] = pr["flags"]
                examples[split].append(ex)
    # the general-text filters, through the math-QA route only (clean_mix.filter_doc("hindi_math_qa", ...): adult and
    # chrome, never the film / entertainment rules, which drop word problems about films, songs and matches)
    from clean_mix import filter_doc
    qa_drops = Counter()
    for split in examples:
        kept_ex = []
        for ex in examples[split]:
            ok, why = filter_doc("hindi_math_qa", ex["text"])
            if ok:
                kept_ex.append(ex)
            else:
                qa_drops[why] += 1
        examples[split] = kept_ex
    stats["clean_mix_hindi_math_qa_drops"] = dict(qa_drops)
    for split in examples:
        rng.shuffle(examples[split])
    n_val_gsm8k = len({pr["pid"] for pr in problems if pr["source"] != "orca_hindi" and pr["pid"] in val_pids})
    stats["problems"] = {"kept": len(problems), "gsm8k_problems_distinct": len(gsm8k_pids), "gsm8k_val_problems": n_val_gsm8k,
                         "orca_problems": len(orca_pids), "orca_val_problems": len(val_orca)}
    print(f"{len(examples['train'])} train / {len(examples['val'])} val examples; val problems: {n_val_gsm8k} GSM8K "
          f"({stats['val_pids_from']}) + {len(val_orca)} Orca  ({time.time() - t0:.0f}s)", flush=True)

    # --- encode, verify each example, write ---
    groups, group_texts, n_bytes, index_lines, index_texts = {}, defaultdict(list), Counter(), [], []
    for split, exs in examples.items():
        pos = 1                                   # after the leading EOS
        for ex in exs:
            ids = tok.encode(ex["text"])
            ids.append(EOS)
            arr = np.asarray(ids, dtype=np.uint16)
            assert int(arr.max()) < 32768 and arr[-1] == EOS and EOS not in ids[:-1]
            assert tok.decode(ids[:-1]) == ex["text"], "round trip"
            assert ANSWER_LINE_RE.match(ex["text"].rsplit("\n", 1)[-1]), ex["text"][-80:]
            ex["ids"] = arr
            key = (split, ex["source"], ex["variant"])
            groups.setdefault(key, []).append(arr)
            group_texts[key].append(ex["text"])
            n_bytes[split] += len(ex["text"].encode("utf-8"))
            row = {"split": split, "start": pos, "n": len(arr), "source": ex["source"], "variant": ex["variant"],
                   "pid": ex["pid"], "lang": LANG}
            if "flags" in ex:
                row["flags"] = ex["flags"]            # therajasekhar's quality_flags, for filtering without a rebuild
            index_lines.append(json.dumps(row, ensure_ascii=False))
            index_texts.append(ex["text"])
            pos += len(arr)
    n_examples = sum(len(e) for e in examples.values())
    print(f"encoded and checked {n_examples} examples: every one decodes back to its text and ends "
          f"'{FRAMES[LANG][2]}: N' + EOS {EOS}  ({time.time() - t0:.0f}s)", flush=True)

    streams, sources, shards = {}, {}, []
    for split, exs in examples.items():
        arr = np.concatenate([np.asarray([EOS], np.uint16)] + [e["ids"] for e in exs]) if exs else np.asarray([EOS], np.uint16)
        arr.tofile(out / f"{split}.u16")
        streams[split] = arr
    for (split, source, variant), arrays in sorted(groups.items()):
        path = out / "shards" / f"{split}.{source}.{variant}.u16"
        np.concatenate(arrays).tofile(path)
        n_tok = int(sum(len(a) for a in arrays))
        shards.append({"path": f"shards/{path.name}", "split": split, "source": source, "variant": variant, "lang": LANG,
                       "examples": len(arrays), "tokens": n_tok, "mean_tokens": round(n_tok / len(arrays), 1)})
        src = sources.setdefault(f"{source}.{variant}", {"source": source, "variant": variant, "lang": LANG,
                                                          "repo": SOURCES[source][0]})
        src[f"{split}_tokens"], src[f"{split}_examples"] = n_tok, len(arrays)
    (out / "index.jsonl").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    train, val = streams["train"], streams["val"]
    bpt = (n_bytes["train"] + n_bytes["val"]) / (len(train) + len(val))
    meta = {"format": "uint16", "vocab_size": 32768, "eos_id": EOS, "tokenizer": "data/multi32k_digits.json",
            "train": "train.u16", "val": "val.u16", "train_tokens": int(len(train)), "val_tokens": int(len(val)),
            "bytes_per_token": round(bpt, 3), "lang": LANG, "frame": stats["frame"], "sources": sources, "shards": shards,
            "seed": args.seed, "val_frac": args.val_frac, "val_pids_from": stats["val_pids_from"],
            "index": "index.jsonl", "built_by": "experiments/pilot_math/build_hindi_math.py",
            "downloads": {repo: f"{revisions.get(repo, {}).get('revision')} ({revisions.get(repo, {}).get('licence')})"
                          for repo, _ in SOURCES.values()},
            "licenses": "LICENSES.md"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    write_licenses(out, revisions)

    # --- verify what was written, the way train.py reads it ---
    verification = {}
    for split, exs in examples.items():
        mm = np.memmap(out / f"{split}.u16", dtype=np.uint16, mode="r")
        assert len(mm) == len(streams[split]) == 1 + sum(len(e["ids"]) for e in exs)
        assert int((mm == EOS).sum()) == len(exs) + 1, "one EOS per example plus the leading one"
        assert mm[0] == EOS and mm[-1] == EOS
        verification[f"{split}_eos_count_ok"] = True
    index = [json.loads(l) for l in index_lines]
    mms = {split: np.memmap(out / f"{split}.u16", dtype=np.uint16, mode="r") for split in examples}
    for r, text in zip(index, index_texts):           # every example, re-read from the written files
        ids = mms[r["split"]][r["start"]:r["start"] + r["n"]]
        assert ids[-1] == EOS and tok.decode(ids[:-1].tolist()) == text
        assert ANSWER_LINE_RE.match(text.rsplit("\n", 1)[-1])
    verification["written_examples_reverified"] = len(index)
    shard_checks = []
    for key in rng.sample(sorted(groups), min(3, len(groups))):
        split, source, variant = key
        mm = np.memmap(out / "shards" / f"{split}.{source}.{variant}.u16", dtype=np.uint16, mode="r")
        head = mm[:200].tolist()
        got = b"".join(tok.vocab.get(i, b"") for i in head)             # EOS decodes to nothing, as in BPE.decode
        want = "".join(group_texts[key]).encode("utf-8")
        ok = want.startswith(got) and len(got) > 0
        shard_checks.append({"shard": f"{split}.{source}.{variant}", "tokens_decoded": len(head), "prefix_match": ok,
                             "decoded_head": tok.decode_complete(head)[:120]})
        assert ok, f"shard {split}.{source}.{variant}: decoded head is not a prefix of its text"
    verification["shard_head_checks"] = shard_checks
    verification["examples_round_trip_ok"] = n_examples
    verification["every_example_ends_answer_line_then_eos"] = True

    # --- samples: two per source, decoded back from train.u16 through index.jsonl ---
    by_group = defaultdict(list)
    for r in index:
        if r["split"] == "train":
            by_group[(r["source"], r["variant"])].append(r)
    picks = []
    for source in SOURCES:
        keys = sorted(k for k in by_group if k[0] == source)
        for n in range(2):
            if keys:
                picks.append(rng.choice(by_group[keys[n % len(keys)]]))
    lines = [f"# {len(picks)} examples decoded from {out / 'train.u16'} via index.jsonl, two per source; "
             f"[EOS {EOS}] marks the end-of-text token that closes every example.\n"]
    for r in picks:
        ids = train[r["start"]:r["start"] + r["n"]]
        assert ids[-1] == EOS
        lines.append(f"## source={r['source']} variant={r['variant']} pid={r['pid']} tokens={r['n']} offset={r['start']}\n"
                     f"{tok.decode(ids[:-1].tolist())}\n[EOS {EOS}]\n")
    (out / "samples.txt").write_text("\n".join(lines), encoding="utf-8")

    all_n = [r["n"] for r in index]
    stats.update({
        "examples": {"train": len(examples["train"]), "val": len(examples["val"]),
                     "by_group": {k: {"train": sources[k].get("train_examples", 0), "val": sources[k].get("val_examples", 0)} for k in sources}},
        "tokens": {"train": int(len(train)), "val": int(len(val)),
                   "by_group": {k: {"train": sources[k].get("train_tokens", 0), "val": sources[k].get("val_tokens", 0)} for k in sources}},
        "mean_tokens_per_example": round(sum(all_n) / len(all_n), 1),
        "mean_tokens_by_group": {f"{s['split']}.{s['source']}.{s['variant']}": s["mean_tokens"] for s in shards},
        "max_tokens_per_example": max(all_n), "bytes_per_token": round(bpt, 3),
        "verification": verification, "seconds": round(time.time() - t0, 1)})
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train) / 1e6:.2f}M, val {len(val) / 1e6:.2f}M tokens, {bpt:.3f} bytes/token, "
          f"mean {stats['mean_tokens_per_example']} tokens/example -> {out}  ({time.time() - t0:.0f}s)")
    for s in shards:
        print(f"  {s['path']:44s} {s['examples']:6d} examples {s['tokens'] / 1e6:6.2f}M tokens  mean {s['mean_tokens']}")
    for c in shard_checks:
        print(f"  shard head check {c['shard']}: prefix match {c['prefix_match']}")


if __name__ == "__main__":
    main()
