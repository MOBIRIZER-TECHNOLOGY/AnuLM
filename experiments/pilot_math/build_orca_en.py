"""English worked solutions from Orca-Math-200k for the 1B math recipe, in build_worked_v2's frame: every
example is "Question: ... / Solution: / one sentence per line / Answer: N" + EOS, so the model learns to
state a final answer and stop. Builds data/pilot_math/orca_en/.

    python -I experiments/pilot_math/build_orca_en.py
    python -I experiments/pilot_math/build_orca_en.py --cap 80000 --seed 2026 --val-frac 0.02
    python -I experiments/pilot_math/build_orca_en.py --keep-duplicates            # no within-set dedupe
    python -I experiments/pilot_math/build_orca_en.py --prefer-new-number          # see "final answer" below

Source: microsoft/orca-math-word-problems-200k @29255d17 (MIT; GPT-4-Turbo solutions, no "####" marker),
data/pilot_math/raw/microsoft__orca-math-word-problems-200k/data/train-00000-of-00001.parquet (raw/DOWNLOADS.md,
"2026-12-14, second batch"). The parquet is a download: it is read with pyarrow only.

Per row:
  final answer  `\\boxed{...}` when the solution has one (13 rows); else the last number of the solution's last
                sentence: "$", "," and "%" stripped, the sentence's full stop not taken, decimals and negatives
                kept, a plain fraction "3/4" kept as written. Rows whose last sentence has no number (qualitative
                answers, "Taehyung is the youngest") are dropped. Two cases the data forced: a last number that
                is half of a ratio or a clock time ("the ratio is 2:1", "at 2:30") would give a wrong answer and
                is dropped (ratio_or_time_answer), and a fraction preceded by a whole number ("1 3/10") is a mixed
                number, dropped rather than mis-read as "3/10" (mixed_number_answer). A decimal with more than
                --max-decimals (6) places is float noise ("0.08333333333333337 tons"), dropped (float_noise_answer).
                Scored against the GSM8K "#### N" gold on the ~8.7k Orca rows that repeat a GSM8K train question
                word for word (stats.json, answer_rule.accuracy_on_gsm8k_train_exact_questions): the last number is
                right about 85% of the time, and most misses are a given restated after the result ("it takes 12
                days, working 5 hours a day"). --prefer-new-number takes the last number that is not one of the
                question's numbers instead (about 93% on the same rows); on by default since the review (--no-prefer-new-number).
  body          the GPT-4 solution, paragraphs in order, each sentence or line on its own line; markdown ** and
                ``` fences removed; LaTeX unwrapped (\\( \\) \\[ \\] $$ and $x$ delimiters, \\text{}, \\boxed{},
                \\left/\\right dropped; \\frac{a}{b} -> a/b, \\sqrt{x} -> sqrt(x), \\times/\\cdot -> *, \\div -> /,
                and the native x-sign/division-sign/minus-sign folded to * / -). Rows that still hold a LaTeX
                command after that (\\begin{cases} and the like) are dropped (latex_residue), as are rows whose
                Solution block exceeds --max-solution-chars (1,200) characters (solution_too_long).
  duplicates    Orca-Math repeats questions (26k rows share a normalised question with another row). One row per
                normalised question is kept (the first); when the copies' derived finals disagree, GPT-4
                contradicted itself and every copy is dropped (duplicate_disagreeing_final). --keep-duplicates
                turns both off.
  decontamination  against GSM8K test (raw/main/test) and the 144-item reasoning set (experiments/reasoning/
                reasoning_set.jsonl, field "q"): exact question, normalised question (case, punctuation and
                whitespace folded) and any shared word 13-gram; matches are dropped and counted per source.
                Against GSM8K train (raw/main/train) the same three checks are only counted, and every kept
                example carries gsm8k_train_overlap in index.jsonl and sits in its own shard, so a mix that also
                holds GSM8K train can drop them; this build keeps them.
Then the kept rows are capped at --cap (80,000, seed 2026) and 2% of them held out by row as val.

Output, data/pilot_math/orca_en/, in the layout train.py's load_memmap reads (meta "train", "val", "vocab_size",
"tokenizer", "bytes_per_token"):
  train.u16, val.u16    uint16 ids, a leading EOS then shuffled examples, each ending in EOS
  meta.json             as worked_v2 writes it, plus "shards"
  shards/<split>.en_orca.u16, shards/<split>.en_orca_gsm8ktrain.u16   the examples by GSM8K-train flag
  index.jsonl           the sidecar ids file: one line per example with split, token offset, length, the Orca row,
                        the derived final, gsm8k_train_overlap and the kind of train match
  stats.json            counts, drops by reason, the answer-rule distribution and 10 review rows, decontamination
                        counts, tokens, verification
  samples.txt           six examples decoded back from train.u16
  LICENSES.md           the source, its MIT licence and the pinned revision
Verification: every example decodes back to its text and ends with the answer line + EOS; EOS counts in the
streams; a full decode of up to three shards against their texts.

CPU only, one process, below-normal priority (a training run shares the machine).
Review 2026-12-15 (experiments/pilot_math/REVIEW.md item 6), what this build does on top of the above. Output goes to
data/pilot_math/orca_en_clean/ (data/pilot_math/orca_en/ is the first build, left as it was):
  * trusted answers only: a row is kept when its question is a GSM8K train question (normalised) and its derived final
    (--prefer-new-number, now the default) equals GSM8K's gold. trust_measurement scores the text-only rules on those
    gold-labelled rows (last number 85%, prefer-new-number 93%, consensus 95%); a rule may label rows without gold only
    at >= TRUST_PRECISION (0.99), and none does, so every other row is dropped (untrusted_no_gsm8k_gold);
  * decontamination also against every English eval question (build_worked_v2.english_eval_questions: 5-gram Jaccard,
    13-gram, numbers+answer signature on top of exact and normalised);
  * an answer whose tail doubts the question ("it was a typo") or whose prose holds a wrong "a op b = c" is dropped;
  * the answer line is canonical ("630.00" -> "630");
  * val is the rows whose GSM8K problem worked_v2_clean holds out (--val-pids), so the three sets share one split.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(HERE))
from build_worked_v2 import (EOS, JACCARD, RAW, TOK_NEW, Decontaminator, clean, english_eval_questions, fmt_number,  # noqa: E402
                             gsm8k_gold, make_text, norm_question, one_line, prose_arithmetic_wrong, read_rows)
from build_hindi_math import DOUBT_RE, DOUBT_TAIL  # noqa: E402  (GPT-4 calling the question inconsistent)
from anulm.bpe import BPE  # noqa: E402

OUT = ROOT / "data" / "pilot_math" / "orca_en_clean"     # the reviewed build; data/pilot_math/orca_en is the first one
WORKED_V2_INDEX = ROOT / "data" / "pilot_math" / "worked_v2_clean" / "index.jsonl"
TRUST_PRECISION = 0.99        # a derivation rule may label rows without a GSM8K gold answer only at this measured precision
ORCA_DIR = "microsoft__orca-math-word-problems-200k"
ORCA = RAW / ORCA_DIR / "data" / "train-00000-of-00001.parquet"
ORCA_REPO = "microsoft/orca-math-word-problems-200k"
DOWNLOADS = RAW / "DOWNLOADS.json"
REASONING = ROOT / "experiments" / "reasoning" / "reasoning_set.jsonl"
SEED = 2026
VAL_FRAC = 0.02
CAP = 80_000
MAX_SOLUTION_CHARS = 1200
NGRAM = 13
LANG = "en"
# worked_v2's ANSWER_LINE_RE allows -?\d+(\.\d+)?; this build also allows a plain fraction, as the rule keeps "3/4".
ANSWER_RE = re.compile(r"^Answer: -?\d+(?:\.\d+)?(?:/\d+)?$")

DROP_REASONS = ("gsm8k_test_exact", "gsm8k_test_normalised", "gsm8k_test_13gram",
                "eval_near_duplicate", "eval_signature", "eval_exact", "eval_normalised",
                "untrusted_no_gsm8k_gold", "derived_final_disagrees_with_gsm8k_gold", "answer_doubts_question", "wrong_prose_arithmetic",
                "reasoning_set_exact", "reasoning_set_normalised", "reasoning_set_13gram",
                "no_final_answer", "ratio_or_time_answer", "mixed_number_answer", "float_noise_answer",
                "empty_solution", "latex_residue", "solution_too_long",
                "duplicate_disagreeing_final", "duplicate_question")
MAX_DECIMALS = 6


def below_normal_priority():
    """Other jobs (a GPU training run) share this PC; this build is CPU-bound and can wait."""
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


# ---------------- markup: LaTeX and markdown to plain text ----------------

BRACE = r"\{([^{}]*)\}"
MATH_FOLD = str.maketrans({"−": "-", "×": "*", "÷": "/", "\xa0": " "})     # the native signs, to the ASCII operators
SIMPLE_CMDS = {
    r"\times": " * ", r"\cdot": " * ", r"\ast": " * ", r"\div": " / ", r"\approx": " ≈ ", r"\pi": "π",
    r"\leq": " <= ", r"\le": " <= ", r"\geq": " >= ", r"\ge": " >= ", r"\neq": " != ", r"\ne": " != ",
    r"\pm": " ± ", r"\equiv": " ≡ ", r"\ldots": "...", r"\dots": "...", r"\cdots": "...", r"\rightarrow": " -> ",
    r"\to": " -> ", r"\Rightarrow": " => ", r"\infty": "∞", r"\left": "", r"\right": "", r"\quad": " ",
    r"\qquad": " ", r"\,": " ", r"\;": " ", r"\!": "", r"\ ": " ", r"\%": "%", r"\$": "$", r"\&": "&", r"\#": "#",
    r"\_": "_", r"\{": "{", r"\}": "}", r"\mod": " mod ", r"\pmod": " mod ", r"\bmod": " mod ", r"\ln": "ln",
    r"\log": "log", r"\sin": "sin", r"\cos": "cos", r"\tan": "tan", r"\exp": "exp", r"\circ": "°", r"\degree": "°",
    r"\Delta": "Δ", r"\theta": "θ", r"\alpha": "α", r"\beta": "β", r"\mu": "μ", r"\sigma": "σ", r"\lambda": "λ",
    r"\rho": "ρ", r"\gamma": "γ", r"\delta": "δ", r"\omega": "ω", r"\phi": "φ", r"\lfloor": "floor(",
    r"\rfloor": ")", r"\lceil": "ceil(", r"\rceil": ")", r"\cup": " ∪ ", r"\cap": " ∩ ", r"\in": " ∈ ",
    r"\sum": "Σ", r"\prod": "Π", r"\int": "∫", r"\angle": "∠", r"\triangle": "△", r"\perp": " ⊥ ",
    r"\parallel": " ∥ ", r"\sim": " ~ ", r"\mathrm": "", r"\mathbf": "", r"\textbf": "", r"\textit": "",
    r"\mathit": "", r"\displaystyle": "", r"\text": "", r"\boxed": "", r"\emph": "", r"\mbox": "", r"\hline": "",
    r"\\": " ",
}
SIMPLE_RE = re.compile(r"\\(?:[a-zA-Z]+|[,;!% $&#_{}\\])")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")
BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
FENCE_RE = re.compile(r"^[ \t]*```.*$", re.M)
# $x$, $P + 0.2P = 1.2P$: inline math, dropped. Currency starts with a digit and never matches; "$x. Then ... $5"
# does not either, because a span may not cross a sentence end or run past 80 characters.
INLINE_DOLLAR_RE = re.compile(r"\$([A-Za-z(\\](?:(?!\. )[^$\n]){0,79}?)\$")


def _operand(s: str) -> str:
    """A \\frac operand: a single token stays bare, anything compound is parenthesised."""
    s = s.strip()
    if re.fullmatch(r"-?[\w,]+(?:\.\w+)?%?|\([^()]*\)", s):
        return s
    return f"({s})"


def delatex(s: str) -> str:
    """Plain text from GPT-4's LaTeX- and markdown-flavoured prose. Math delimiters go, \\frac{a}{b} -> a/b,
    \\sqrt{x} -> sqrt(x), \\sqrt[n]{x} -> (x)^(1/n), \\binom{n}{k} -> C(n, k), ^{ab} -> ^(ab), \\text{...},
    \\boxed{...}, \\left, \\right unwrapped, operators to ASCII; ** and ``` fences removed."""
    s = re.sub(r"\\[()\[\]]", "", s)                               # \( \) \[ \]
    s = s.replace("$$", "")
    s = INLINE_DOLLAR_RE.sub(r"\1", s)
    for _ in range(6):                                              # nested constructs, innermost first
        t = re.sub(r"\\[dt]?frac" + BRACE + BRACE, lambda m: f"{_operand(m.group(1))}/{_operand(m.group(2))}", s)
        t = re.sub(r"\\sqrt\[([^\]]*)\]" + BRACE, lambda m: f"({m.group(2)})^(1/{m.group(1)})", t)
        t = re.sub(r"\\sqrt" + BRACE, lambda m: f"sqrt({m.group(1)})", t)
        t = re.sub(r"\\binom" + BRACE + BRACE, lambda m: f"C({m.group(1)}, {m.group(2)})", t)
        t = re.sub(r"\\overline" + BRACE, lambda m: m.group(1), t)
        t = re.sub(r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|boxed|mbox|emph)" + BRACE, lambda m: m.group(1), t)
        t = re.sub(r"([\^_])" + BRACE,
                   lambda m: m.group(1) + (m.group(2) if re.fullmatch(r"-?\w+", m.group(2)) else f"({m.group(2)})"), t)
        if t == s:
            break
        s = t
    s = SIMPLE_RE.sub(lambda m: SIMPLE_CMDS.get(m.group(0), m.group(0)), s)
    s = s.replace("**", "")
    s = FENCE_RE.sub("", s)
    return s.translate(MATH_FOLD)


# ---------------- sentences ----------------

# Abbreviations that do not end a sentence when a number or "$" follows ("Rs. 400" occurs 81k times, "No. 5",
# "approx. 5.3"); titles never do ("Mr. Sanchez"). A part starting with a lowercase letter continues the sentence
# too ("sq. cm", "e.g. red ones"): GPT-4's prose capitalises sentence starts.
ABBREVIATIONS = {"e.g.", "i.e.", "vs.", "approx.", "rs.", "re.", "no.", "sq.", "cu.", "lb.", "lbs.", "oz.", "ft.",
                 "hr.", "hrs.", "min.", "mins.", "mr.", "mrs.", "ms.", "dr."}
TITLES = {"mr.", "mrs.", "ms.", "dr."}
LIST_MARKER_RE = re.compile(r"\(?(?:\d+|[a-zA-Z]|[ivxIVX]+)[.)]")
# ". " or "? " ends a sentence; "! " too unless it is a factorial ("4! permutations", "(n-1)! ways")
SPLIT_RE = re.compile(r"(?<=[.?])\s+|(?<=[^\d)\s]!)\s+")


def split_sentences(line: str) -> list[str]:
    """Sentences of one line; a list marker ("1."), an abbreviation before a number, a title, or a lowercase
    continuation does not end a sentence."""
    out = []
    for part in SPLIT_RE.split(line):
        if out:
            last = out[-1].rsplit(" ", 1)[-1].lower()
            if (LIST_MARKER_RE.fullmatch(out[-1]) or part[:1].islower() or last in TITLES
                    or (last in ABBREVIATIONS and (part[:1].isdigit() or part[:1] in "$(."))):
                out[-1] = out[-1] + " " + part
                continue
        out.append(part)
    return out


def tidy(s: str) -> str:
    """Spaces the dropped delimiters left behind: "t ." -> "t.", "( t + 1 )" -> "(t + 1)"."""
    s = re.sub(r"\s+([.,;?!])", r"\1", s)
    s = re.sub(r"(?<=[A-Za-z])\s+:(?=\s|$)", ":", s)               # "solve for t :" but not a ratio "3 : 2"
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    return s


def solution_lines(answer: str) -> list[str]:
    """The Solution block: the solution's non-empty lines in order, each split into sentences, one per line."""
    text = delatex(clean(answer))
    lines = []
    for raw in text.split("\n"):
        line = " ".join(raw.split())
        if not line:
            continue
        for s in split_sentences(line):
            s = tidy(s).strip()
            if s:
                lines.append(s)
    return lines


# ---------------- the final answer ----------------

# A number: not a digit glued to a letter or digit before it ("H2CO3", "x2", "CaCO3" are formulas and variables).
NUM_RE = re.compile(r"(?<![A-Za-z\d])(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|\.\d+)")
NEG_RE = re.compile(r"(?:^|[\s(\[=$])-\s?\$?$")
ORDINAL_RE = re.compile(r"(?:st|nd|rd|th)\b")
WHO_WHICH_RE = re.compile(r"(?:^|[.?!]\s+)(?:who|whose|which|whom)\b", re.I)


def pick_number(sentence: str, avoid: set | None = None, max_decimals: int = 6):
    """(final, features) from the last number of `sentence`, or (None, reason). final: commas, "$" and "%"
    stripped, decimals/negatives kept, a plain fraction kept as written. With `avoid` (the question's numbers,
    --prefer-new-number) the last number NOT among them is taken when there is one: a last sentence often
    restates a given after the result ("it takes 12 days, working 5 hours a day"). features: dict for the
    distribution."""
    s = sentence.translate(MATH_FOLD)
    ms = list(NUM_RE.finditer(s))
    if not ms:
        return None, "no_final_answer"
    m = ms[-1]
    if avoid:
        fresh = [x for x in ms if canonical(x.group(0).replace(",", "")) not in avoid]
        if fresh:
            m = fresh[-1]
    tok, pre, post = m.group(0), s[:m.start()], s[m.end():]
    if re.match(r"\s?:\s?\d", post) or re.search(r"\d\s?:\s?$", pre):
        return None, "ratio_or_time_answer"                        # "the ratio is 2:1", "at 2:30"
    if "/" in tok and re.search(r"\d\s+$", pre):
        return None, "mixed_number_answer"                         # "1 3/10"
    final = tok.replace(",", "")
    if final.startswith("."):
        final = "0" + final
    if "/" in final and int(final.split("/")[1]) == 0:
        return None, "no_final_answer"
    if "." in final and len(final.split(".")[1]) > max_decimals:
        return None, "float_noise_answer"                           # "0.08333333333333337 tons"
    neg = bool(NEG_RE.search(pre))
    if neg:
        final = "-" + final
    kind = "fraction" if "/" in final else "decimal" if "." in final else "integer"
    feats = {"kind": kind, "negative": neg, "leading_dot": tok.startswith("."),
             "percent": bool(re.match(r"\s?(?:%|percent\b)", post)),
             "dollar": pre.rstrip().endswith("$") or pre.endswith("-$") or pre.endswith("$-"),
             "ordinal": bool(ORDINAL_RE.match(post)),
             "ends_sentence": bool(re.fullmatch(r"[.!?)\]\"']*", post.strip()))}
    return final, feats


def derive_final(raw_answer: str, lines: list[str], avoid: set | None = None, max_decimals: int = 6):
    """(final, features, source) or (None, reason, source); source is "boxed" or "last_sentence"."""
    boxed = BOXED_RE.findall(raw_answer)
    if boxed:
        final, info = pick_number(delatex(boxed[-1]), None, max_decimals)
        return final, info, "boxed"
    if not lines:
        return None, "empty_solution", "last_sentence"
    final, info = pick_number(lines[-1], avoid, max_decimals)
    return final, info, "last_sentence"


def canonical(final: str):
    """A key under which "4", "4.0" and "8/2" agree, for the duplicate check and the question's numbers."""
    try:
        return Fraction(final)
    except (ValueError, ZeroDivisionError):
        return final


def question_numbers(q: str) -> set:
    return {canonical(t.replace(",", "")) for t in NUM_RE.findall(q.translate(MATH_FOLD))}


def rule_accuracy(rows, train_rows, max_decimals: int) -> dict:
    """The answer rule scored against GSM8K train: Orca repeats thousands of GSM8K train questions word for word,
    and those carry a "#### N" gold final. Both readings of the last sentence are scored, so the reviewer can see
    what --prefer-new-number buys."""
    gold = {}
    for r in train_rows:
        _, sep, fin = r["answer"].rpartition("####")
        if sep:
            gold[one_line(r["question"])] = canonical(fin.strip().replace(",", ""))
    out = {"orca_rows_with_exact_gsm8k_train_question": 0, "rows_with_a_derived_final": 0,
           "last_number_correct": 0, "prefer_new_number_correct": 0,
           "wrong_but_gold_elsewhere_in_last_sentence": 0, "prefer_new_number_wrong_but_gold_in_last_sentence": 0,
           "examples_wrong_under_last_number": []}
    for r in rows:
        g = gold.get(one_line(r["question"]))
        if g is None:
            continue
        out["orca_rows_with_exact_gsm8k_train_question"] += 1
        lines = solution_lines(r["answer"])
        final, _, _ = derive_final(r["answer"], lines, None, max_decimals)
        if final is None:
            continue
        out["rows_with_a_derived_final"] += 1
        in_sentence = {canonical(t.replace(",", "")) for t in NUM_RE.findall(lines[-1].translate(MATH_FOLD))}
        if canonical(final) == g:
            out["last_number_correct"] += 1
        else:
            if g in in_sentence:
                out["wrong_but_gold_elsewhere_in_last_sentence"] += 1
            if len(out["examples_wrong_under_last_number"]) < 12:
                out["examples_wrong_under_last_number"].append({"gold": str(g), "derived": final, "last_sentence": lines[-1][:200]})
        alt, _, _ = derive_final(r["answer"], lines, question_numbers(r["question"]), max_decimals)
        if alt is not None and canonical(alt) == g:
            out["prefer_new_number_correct"] += 1
        elif g in in_sentence:
            out["prefer_new_number_wrong_but_gold_in_last_sentence"] += 1
    n = out["rows_with_a_derived_final"]
    if n:
        out["last_number_accuracy"] = round(out["last_number_correct"] / n, 4)
        out["prefer_new_number_accuracy"] = round(out["prefer_new_number_correct"] / n, 4)
    out["note"] = ("the gold is GSM8K's own final; a miss is the rule reading the wrong number or GPT-4 solving it "
                   "differently, so this is a lower bound on the rule's accuracy")
    return out


# ---------------- decontamination ----------------

def ngrams(norm: str, n: int = NGRAM) -> set[str]:
    """Word n-grams of a normalised question; a question shorter than n words is one gram (itself)."""
    w = norm.split()
    if len(w) <= n:
        return {norm}
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


class QuestionIndex:
    """Exact (whitespace-collapsed), normalised and shared word 13-gram lookup against a question list."""

    def __init__(self, questions, n: int = NGRAM):
        self.n = n
        self.exact = {one_line(q) for q in questions}
        self.norm = {}
        self.grams = {}
        for q in questions:
            nq = norm_question(q)
            self.norm.setdefault(nq, one_line(q))
            for g in ngrams(nq, n):
                self.grams.setdefault(g, one_line(q))

    def check(self, q: str):
        """("exact" | "normalised" | "13gram", matched question) or (None, None)."""
        ql = one_line(q)
        if ql in self.exact:
            return "exact", ql
        nq = norm_question(q)
        if nq in self.norm:
            return "normalised", self.norm[nq]
        for g in ngrams(nq, self.n):
            hit = self.grams.get(g)
            if hit is not None:
                return f"{self.n}gram", hit
        return None, None


# ---------------- build ----------------

def read_orca(path: Path):
    import pyarrow.parquet as pq                 # a download: pyarrow only, no pickles
    return pq.read_table(path, columns=["question", "answer"]).to_pylist()


def read_reasoning(path: Path) -> list[str]:
    return [json.loads(l)["q"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def source_record(downloads: Path) -> dict:
    """Revision, licence and file hash of the Orca parquet, from raw/DOWNLOADS.json."""
    d = json.loads(downloads.read_text(encoding="utf-8"))
    src = d["summary"]["sources"][ORCA_REPO]
    files = [f for f in d["files"] if f["repo"] == ORCA_REPO and f["path"].endswith(".parquet")]
    return {"repo": ORCA_REPO, "revision": src["revision"], "licence": src["licence"], "url": src["url"],
            "download_date": src.get("download_date"),
            "file": files[0]["local_path"] if files else None, "sha256": files[0]["sha256"] if files else None,
            "size": files[0]["size"] if files else None}


def consensus_final(raw_answer: str, lines: list[str], qnums: set, max_decimals: int = MAX_DECIMALS):
    """The strictest text-only answer rule measured (REVIEW.md item 6): the last number of the last sentence, the
    last number that is not a given, and a "= F" result in the body all agree on F. Returns F or None."""
    last, _, _ = derive_final(raw_answer, lines, None, max_decimals)
    new, _, _ = derive_final(raw_answer, lines, qnums, max_decimals)
    if last is None or new is None or canonical(last) != canonical(new):
        return None
    c = canonical(new)
    body = "\n".join(lines)
    if not any(canonical(m.replace(",", "")) == c for m in re.findall(r"=\s*\$?\s*(-?[\d,]*\.?\d+(?:/\d+)?)", body)):
        return None
    return new


def trust_measurement(rows, gold: dict, max_decimals: int) -> dict:
    """Precision of the text-only answer rules on the Orca rows that carry a GSM8K gold final (their question is a
    GSM8K train question, normalised). A rule may label rows without gold only if its precision >= TRUST_PRECISION."""
    n = c_last = c_new = n_cons = c_cons = 0
    for r in rows:
        g = gold.get(norm_question(r["question"]))
        if g is None:
            continue
        lines = solution_lines(r["answer"])
        qn = question_numbers(r["question"])
        new, _, _ = derive_final(r["answer"], lines, qn, max_decimals)
        if new is None:
            continue
        n += 1
        gc = canonical(g[1])
        c_new += canonical(new) == gc
        last, _, _ = derive_final(r["answer"], lines, None, max_decimals)
        c_last += last is not None and canonical(last) == gc
        cons = consensus_final(r["answer"], lines, qn, max_decimals)
        if cons is not None:
            n_cons += 1
            c_cons += canonical(cons) == gc
    rules = {"last_number": {"labelled": n, "precision": round(c_last / max(n, 1), 4)},
             "prefer_new_number": {"labelled": n, "precision": round(c_new / max(n, 1), 4)},
             "consensus (last == prefer-new, '= F' in the body)": {"labelled": n_cons, "precision": round(c_cons / max(n_cons, 1), 4)}}
    best = max(rules.items(), key=lambda kv: kv[1]["precision"])
    return {"gold_labelled_rows": n, "rules": rules, "threshold": TRUST_PRECISION,
            "rule_trusted_for_rows_without_gold": best[0] if best[1]["precision"] >= TRUST_PRECISION else None,
            "note": "a miss is GPT-4's solution being wrong or the rule reading the wrong number; the gold-labelled "
                    "rows are the only ones whose answer can be checked"}


def process_rows(rows, test_idx: QuestionIndex, reason_idx: QuestionIndex, train_idx: QuestionIndex,
                 stats: dict, max_chars: int, keep_duplicates: bool, prefer_new: bool = False,
                 max_decimals: int = MAX_DECIMALS, eval_decon: Decontaminator | None = None, gold: dict | None = None,
                 rule_ok: bool = False):
    """Apply the rules in order; returns the kept rows (dicts) in row order. Each dropped row counts under the
    first rule that fired."""
    drops = stats["dropped"] = {k: 0 for k in DROP_REASONS}
    dist = stats["answer_rule"] = {"derived": 0, "from_boxed": 0, "from_last_sentence": 0,
                                   "integer": 0, "decimal": 0, "fraction": 0, "negative": 0,
                                   "negative_integer": 0, "negative_decimal": 0, "negative_fraction": 0,
                                   "percent_stripped": 0, "dollar_stripped": 0, "ordinal": 0,
                                   "number_ends_sentence": 0, "leading_dot_decimal": 0}
    stats["train_overlap_all_rows"] = {"exact": 0, "normalised": 0, "13gram": 0}
    stats["body"] = {"rows_with_latex_or_markdown": 0, "questions_changed_by_delatex": 0,
                     "questions_with_newlines": 0, "rows_with_braces_left": 0}
    decon_examples = []
    kept = []
    for rid, r in enumerate(rows):
        q_raw, a_raw = r["question"], r["answer"]
        # 1. the eval sets
        for name, idx in (("gsm8k_test", test_idx), ("reasoning_set", reason_idx)):
            kind, hit = idx.check(q_raw)
            if kind:
                drops[f"{name}_{kind}"] += 1
                if len(decon_examples) < 40:
                    decon_examples.append({"row": rid, "set": name, "kind": kind, "orca": one_line(q_raw)[:200],
                                           "match": hit[:200]})
                break
        else:
            kind = None
        if kind:
            continue
        g = gold.get(norm_question(q_raw)) if gold is not None else None
        if gold is not None and g is None and not rule_ok:
            drops["untrusted_no_gsm8k_gold"] += 1          # the answer cannot be checked (REVIEW.md item 6)
            continue
        # GSM8K train, counted on every row so the numbers compare with raw/DOWNLOADS.md
        tkind, _ = train_idx.check(q_raw)
        if tkind:
            stats["train_overlap_all_rows"][tkind] += 1
        # 2. the final answer
        lines = solution_lines(a_raw)
        final, info, source = derive_final(a_raw, lines, question_numbers(q_raw) if prefer_new else None, max_decimals)
        if final is None:
            drops[info] += 1
            continue
        if "/" not in final:
            final = fmt_number(final)                       # "630.00" -> "630", "0.50" -> "0.5": one form per value
        if g is not None and canonical(final) != canonical(g[1]):
            drops["derived_final_disagrees_with_gsm8k_gold"] += 1
            continue
        if gold is not None and g is None and consensus_final(a_raw, lines, question_numbers(q_raw), max_decimals) is None:
            drops["untrusted_no_gsm8k_gold"] += 1
            continue
        if eval_decon is not None:
            ekind, _, _ = eval_decon.check(q_raw, final)
            if ekind:
                drops[f"eval_{ekind}"] += 1
                continue
        # 3. the body
        if DOUBT_RE.search(a_raw[-DOUBT_TAIL:].lower()):
            drops["answer_doubts_question"] += 1          # "If Tom is not supposed to be included and it was a typo ..."
            continue
        body = "\n".join(lines)
        if LATEX_CMD_RE.search(body):
            drops["latex_residue"] += 1
            continue
        if len(body) > max_chars:
            drops["solution_too_long"] += 1
            continue
        if prose_arithmetic_wrong(body):
            drops["wrong_prose_arithmetic"] += 1           # GPT-4 wrote an "a op b = c" that does not hold
            continue
        if "\n" in q_raw.strip():
            stats["body"]["questions_with_newlines"] += 1
        question = one_line(delatex(clean(q_raw)))
        if question != one_line(q_raw):
            stats["body"]["questions_changed_by_delatex"] += 1
        if re.search(r"\\[a-zA-Z(\[]|\*\*|```|\$\$", a_raw):
            stats["body"]["rows_with_latex_or_markdown"] += 1
        if "{" in body or "}" in body:
            stats["body"]["rows_with_braces_left"] += 1
        dist["derived"] += 1
        dist["from_boxed" if source == "boxed" else "from_last_sentence"] += 1
        dist[info["kind"]] += 1
        if info["negative"]:
            dist["negative"] += 1
            dist[f"negative_{info['kind']}"] += 1
        for k_src, k_dst in (("percent", "percent_stripped"), ("dollar", "dollar_stripped"), ("ordinal", "ordinal"),
                             ("ends_sentence", "number_ends_sentence"), ("leading_dot", "leading_dot_decimal")):
            if info[k_src]:
                dist[k_dst] += 1
        kept.append({"row": rid, "question": question, "norm": norm_question(q_raw), "lines": lines, "final": final,
                     "kind": info["kind"], "source": source, "last_sentence": lines[-1],
                     "answer_in_question": canonical(final) in question_numbers(q_raw),
                     "train_match": tkind, "gsm8k_pid": g[0] if g is not None else None})
    stats["decontamination_examples"] = decon_examples
    # 4. duplicates, on the rows that survived the rules above
    stats["duplicates"] = {"groups": 0, "rows_in_groups": 0, "groups_with_one_final": 0,
                           "groups_with_disagreeing_finals": 0, "kept_duplicates": keep_duplicates}
    groups = defaultdict(list)
    for k in kept:
        groups[k["norm"]].append(k)
    drop_rows = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        stats["duplicates"]["groups"] += 1
        stats["duplicates"]["rows_in_groups"] += len(members)
        finals = {canonical(m["final"]) for m in members}
        if len(finals) == 1:
            stats["duplicates"]["groups_with_one_final"] += 1
            if not keep_duplicates:
                for m in members[1:]:
                    drop_rows.add(m["row"])
                    drops["duplicate_question"] += 1
        else:
            stats["duplicates"]["groups_with_disagreeing_finals"] += 1
            if not keep_duplicates:
                for m in members:
                    drop_rows.add(m["row"])
                    drops["duplicate_disagreeing_final"] += 1
    if drop_rows:
        kept = [k for k in kept if k["row"] not in drop_rows]
    return kept


def main():
    below_normal_priority()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--orca", type=Path, default=ORCA, help=f"Orca-Math parquet (default {ORCA})")
    p.add_argument("--raw", type=Path, default=RAW, help=f"GSM8K parquet root with main/ (default {RAW})")
    p.add_argument("--reasoning", type=Path, default=REASONING, help="reasoning_set.jsonl (field q)")
    p.add_argument("--downloads", type=Path, default=DOWNLOADS, help="DOWNLOADS.json with the pinned revision")
    p.add_argument("--out", type=Path, default=OUT, help=f"output folder (default {OUT})")
    p.add_argument("--tokenizer", type=Path, default=TOK_NEW)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cap", type=int, default=CAP, help="most kept rows (sampled with --seed)")
    p.add_argument("--val-frac", type=float, default=VAL_FRAC, help="share of kept rows held out as val")
    p.add_argument("--max-solution-chars", type=int, default=MAX_SOLUTION_CHARS, help="longer Solution blocks are dropped")
    p.add_argument("--max-decimals", type=int, default=MAX_DECIMALS,
                   help="a final with more decimal places is float noise ('0.08333333333333337') and the row is dropped")
    p.add_argument("--keep-duplicates", action="store_true", help="keep rows that repeat a normalised question")
    p.add_argument("--val-pids", type=Path, default=WORKED_V2_INDEX,
                   help="worked_v2 index.jsonl: rows repeating one of its val problems go to val here, the rest to train")
    p.add_argument("--prefer-new-number", action=argparse.BooleanOptionalAction, default=True,
                   help="take the last number of the last sentence that is not one of the question's numbers (else the "
                        "last number); scored against GSM8K train in stats.json, default off: the rule as specified")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    rng = random.Random(args.seed)
    out = args.out
    (out / "shards").mkdir(parents=True, exist_ok=True)
    source = source_record(args.downloads)
    stats = {"seed": args.seed, "cap": args.cap, "val_frac": args.val_frac, "max_solution_chars": args.max_solution_chars,
             "max_decimals": args.max_decimals, "prefer_new_number": args.prefer_new_number,
             "ngram": NGRAM, "keep_duplicates": args.keep_duplicates, "source": source,
             "decontamination_sets": {"gsm8k_test": "data/pilot_math/raw/main/test-00000-of-00001.parquet",
                                      "reasoning_set": "experiments/reasoning/reasoning_set.jsonl (q)",
                                      "gsm8k_train_flag_only": "data/pilot_math/raw/main/train-00000-of-00001.parquet"}}

    tok = BPE.load(args.tokenizer)
    assert tok.eos_id == EOS and tok.vocab_size == 32768, (tok.eos_id, tok.vocab_size)
    assert tok.digits, "the digit tokenizer is expected (data/multi32k_digits.json)"

    rows = read_orca(args.orca)
    test_q = [r["question"] for r in read_rows(args.raw, "main", "test")]
    train_rows = read_rows(args.raw, "main", "train")
    train_q = [r["question"] for r in train_rows]
    reason_q = read_reasoning(args.reasoning)
    stats["rows"] = {"orca_read": len(rows), "gsm8k_test_questions": len(set(test_q)),
                     "gsm8k_train_questions": len(set(train_q)), "reasoning_set_questions": len(reason_q)}
    print(f"orca-math: {len(rows)} rows; decontaminating against {len(set(test_q))} GSM8K test and {len(reason_q)} "
          f"reasoning-set questions; flagging {len(set(train_q))} GSM8K train questions  ({time.time() - t0:.0f}s)", flush=True)

    eval_q, eval_sigs = english_eval_questions(args.raw)
    eval_decon = Decontaminator(eval_q, JACCARD, eval_sigs)
    gold = gsm8k_gold(train_rows)
    bad_train = {gold[k][0] for k in gold if eval_decon.check(train_rows[gold[k][0]]["question"], gold[k][1])[0]}
    gold = {k: v for k, v in gold.items() if v[0] not in bad_train}     # GSM8K train rows that match an eval item
    trust = stats["answer_trust"] = trust_measurement(rows, gold, args.max_decimals)
    rule_ok = trust["rule_trusted_for_rows_without_gold"] is not None
    stats["decontamination_sets"]["english_eval_questions"] = {"questions": len(set(eval_q)), "signatures": len(eval_sigs),
                                                               "checks": "exact, normalised, 5-gram Jaccard >= 0.5, signature"}
    print(f"answer trust on {trust['gold_labelled_rows']} gold-labelled rows: {trust['rules']}; rule for rows without gold: "
          f"{trust['rule_trusted_for_rows_without_gold']}  ({time.time() - t0:.0f}s)", flush=True)
    kept = process_rows(rows, QuestionIndex(test_q), QuestionIndex(reason_q), QuestionIndex(train_q), stats,
                        args.max_solution_chars, args.keep_duplicates, args.prefer_new_number, args.max_decimals,
                        eval_decon, gold, rule_ok)
    d = stats["dropped"]
    stats["kept_before_cap"] = len(kept)
    print(f"kept {len(kept)} rows before the cap; dropped " + ", ".join(f"{v} {k}" for k, v in d.items() if v)
          + f"  ({time.time() - t0:.0f}s)", flush=True)

    # --- the answer rule, for the reviewer ---
    ar = stats["answer_rule"]
    ar["accuracy_on_gsm8k_train_exact_questions"] = acc = rule_accuracy(rows, train_rows, args.max_decimals)
    print(f"answer rule vs GSM8K train gold on {acc['rows_with_a_derived_final']} exact-question rows: last number "
          f"{acc.get('last_number_accuracy')}, prefer-new-number {acc.get('prefer_new_number_accuracy')} "
          f"(this build uses {'prefer-new-number' if args.prefer_new_number else 'last number'})  ({time.time() - t0:.0f}s)", flush=True)
    n = ar["derived"]
    ar["share_of_derived"] = {k: round(ar[k] / n, 4) for k in ("integer", "decimal", "fraction", "negative")} if n else {}
    ar["answer_also_a_number_in_question"] = sum(1 for k in kept if k["answer_in_question"])
    ar["question_asks_who_which_or_whose"] = sum(1 for k in kept if WHO_WHICH_RE.search(k["question"]))
    ar["diagnostics_note"] = ("answer_also_a_number_in_question bounds the rows where the last sentence may restate a "
                              "given instead of the result; question_asks_who_which_or_whose counts comparison questions "
                              "whose answer is a name or option, where the last number is not the answer. Both are counts "
                              "only; the rows are kept.")
    ar["would_fail_worked_v2_answer_regex"] = sum(1 for k in kept if k["kind"] == "fraction")
    review = rng.sample(kept, min(10, len(kept)))
    ar["review_rows"] = [{"row": k["row"], "question": k["question"][:160] + ("..." if len(k["question"]) > 160 else ""),
                          "derived_answer": k["final"], "kind": k["kind"], "source": k["source"],
                          "last_sentence": k["last_sentence"][:300]} for k in review]

    # --- cap, then split by row ---
    stats["capped_out"] = max(0, len(kept) - args.cap)
    if len(kept) > args.cap:
        kept = sorted(rng.sample(kept, args.cap), key=lambda k: k["row"])
    order = list(range(len(kept)))
    rng.shuffle(order)
    val_pids = set()
    if args.val_pids and Path(args.val_pids).exists():
        for line in Path(args.val_pids).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("split") == "val":
                val_pids.add(int(r["pid"]))
    if val_pids and all(k["gsm8k_pid"] is not None for k in kept):
        # every kept row repeats a GSM8K train problem: it follows worked_v2's split of that problem
        val_set = {i for i, k in enumerate(kept) if k["gsm8k_pid"] in val_pids}
        stats["val_from"] = str(args.val_pids)
    else:
        val_set = set(order[:round(args.val_frac * len(kept))])
        stats["val_from"] = "random"
    n_val = len(val_set)
    train_flag = Counter()
    examples = {"train": [], "val": []}
    for i, k in enumerate(kept):
        split = "val" if i in val_set else "train"
        flagged = k["train_match"] is not None
        train_flag[(split, flagged)] += 1
        examples[split].append({"row": k["row"], "final": k["final"], "kind": k["kind"], "source": k["source"],
                                "gsm8k_train_overlap": flagged, "gsm8k_train_match": k["train_match"],
                                "text": make_text(LANG, k["question"], k["lines"], k["final"])})
    for split in examples:
        rng.shuffle(examples[split])
    stats["rows"]["kept"] = len(kept)
    stats["rows"]["train"] = len(kept) - n_val
    stats["rows"]["val"] = n_val
    stats["gsm8k_train_overlap_kept"] = {
        "train_examples": train_flag[("train", True)], "val_examples": train_flag[("val", True)],
        "by_kind": dict(Counter(k["train_match"] for k in kept if k["train_match"])),
        "note": "kept in this build; index.jsonl carries gsm8k_train_overlap per example and the flagged examples "
                "sit in shards/<split>.en_orca_gsm8ktrain.u16, so a mix with GSM8K train can drop them"}
    print(f"{len(examples['train'])} train / {len(examples['val'])} val examples after the cap of {args.cap}; "
          f"{train_flag[('train', True)] + train_flag[('val', True)]} carry gsm8k_train_overlap  ({time.time() - t0:.0f}s)", flush=True)

    # --- encode, verify each example, write ---
    groups = {}                                    # (split, key) -> arrays, in stream order
    group_texts = defaultdict(list)
    n_bytes = Counter()
    index_lines = []
    for split, exs in examples.items():
        pos = 1                                    # after the leading EOS
        for ex in exs:
            ids = tok.encode(ex["text"])
            ids.append(EOS)
            arr = np.asarray(ids, dtype=np.uint16)
            assert int(arr.max()) < 32768 and arr[-1] == EOS and EOS not in ids[:-1]
            assert tok.decode(ids[:-1]) == ex["text"], "round trip"
            last = ex["text"].rsplit("\n", 1)[-1]
            assert ANSWER_RE.match(last) and last == f"Answer: {ex['final']}", ex["text"][-80:]
            ex["ids"] = arr
            key = f"{LANG}_orca" + ("_gsm8ktrain" if ex["gsm8k_train_overlap"] else "")
            groups.setdefault((split, key), []).append(arr)
            group_texts[(split, key)].append(ex["text"])
            n_bytes[split] += len(ex["text"].encode("utf-8"))
            index_lines.append(json.dumps({"split": split, "start": pos, "n": len(arr), "row": ex["row"],
                                           "final": ex["final"], "kind": ex["kind"], "source": ex["source"],
                                           "gsm8k_train_overlap": ex["gsm8k_train_overlap"],
                                           "gsm8k_train_match": ex["gsm8k_train_match"]}, ensure_ascii=False))
            pos += len(arr)
    n_examples = sum(len(e) for e in examples.values())
    print(f"encoded and checked {n_examples} examples: every one decodes back to its text and ends "
          f"'Answer: N' + EOS {EOS}  ({time.time() - t0:.0f}s)", flush=True)

    streams, sources, shards = {}, {}, []
    for split, exs in examples.items():
        arr = np.concatenate([np.asarray([EOS], np.uint16)] + [e["ids"] for e in exs]) if exs else np.asarray([EOS], np.uint16)
        arr.tofile(out / f"{split}.u16")
        streams[split] = arr
    for (split, key), arrays in sorted(groups.items()):
        path = out / "shards" / f"{split}.{key}.u16"
        np.concatenate(arrays).tofile(path)
        n_tok = int(sum(len(a) for a in arrays))
        flagged = key.endswith("_gsm8ktrain")
        shards.append({"path": f"shards/{path.name}", "split": split, "lang": LANG, "variant": key.split("_", 1)[1],
                       "gsm8k_train_overlap": flagged, "examples": len(arrays), "tokens": n_tok,
                       "mean_tokens": round(n_tok / len(arrays), 1)})
        src = sources.setdefault(key, {"lang": LANG, "variant": key.split("_", 1)[1], "gsm8k_train_overlap": flagged})
        src[f"{split}_tokens"], src[f"{split}_examples"] = n_tok, len(arrays)
    (out / "index.jsonl").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    train, val = streams["train"], streams["val"]
    bpt = (n_bytes["train"] + n_bytes["val"]) / (len(train) + len(val))
    meta = {"format": "uint16", "vocab_size": 32768, "eos_id": EOS, "tokenizer": "data/multi32k_digits.json",
            "train": "train.u16", "val": "val.u16", "train_tokens": int(len(train)), "val_tokens": int(len(val)),
            "bytes_per_token": round(bpt, 3), "sources": sources, "shards": shards, "seed": args.seed,
            "val_frac": args.val_frac, "cap": args.cap, "lang": LANG,
            "gsm8k_train_overlap_note": "examples whose question is in GSM8K train (exact, normalised or shared 13-gram) "
                                        "are kept here, flagged in index.jsonl and grouped in the *_gsm8ktrain shards; "
                                        "drop them in a mix that also holds GSM8K train",
            "index": "index.jsonl", "built_by": "experiments/pilot_math/build_orca_en.py",
            "downloads": {ORCA_REPO: f"{source['revision']} ({source['licence']})"},
            "decontaminated_against": ["openai/gsm8k main/test", "experiments/reasoning/reasoning_set.jsonl"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- verify what was written, the way train.py reads it ---
    verification = {}
    for split, exs in examples.items():
        mm = np.memmap(out / f"{split}.u16", dtype=np.uint16, mode="r")
        assert len(mm) == len(streams[split]) == 1 + sum(len(e["ids"]) for e in exs)
        assert int((mm == EOS).sum()) == len(exs) + 1, "one EOS per example plus the leading one"
        assert mm[0] == EOS and mm[-1] == EOS
        verification[f"{split}_eos_count_ok"] = True
    shard_checks = []
    for (split, key) in rng.sample(sorted(groups), min(3, len(groups))):
        mm = np.memmap(out / "shards" / f"{split}.{key}.u16", dtype=np.uint16, mode="r")
        ends = np.flatnonzero(mm == EOS)
        texts = group_texts[(split, key)]
        assert len(ends) == len(texts), (len(ends), len(texts))
        start, ok = 0, 0
        for end, want in zip(ends.tolist(), texts):
            got = tok.decode(mm[start:end].tolist())
            assert got == want, f"shard {split}.{key}: example at token {start} does not decode to its text"
            start = end + 1
            ok += 1
        shard_checks.append({"shard": f"{split}.{key}", "examples_decoded": ok, "tokens": int(len(mm)),
                             "full_round_trip": True, "decoded_head": tok.decode_complete(mm[:40].tolist())[:120]})
    verification["shard_full_round_trip_checks"] = shard_checks
    verification["examples_round_trip_ok"] = n_examples
    verification["every_example_ends_answer_line_then_eos"] = True
    verification["answer_line_regex"] = ANSWER_RE.pattern

    # --- samples: decoded back from train.u16 through index.jsonl ---
    index = [json.loads(l) for l in index_lines]
    train_index = [r for r in index if r["split"] == "train"]
    picks = []
    for want_kind in ("integer", "decimal", "fraction"):
        pool = [r for r in train_index if r["kind"] == want_kind]
        if pool:
            picks.append(rng.choice(pool))
    pool = [r for r in train_index if r["gsm8k_train_overlap"]]
    if pool:
        picks.append(rng.choice(pool))
    while len(picks) < 6 and train_index:
        picks.append(rng.choice(train_index))
    lines = [f"# {len(picks)} examples decoded from {out / 'train.u16'} via index.jsonl; "
             f"[EOS {EOS}] marks the end-of-text token that closes every example.\n"]
    for r in picks:
        ids = train[r["start"]:r["start"] + r["n"]]
        assert ids[-1] == EOS
        lines.append(f"## row={r['row']} final={r['final']} kind={r['kind']} source={r['source']} "
                     f"gsm8k_train_overlap={r['gsm8k_train_overlap']} tokens={r['n']} offset={r['start']}\n"
                     f"{tok.decode(ids[:-1].tolist())}\n[EOS {EOS}]\n")
    (out / "samples.txt").write_text("\n".join(lines), encoding="utf-8")

    (out / "LICENSES.md").write_text(licenses_text(source, stats), encoding="utf-8")

    all_n = [r["n"] for r in index]
    stats.update({
        "examples": {"train": len(examples["train"]), "val": len(examples["val"]),
                     "by_group": {k: {"train": sources[k].get("train_examples", 0), "val": sources[k].get("val_examples", 0)}
                                  for k in sources}},
        "tokens": {"train": int(len(train)), "val": int(len(val)),
                   "by_group": {k: {"train": sources[k].get("train_tokens", 0), "val": sources[k].get("val_tokens", 0)}
                                for k in sources}},
        "mean_tokens_per_example": round(sum(all_n) / len(all_n), 1),
        "mean_tokens_by_group": {s["split"] + "." + s["lang"] + "_" + s["variant"]: s["mean_tokens"] for s in shards},
        "max_tokens_per_example": max(all_n), "bytes_per_token": round(bpt, 3),
        "verification": verification, "seconds": round(time.time() - t0, 1)})
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train) / 1e6:.2f}M, val {len(val) / 1e6:.2f}M tokens, {bpt:.3f} bytes/token, "
          f"mean {stats['mean_tokens_per_example']} tokens/example -> {out}  ({time.time() - t0:.0f}s)")
    for s in shards:
        print(f"  {s['path']:40s} {s['examples']:6d} examples {s['tokens'] / 1e6:6.2f}M tokens  mean {s['mean_tokens']}"
              f"{'  gsm8k_train_overlap' if s['gsm8k_train_overlap'] else ''}")
    for c in shard_checks:
        print(f"  shard full round trip {c['shard']}: {c['examples_decoded']} examples, ok {c['full_round_trip']}")


def licenses_text(source: dict, stats: dict) -> str:
    return f"""# Licences: data/pilot_math/orca_en

Built by `experiments/pilot_math/build_orca_en.py` (seed {stats['seed']}) from one source. The text here is derived:
the solutions are re-formatted (one sentence per line, LaTeX and markdown removed) and a derived `Answer: N` line is
appended to each; nothing is redistributed in its original form.

## microsoft/orca-math-word-problems-200k - MIT

- Repository: {source['url']}
- Pinned revision: `{source['revision']}` (`main` on {source['download_date']}; `data/pilot_math/raw/DOWNLOADS.json`)
- File used: `data/pilot_math/raw/{source['file']}` ({source['size']:,} bytes, sha256 `{source['sha256']}`)
- Licence: MIT (dataset card field `mit` and README; the repository ships no separate LICENSE file). Curated by
  Microsoft; the solutions are model-generated (Azure GPT-4-Turbo).
- Citation: Mitra, Khanpour, Rosset, Awadallah, 2024. "Orca-Math: Unlocking the potential of SLMs in Grade School Math",
  arXiv:2402.14830.
- Keep this notice with any redistribution of this folder or data derived from it.

MIT licence text (as the card declares it; copyright holder Microsoft Corporation):

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
    to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
    copyright notice and this permission notice shall be included in all copies or substantial portions of the
    Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
    LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
    SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
    OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

## Used for decontamination only (no text of theirs is in this folder)

- openai/gsm8k @740312add88f781978c0658806c59bc2815b9866 (MIT): `main/test` questions (matches dropped) and
  `main/train` questions (matches flagged `gsm8k_train_overlap` in `index.jsonl`, kept).
- `experiments/reasoning/reasoning_set.jsonl`, the project's own 144-item reasoning set (matches dropped).
"""


if __name__ == "__main__":
    main()
