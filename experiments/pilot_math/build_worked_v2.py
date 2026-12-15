"""Worked-solution text for the 1B math recipe: every example ends with an explicit final-answer
line and EOS, so the model learns to stop (RESULTS.md, "Decision for the 1B recipe", point 2).
Builds data/pilot_math/worked_v2_clean/ (the reviewed build, 2026-12-15; data/pilot_math/worked_v2/ is the first
build, left as it was) from the GSM8K train parquets build_mix.py already uses.

    python -I experiments/pilot_math/build_worked_v2.py
    python -I experiments/pilot_math/build_worked_v2.py --templated         # also the hi/hl frame copies (off by default)
    python -I experiments/pilot_math/build_worked_v2.py --out some/dir --seed 2026 --val-frac 0.02

Source: openai/gsm8k@740312ad (MIT), configs main and socratic, train splits, read from
data/pilot_math/raw/{main,socratic}/train-00000-of-00001.parquet (raw/DOWNLOADS.md). Per problem,
up to three English variants, all in one frame, "Question: / Solution: / Answer: N":
  main      the GSM8K rationale with the <<48/2=24>> calculator annotations removed, one step per line
  socratic  the socratic rationale: each "sub-question ** step" line becomes two lines
  terse     the arithmetic only: one "48 / 2 = 24" line per calculator annotation. No terse variant for a
            problem without annotations, with an annotation that does not evaluate to its stated result,
            with only "<<30=30>>" restatements, or whose last result is not the final answer (the last step
            was prose; --keep-uncomputed-terse keeps those)
and, only with --templated, Hindi and Hinglish copies of `terse` made by translating the frame words only
("प्रश्न:/हल:/उत्तर:" and "Sawal:/Hal:/Jawab:") around the English problem text. Off by default since the
2026-12-15 review (REVIEW.md item 3): a Devanagari frame around English text is script mixing and a template,
not Hindi; real Hindi word problems are build_hindi_math.py's job. The final answer is the "#### N" line, commas removed; a problem whose
final is not a plain number is dropped.

Decontamination against every English eval question (english_eval_questions: GSM8K main and socratic test,
the English `question` column of ai4bharat/indic-gsm8k test, therajasekhar hi/test `source_question`, and the
reasoning set experiments/reasoning/reasoning_set.jsonl): exact match on the stripped question (as build_mix.py),
match on the normalised question (case, punctuation and whitespace folded), near-duplicates by word 5-gram
Jaccard >= --jaccard (0.5), any shared word 13-gram, and the (question numbers, final answer) signature of every GSM8K test item for
questions with >= 2 numbers (a reworded test problem with the same numbers and answer). Drops are counted in
worked_v2_stats.json.

Output, in the layout of data/pilot_math so train.py's load_memmap can read it (it needs meta["train"],
meta["val"], "vocab_size", "tokenizer", "bytes_per_token"; "sources" is printed):
  train.u16, val.u16   uint16 token ids, a leading EOS then shuffled examples, each ending in EOS
  meta.json            as build_mix.py writes it, plus "shards" and "templated"
  shards/<split>.<lang>_<variant>.u16   the same examples grouped by (lang, variant), in stream order
  index.jsonl          one line per example: split, token offset, length, problem, variant, lang, templated
  worked_v2_stats.json counts, drops, tokens, verification results
  samples.txt          five examples decoded back from train.u16
Val holds out 2% of the problems (all their variants), so no problem is in both splits.

Reviewed 2026-12-15 (experiments/pilot_math/REVIEW.md).
"""
import argparse
import ast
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
try:                                    # the pilot mix's constants, so both corpora agree on EOS and tokenizer
    from build_mix import EOS, RAW, TOK_NEW
except ImportError:
    EOS = 32767
    TOK_NEW = ROOT / "data" / "multi32k_digits.json"
    RAW = ROOT / "data" / "pilot_math" / "raw"
from anulm.bpe import BPE

OUT = ROOT / "data" / "pilot_math" / "worked_v2_clean"     # the reviewed build; data/pilot_math/worked_v2 is the first one
SEED = 2026
VAL_FRAC = 0.02
JACCARD = 0.5
SHINGLE = 5
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866 (MIT)"

# Frame words per language; the problem text itself stays English for hi and hl (templated copies).
FRAMES = {"en": ("Question", "Solution", "Answer"),
          "hi": ("प्रश्न", "हल", "उत्तर"),
          "hl": ("Sawal", "Hal", "Jawab")}
TEMPLATED_LANGS = ("hi", "hl")
VARIANTS = ("main", "socratic", "terse")
ANSWER_LINE_RE = re.compile(r"^(?:%s): -?\d+(?:\.\d+)?$" % "|".join(re.escape(f[2]) for f in FRAMES.values()))

ANN_RE = re.compile(r"<<([^<>]*)>>")
SIG_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")          # a number token, as build_hindi_math.NUMBER_RE
SIG_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
SIG_MIN_NUMBERS = 2
NGRAM13 = 13                 # a shared word 13-gram with an eval question is a match (as build_orca_en)
REASONING_SET = ROOT / "experiments" / "reasoning" / "reasoning_set.jsonl"
NUM_OR_OP_RE = re.compile(r"\d+\.\d*|\.\d+|\d+|[+\-*/()]")
FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-",
                      "×": "*", "÷": "/", "\xa0": " "})


# ---------------- text ----------------

def clean(s: str) -> str:
    """Whitespace oddities only (NBSP, zero-width space, U+2028, CR); the words stay as written."""
    return s.replace("\xa0", " ").replace("\u200b", "").replace("\u2028", " ").replace("\r", "")


def one_line(s: str) -> str:
    return " ".join(clean(s).split())


def body_lines(block: str) -> list[str]:
    """Non-empty lines, each with its whitespace collapsed."""
    return [" ".join(l.split()) for l in clean(block).split("\n") if l.strip()]


def strip_annotations(s: str) -> str:
    return ANN_RE.sub("", s)


def normalise_final(raw: str):
    """'1,000' -> '1000'; None unless the final answer is a plain (possibly negative, decimal) number."""
    s = raw.strip().replace(",", "")
    return s if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None


def fmt_number(s: str) -> str:
    """Canonical number text: '1,200' -> '1200', '.5' -> '0.5', '144.00' -> '144', '0.20' -> '0.2'."""
    s = s.strip().replace(",", "")
    neg = s.startswith("-")
    s = s.lstrip("+-")
    if "." in s:
        whole, frac = s.split(".", 1)
        frac = frac.rstrip("0")
        s = (whole or "0") + ("." + frac if frac else "")
    return ("-" if neg else "") + s


def fmt_expr(expr: str):
    """'80/100*10' -> '80 / 100 * 10', '(3+4)*2' -> '(3 + 4) * 2', unary signs kept tight; None if the
    expression has anything but numbers, + - * / and parentheses, or a value followed by '('."""
    s = re.sub(r"\s+", "", expr.replace("//", "/"))
    toks = NUM_OR_OP_RE.findall(s)
    if not toks or "".join(toks) != s:
        return None
    out, prev = [], "op"                 # prev: "op" (operator, "(" or start) or "val" (number or ")")
    for t in toks:
        if t == "(":
            if prev == "val":
                return None
            out.append("(")
        elif t == ")":
            out.append(")")
            prev = "val"
        elif t in "+-*/":
            if prev == "op":             # unary sign
                if t == "-":
                    out.append("-")
                elif t != "+":
                    return None
            else:
                out.append(f" {t} ")
                prev = "op"
        else:
            out.append(fmt_number(t))
            prev = "val"
    return "".join(out) if prev == "val" else None


def _ev(node) -> Fraction:
    """Exact value of an arithmetic AST: numbers, unary +/-, binary + - * / and parentheses only."""
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b
    raise ValueError("not plain arithmetic")


def evaluate(expr_fmt: str):
    """Fraction value of a `fmt_expr` string, or None. The string holds only digits, '.', + - * / ( ),
    so ast.parse cannot see a name, call or attribute; _ev refuses every other node anyway."""
    try:
        return _ev(ast.parse(expr_fmt.replace(" ", ""), mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError, TypeError, MemoryError):
        return None


def arithmetic_lines(steps: str):
    """One '80 / 100 * 10 = 8' line per calculator annotation, or (None, reason). A stated result may be
    the exact value or that value rounded to cents (GSM8K writes 0.33 for 1/3). Annotations with no
    operator ('<<30=30>>', 357 of them, a value restated) are left out; a problem with nothing else gets
    no terse variant."""
    anns = ANN_RE.findall(steps)
    if not anns:
        return None, "no_annotation"
    out = []
    for a in anns:
        expr, _, res = a.rpartition("=")
        e, r = fmt_expr(expr), res.strip()
        if e is None or not re.fullmatch(r"-?[\d,]*\.?\d+", r):
            return None, "bad_annotation"
        val, want = evaluate(e), Fraction(fmt_number(r))
        if val is None or abs(val - want) > Fraction(1, 100):
            return None, "bad_annotation"
        if re.search(r"[+\-*/]", e.lstrip("-")):
            out.append(f"{e} = {fmt_number(r)}")
    return (out, None) if out else (None, "only_tautologies")


# A plain "a op b = c" in prose: numbers, + - * x / and parentheses on the left, one number on the right. Not inside a
# longer expression ("14 dollars * 5/7 = ..."), not the head of a chain ("= 660 + 20 = 680"), not a part of a number.
PROSE_EQ_RE = re.compile(r"(?<![\d.,])(?<![-+*/×x] )(?<![-+*/×x])((?:\(?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)?\s*[-+*/x×÷]\s*)+\(?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)?)"
                         r"\s*=\s*[$₹]?\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d/]|\s*[-+*/×x]\s*[\d($])")


def prose_arithmetic_wrong(text: str):
    """The first plain 'a op b = c' of the text whose value is not c (to the cent or 0.1%), or None. GSM8K's own prose
    has a few ("2*8 = 24", "400 / 80 = 180"); translations drop digits and decimal points ("1500*8=$")."""
    for m in PROSE_EQ_RE.finditer(text.replace("×", "*").replace("÷", "/")):
        e = fmt_expr(re.sub(r"(?<=[\d)])\s*x\s*(?=[\d($])", "*", m.group(1)).replace("$", "").replace(",", ""))
        v = evaluate(e) if e else None
        if v is None:
            continue
        want = Fraction(m.group(2).replace(",", ""))
        if abs(v - want) > max(Fraction(1, 100), abs(want) / 1000):
            return m.group(0).strip()
    return None


def make_text(lang: str, question: str, lines: list[str], final: str) -> str:
    q, s, a = FRAMES[lang]
    return f"{q}: {question}\n{s}:\n" + "\n".join(lines) + f"\n{a}: {final}"


# ---------------- decontamination ----------------

def norm_question(q: str) -> str:
    return " ".join(re.findall(r"\w+", one_line(q).translate(FOLD).lower()))


def shingles(norm: str, k: int = SHINGLE) -> set[str]:
    w = norm.split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def sig_numbers(q: str) -> tuple:
    """Sorted canonical numbers of a question (thousands commas removed), for the signature match."""
    return tuple(sorted(fmt_number(x) for x in SIG_NUMBER_RE.findall(SIG_THOUSANDS_RE.sub("", q))))


def english_eval_questions(raw: Path, reasoning: Path = REASONING_SET):
    """(questions, signatures): every English eval question this repo holds out, and the (numbers, final)
    signatures of the GSM8K test items. Sources: GSM8K main/test and socratic/test, ai4bharat/indic-gsm8k test
    `question` (English), therajasekhar/gsm8k-indic hi/test `source_question`, the reasoning set (field q, every
    language). All are eval-only and never trained on."""
    import pyarrow.parquet as pq
    qs, sigs = [], set()
    for cfg in ("main", "socratic"):
        for r in read_rows(raw, cfg, "test"):
            qs.append(r["question"])
            f = normalise_final(r["answer"].rpartition("####")[2])
            nums = sig_numbers(r["question"])
            if f is not None and len(nums) >= SIG_MIN_NUMBERS:
                sigs.add((nums, fmt_number(f)))
    a4 = raw / "ai4bharat__indic-gsm8k" / "test.parquet"
    if a4.exists():
        qs += [q for q in pq.read_table(a4, columns=["question"]).column("question").to_pylist() if q]
    tj = raw / "therajasekhar__gsm8k-indic" / "data" / "hi" / "test.parquet"
    if tj.exists():
        qs += [q for q in pq.read_table(tj, columns=["source_question"]).column("source_question").to_pylist() if q]
    if reasoning.exists():
        qs += [json.loads(l)["q"] for l in reasoning.read_text(encoding="utf-8").splitlines() if l.strip()]
    return qs, sigs


class Decontaminator:
    """English eval questions: exact (stripped text, as build_mix.py), normalised, near-duplicate by
    word-shingle Jaccard, and (with `signatures`) the (question numbers, final) signature of a test item."""

    def __init__(self, test_questions, jaccard: float, signatures=None):
        self.jaccard = jaccard
        self.signatures = signatures or set()
        self.grams = set()                   # word 13-grams of every eval question (a shared one is a match)
        for q in test_questions:
            w = norm_question(q).split()
            self.grams.update(" ".join(w[i:i + NGRAM13]) for i in range(len(w) - NGRAM13 + 1))
        self.exact = {q.strip() for q in test_questions}
        self.by_norm, self.shingles, self.index, self.texts = {}, [], defaultdict(set), []
        for q in dict.fromkeys(test_questions):
            n, i = norm_question(q), len(self.shingles)
            self.by_norm.setdefault(n, i)
            sh = shingles(n)
            self.shingles.append(sh)
            self.texts.append(one_line(q))
            for s in sh:
                self.index[s].add(i)

    def check(self, q: str, final: str | None = None):
        """(kind, test index, jaccard) of the closest test question, kind None when it is no match.
        The jaccard is returned for every question so the caller can histogram it. With `final`, a question whose
        (numbers, final) signature is a test item's is a "signature" match."""
        if q.strip() in self.exact:
            return "exact", None, 1.0
        n = norm_question(q)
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
        w = n.split()
        if any(" ".join(w[i:i + NGRAM13]) in self.grams for i in range(len(w) - NGRAM13 + 1)):
            return "13gram", best_i, best
        if final is not None and self.signatures:
            nums = sig_numbers(q)
            if len(nums) >= SIG_MIN_NUMBERS and (nums, fmt_number(final)) in self.signatures:
                return "signature", best_i, best
        return None, best_i, best


def gsm8k_gold(train_rows) -> dict:
    """norm_question(GSM8K train question) -> (row index, canonical final) for the rows with a numeric final."""
    gold = {}
    for i, r in enumerate(train_rows):
        f = normalise_final(r["answer"].rpartition("####")[2])
        if f is not None:
            gold.setdefault(norm_question(r["question"]), (i, fmt_number(f)))
    return gold


# ---------------- build ----------------

def read_rows(raw: Path, cfg: str, split: str):
    import pyarrow.parquet as pq            # the parquet files are downloads: pyarrow only, no pickles
    path = raw / cfg / f"{split}-00000-of-00001.parquet"
    return pq.read_table(path, columns=["question", "answer"]).to_pylist()


def build_problems(main_rows, soc_rows, decon: Decontaminator, stats: dict, keep_uncomputed: bool = False):
    soc_by_q = {one_line(r["question"]): r["answer"] for r in soc_rows}
    drops = stats["dropped"] = {"no_final_line": 0, "non_numeric_final": 0, "exact": 0, "normalised": 0,
                                "near_duplicate": 0, "13gram": 0, "signature": 0, "final_disagrees_with_socratic": 0}
    stats["terse_dropped"] = {"no_annotation": 0, "only_tautologies": 0, "bad_annotation": 0, "final_not_computed": 0}
    stats["questions_with_newlines"] = 0
    stats["socratic_missing"] = 0
    stats["terse_kept_with_uncomputed_final"] = 0
    stats["prose_variant_dropped_wrong_arithmetic"] = {"main": 0, "socratic": 0}
    hist, pairs, problems = Counter(), [], []
    for pid, r in enumerate(main_rows):
        steps, sep, final_raw = r["answer"].rpartition("####")
        if not sep:
            drops["no_final_line"] += 1
            continue
        final = normalise_final(final_raw)
        if final is None:
            drops["non_numeric_final"] += 1
            continue
        kind, ti, j = decon.check(r["question"], final)
        hist[f"{int(j * 10) / 10:.1f}"] += 1       # best test Jaccard, bucketed 0.0 .. 1.0
        if kind:
            drops[kind] += 1
            if len(pairs) < 40:
                pairs.append({"pid": pid, "kind": kind, "jaccard": round(j, 3), "train": one_line(r["question"])[:160],
                              "test": decon.texts[ti][:160] if ti is not None else None})
            continue
        if "\n" in r["question"].strip():
            stats["questions_with_newlines"] += 1
        question = one_line(r["question"])
        main_lines = body_lines(strip_annotations(steps))
        soc_lines = []
        soc = soc_by_q.get(question)
        if soc is None:
            stats["socratic_missing"] += 1
        else:
            soc_steps, _, soc_final = soc.rpartition("####")
            if normalise_final(soc_final) != final:
                drops["final_disagrees_with_socratic"] += 1
                continue
            for line in body_lines(soc_steps):
                sub, sep2, step = line.partition(" ** ")
                soc_lines.extend(body_lines(sub) + body_lines(strip_annotations(step)) if sep2 else body_lines(strip_annotations(line)))
        # a prose variant whose own arithmetic is wrong ("2*8 = 24") is not written; the terse lines are re-evaluated anyway
        if prose_arithmetic_wrong("\n".join(main_lines)):
            stats["prose_variant_dropped_wrong_arithmetic"]["main"] += 1
            main_lines = []
        if soc_lines and prose_arithmetic_wrong("\n".join(soc_lines)):
            stats["prose_variant_dropped_wrong_arithmetic"]["socratic"] += 1
            soc_lines = []
        terse_lines, why = arithmetic_lines(steps)
        if not why and terse_lines[-1].rpartition(" = ")[2] != fmt_number(final):
            # the last step was done in prose, without a calculator mark: the answer would not follow
            # from the lines, so the terse variant would teach guessing
            if keep_uncomputed:
                stats["terse_kept_with_uncomputed_final"] += 1
            else:
                terse_lines, why = None, "final_not_computed"
        if why:
            stats["terse_dropped"][why] += 1
        problems.append({"pid": pid, "question": question, "final": final,
                         "lines": {"main": main_lines, "socratic": soc_lines, "terse": terse_lines or []}})
    stats["near_duplicate_jaccard_histogram"] = dict(sorted(hist.items()))
    stats["decontamination_examples"] = pairs
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw", type=Path, default=RAW, help=f"GSM8K parquet root with main/ and socratic/ (default {RAW})")
    p.add_argument("--out", type=Path, default=OUT, help=f"output folder (default {OUT})")
    p.add_argument("--tokenizer", type=Path, default=TOK_NEW)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--val-frac", type=float, default=VAL_FRAC, help="share of problems held out as val")
    p.add_argument("--jaccard", type=float, default=JACCARD, help="near-duplicate threshold on word 5-gram Jaccard")
    p.add_argument("--templated", action="store_true",
                   help="also write the Hindi/Hinglish frame copies of terse (English problem text in a Devanagari or "
                        "romanised frame); off by default: script mixing")
    p.add_argument("--no-templated", action="store_true", help=argparse.SUPPRESS)       # the default; kept for old commands
    p.add_argument("--keep-uncomputed-terse", action="store_true",
                   help="keep terse variants whose last arithmetic result is not the final answer (dropped by default)")
    args = p.parse_args()
    args.no_templated = not args.templated
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    rng = random.Random(args.seed)
    out = args.out
    (out / "shards").mkdir(parents=True, exist_ok=True)
    stale = sorted(f.name for f in (out / "shards").glob("*.u16"))
    if stale:
        print(f"note: {out / 'shards'} already holds {len(stale)} shard files; shards this build does not write stay "
              f"as they were (nothing is deleted): build into an empty --out")
    stats = {"seed": args.seed, "val_frac": args.val_frac, "jaccard": args.jaccard, "templated": not args.no_templated,
             "source": {"openai/gsm8k": GSM8K_REV, "files": ["main/train", "socratic/train", "main/test", "socratic/test"]}}

    tok = BPE.load(args.tokenizer)
    assert tok.eos_id == EOS and tok.vocab_size == 32768, (tok.eos_id, tok.vocab_size)
    assert tok.digits, "the digit tokenizer is expected (data/multi32k_digits.json)"

    main_rows, soc_rows = read_rows(args.raw, "main", "train"), read_rows(args.raw, "socratic", "train")
    test_q, test_sigs = english_eval_questions(args.raw)
    stats["rows"] = {"main_train": len(main_rows), "socratic_train": len(soc_rows), "eval_questions": len(set(test_q)),
                     "eval_signatures": len(test_sigs)}
    stats["source"]["eval_sets"] = ["openai/gsm8k main/test, socratic/test", "ai4bharat/indic-gsm8k test (question)",
                                    "therajasekhar/gsm8k-indic hi/test (source_question)", "experiments/reasoning/reasoning_set.jsonl (q)"]
    print(f"gsm8k: {len(main_rows)} main, {len(soc_rows)} socratic train rows, {len(set(test_q))} distinct eval questions, "
          f"{len(test_sigs)} test signatures")

    decon = Decontaminator(test_q, args.jaccard, test_sigs)
    problems = build_problems(main_rows, soc_rows, decon, stats, args.keep_uncomputed_terse)
    d = stats["dropped"]
    print(f"kept {len(problems)} problems; dropped {d['exact']} exact, {d['normalised']} normalised, "
          f"{d['near_duplicate']} near-duplicate (jaccard>={args.jaccard}), {d['13gram']} 13-gram, {d['signature']} signature, {d['non_numeric_final']} non-numeric final, "
          f"{d['no_final_line']} without '####'; terse variant missing for {stats['terse_dropped']}")

    # --- split by problem, then examples ---
    order = list(range(len(problems)))
    rng.shuffle(order)
    n_val = round(args.val_frac * len(problems))
    val_set = set(order[:n_val])
    langs = ("en",) + (() if args.no_templated else TEMPLATED_LANGS)
    examples = {"train": [], "val": []}
    for i, pr in enumerate(problems):
        split = "val" if i in val_set else "train"
        for lang in langs:
            for variant in VARIANTS if lang == "en" else ("terse",):
                lines = pr["lines"][variant]
                if not lines:
                    continue
                examples[split].append({"pid": pr["pid"], "variant": variant, "lang": lang,
                                        "templated": lang in TEMPLATED_LANGS,
                                        "text": make_text(lang, pr["question"], lines, pr["final"])})
    for split in examples:
        rng.shuffle(examples[split])
    stats["problems"] = {"kept": len(problems), "train": len(problems) - n_val, "val": n_val}
    print(f"{len(examples['train'])} train / {len(examples['val'])} val examples from "
          f"{len(problems) - n_val} / {n_val} problems  ({time.time() - t0:.0f}s)", flush=True)

    # --- encode, verify each example, write ---
    groups = {}                                   # (split, lang_variant) -> list of arrays, in stream order
    group_texts = defaultdict(list)
    n_bytes = Counter()
    index_lines = []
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
            key = f"{ex['lang']}_{ex['variant']}"
            groups.setdefault((split, key), []).append(arr)
            group_texts[(split, key)].append(ex["text"])
            n_bytes[split] += len(ex["text"].encode("utf-8"))
            index_lines.append(json.dumps({"split": split, "start": pos, "n": len(arr), "pid": ex["pid"],
                                           "variant": ex["variant"], "lang": ex["lang"], "templated": ex["templated"]},
                                          ensure_ascii=False))
            pos += len(arr)
    print(f"encoded and checked {sum(len(e) for e in examples.values())} examples: every one decodes back to its "
          f"text and ends 'Answer: N' + EOS {EOS}  ({time.time() - t0:.0f}s)", flush=True)

    streams, sources, shards = {}, {}, []
    for split, exs in examples.items():
        arr = np.concatenate([np.asarray([EOS], np.uint16)] + [e["ids"] for e in exs]) if exs else np.asarray([EOS], np.uint16)
        arr.tofile(out / f"{split}.u16")
        streams[split] = arr
    for (split, key), arrays in sorted(groups.items()):
        lang, variant = key.split("_", 1)
        path = out / "shards" / f"{split}.{key}.u16"
        np.concatenate(arrays).tofile(path)
        n_tok = int(sum(len(a) for a in arrays))
        shards.append({"path": f"shards/{path.name}", "split": split, "lang": lang, "variant": variant,
                       "templated": lang in TEMPLATED_LANGS, "examples": len(arrays), "tokens": n_tok,
                       "mean_tokens": round(n_tok / len(arrays), 1)})
        src = sources.setdefault(key, {"lang": lang, "variant": variant, "templated": lang in TEMPLATED_LANGS})
        src[f"{split}_tokens"], src[f"{split}_examples"] = n_tok, len(arrays)
    (out / "index.jsonl").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    train, val = streams["train"], streams["val"]
    bpt = (n_bytes["train"] + n_bytes["val"]) / (len(train) + len(val))
    meta = {"format": "uint16", "vocab_size": 32768, "eos_id": EOS, "tokenizer": "data/multi32k_digits.json",
            "train": "train.u16", "val": "val.u16", "train_tokens": int(len(train)), "val_tokens": int(len(val)),
            "bytes_per_token": round(bpt, 3), "sources": sources, "shards": shards, "seed": args.seed,
            "val_frac": args.val_frac, "templated": not args.no_templated,
            "templated_note": "lang hi/hl examples are English GSM8K problems with Hindi/Hinglish frame words only; "
                              "drop the shards or index rows with templated=true to exclude them",
            "index": "index.jsonl", "built_by": "experiments/pilot_math/build_worked_v2.py",
            "downloads": {"openai/gsm8k": GSM8K_REV}}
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
        head = mm[:200].tolist()
        got = b"".join(tok.vocab.get(i, b"") for i in head)             # EOS decodes to nothing, as in BPE.decode
        want = "".join(group_texts[(split, key)]).encode("utf-8")
        ok = want.startswith(got) and len(got) > 0
        shard_checks.append({"shard": f"{split}.{key}", "tokens_decoded": len(head), "prefix_match": ok,
                             "decoded_head": tok.decode_complete(head)[:120]})
        assert ok, f"shard {split}.{key}: decoded head is not a prefix of its text"
    verification["shard_head_checks"] = shard_checks
    verification["examples_round_trip_ok"] = sum(len(e) for e in examples.values())
    verification["every_example_ends_answer_line_then_eos"] = True

    # --- samples: decoded back from train.u16 through index.jsonl ---
    index = [json.loads(l) for l in index_lines]
    train_index = [r for r in index if r["split"] == "train"]
    by_key = defaultdict(list)
    for r in train_index:
        by_key[f"{r['lang']}_{r['variant']}"].append(r)
    picks = [rng.choice(by_key[k]) for k in sorted(by_key)]
    while len(picks) < 5 and train_index:
        picks.append(rng.choice(train_index))
    picks = picks[:5]
    lines = [f"# {len(picks)} examples decoded from {out / 'train.u16'} via index.jsonl; "
             f"[EOS {EOS}] marks the end-of-text token that closes every example.\n"]
    for r in picks:
        ids = train[r["start"]:r["start"] + r["n"]]
        assert ids[-1] == EOS
        lines.append(f"## pid={r['pid']} variant={r['variant']} lang={r['lang']} templated={r['templated']} "
                     f"tokens={r['n']} offset={r['start']}\n{tok.decode(ids[:-1].tolist())}\n[EOS {EOS}]\n")
    (out / "samples.txt").write_text("\n".join(lines), encoding="utf-8")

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
    (out / "worked_v2_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"train {len(train) / 1e6:.2f}M, val {len(val) / 1e6:.2f}M tokens, {bpt:.3f} bytes/token, "
          f"mean {stats['mean_tokens_per_example']} tokens/example -> {out}  ({time.time() - t0:.0f}s)")
    for s in shards:
        print(f"  {s['path']:32s} {s['examples']:6d} examples {s['tokens'] / 1e6:6.2f}M tokens  mean {s['mean_tokens']}"
              f"{'  templated' if s['templated'] else ''}")
    for c in shard_checks:
        print(f"  shard head check {c['shard']}: prefix match {c['prefix_match']}")


if __name__ == "__main__":
    main()
