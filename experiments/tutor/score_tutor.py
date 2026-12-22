"""Score a study-tutor checkpoint on the private tutor evals (data/edtech/eval_private/*.jsonl).

Each question is asked the way the tutor data was trained (anulm.data.make_qa.PROMPTS by the row's
language: "प्रश्न: {q}\\nउत्तर:" or "Question: {q}\\nAnswer:"), decoded greedily (max 200 new tokens by
default, serve.py's loop guard on). --calc decodes with calculator steps as run_eval.py --calc does: the
model writes "<<12 * 3=", the calculator writes "36>>", the model goes on.

Scores, overall and per set, subject, language, level and board:
  acc       must-match accuracy: every `must` group has one alternative in the answer
            (numbers compared as numbers: 0.5 = 1/2, 5,736 = 5736, Devanagari digits read)
  marks     the same, weighted by each item's marks
  partial   share of must groups matched (partial credit, for spotting near misses)
  lang_ok   answer in the question's script: a Hindi question answered mostly in Devanagari, an English
            one mostly in Latin letters (items with script "any", language questions asked in the other
            language, are skipped)
  unsure    the answer says it is not sure ("I'm not sure", "मुझे नहीं पता", ...)
  words     average answer length in words (chars too)
Every item's answer is written to --out for review.

    python -X utf8 experiments/tutor/score_tutor.py --ckpt ckpt_agent_multistep_v14.pt \\
        --sets data/edtech/eval_private/tutor_eval_c6_v1.jsonl data/edtech/eval_private/tutor_eval_v1.jsonl \\
        --out logs/tutor/v14_tutor.json [--calc] [--device cpu] [--limit 5]
    python -X utf8 experiments/tutor/score_tutor.py --report logs/tutor/v13_tutor.json logs/tutor/v14_tutor.json

The checkpoint is loaded as eval_multistep.py loads it (anulm.multimodal.omni_eval.load): an adapter
checkpoint from run_agent_multistep.sh holds the LoRA already merged into ckpt_omni_tools.pt's weights
("model"), so it loads on its own. gpu_guard refuses cuda while a training run holds TRAINING.lock;
--device cpu always runs (2026-12-16, v13 on this PC's CPU: loaded in 4 s, about 3 s an item).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
EVAL_DIR = ROOT / "data" / "edtech" / "eval_private"
DEFAULT_SETS = [EVAL_DIR / "tutor_eval_c6_v1.jsonl", EVAL_DIR / "tutor_eval_v1.jsonl"]

# ------------------------------------------------------------------ text normalising
DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DASHES = re.compile("[-\u2010\u2011\u2012\u2013\u2014]")
_DEVA = "\u0900-\u097f"


def norm_text(s: str) -> str:
    """For word matching: NFKC (₃ -> 3, ² -> 2), case-folded, curly quotes straight, nukta dropped and
    chandrabindu read as anusvara (ज़/ज, हाँ/हां), dashes as spaces, spaces collapsed."""
    t = unicodedata.normalize("NFKC", s or "").casefold()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u093c", "").replace("\u0901", "\u0902")
    t = _DASHES.sub(" ", t)
    return " ".join(t.split())


def norm_num_text(s: str) -> str:
    """For number reading: NFKC, Devanagari digits, the minus sign, the fraction slash, thousands commas."""
    t = unicodedata.normalize("NFKC", s or "").translate(DEV_DIGITS)
    t = t.replace("\u2212", "-").replace("\u2044", "/").replace("\u00f7", "/")
    return re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", t)


_NUM = re.compile(r"(?<![A-Za-z" + _DEVA + r"0-9.])(-?\d+(?:\.\d+)?)(?:\s*/\s*(\d+(?:\.\d+)?))?")
_NUM_ALT = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?")


def numbers(text: str) -> list[Fraction]:
    """Every number written in the text, as exact values: "3/8" is one number (0.375), "5,736" is 5736,
    "−4" is -4; digits glued to letters (cm2, H2O) are not numbers."""
    out = []
    for m in _NUM.finditer(norm_num_text(text)):
        try:
            v = Fraction(m.group(1))
            if m.group(2):
                d = Fraction(m.group(2))
                if d == 0:
                    continue
                v = v / d
        except (ValueError, ZeroDivisionError):
            continue
        out.append(v)
    return out


def numeric_alt(alt: str):
    """(value, decimals) when the alternative is a plain number ("12", "-3", "0.45", "3/8"), else None."""
    a = norm_num_text(alt).strip()
    if not _NUM_ALT.fullmatch(a):
        return None
    if "/" in a:
        n, d = a.split("/")
        if Fraction(d) == 0:
            return None
        return Fraction(n) / Fraction(d), 0
    dec = len(a.split(".")[1]) if "." in a else 0
    return Fraction(a), dec


def number_matches(value: Fraction, dec: int, found: list[Fraction]) -> bool:
    """Equal as numbers; an alternative written with decimals also takes an answer that rounds or truncates
    to it (alternative 0.45 takes 0.4545...; 51.9 takes 51.96)."""
    for v in found:
        if v == value:
            return True
        if dec:
            step = Fraction(1, 10 ** dec)
            if abs(v - value) <= step / 2 or (value <= v < value + step if value >= 0 else value - step < v <= value):
                return True
    return False


def _is_deva(ch: str) -> bool:
    return "\u0900" <= ch <= "\u097f"


def text_matches(alt: str, answer_norm: str) -> bool:
    """The alternative appears in the (normalised) answer, starting a word: "conduct" takes "conductor",
    "रेत" takes "रेत में". A short alternative (one or two letters: "an", "we", "C", "दो") must be a whole
    word, so "दो" does not match inside "दोहा"."""
    a = norm_text(alt)
    if not a:
        return False
    pat = r"\s+".join(re.escape(w) for w in a.split())
    left = _DEVA if _is_deva(a[0]) else "a-z0-9"
    pat = rf"(?<![{left}]){pat}"
    if len(a) <= 2:                    # a letter may not follow; a digit may ("4h" takes "4H2O")
        right = _DEVA if _is_deva(a[-1]) else "a-z"
        pat += rf"(?![{right}])"
    return re.search(pat, answer_norm) is not None


def alt_matches(alt: str, answer: str, found: list[Fraction] | None = None, answer_norm: str | None = None) -> bool:
    na = numeric_alt(alt)
    if na is not None:
        return number_matches(na[0], na[1], numbers(answer) if found is None else found)
    return text_matches(alt, norm_text(answer) if answer_norm is None else answer_norm)


def must_hits(must: list[list[str]], answer: str) -> list[bool]:
    """One bool per must group: does any alternative of the group appear in the answer."""
    found, an = numbers(answer), norm_text(answer)
    return [any(alt_matches(a, answer, found, an) for a in group) for group in must]


# ------------------------------------------------------------------ language, hedging, length
_LATIN_WORD = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{3,}(?![A-Za-z0-9])")


def deva_share(text: str) -> float | None:
    """Devanagari letters / (Devanagari + Latin letters); None when the text has neither. Latin letters
    count only in words of three or more letters, so units and formulas ("7 cm", "3 A", "C2H5OH") are
    no language."""
    t = unicodedata.normalize("NFKC", text)
    deva = sum(1 for c in t if _is_deva(c) and not ("\u0964" <= c <= "\u096f"))  # not danda, digits
    latin = sum(len(w) for w in _LATIN_WORD.findall(t))
    return None if deva + latin == 0 else deva / (deva + latin)


def expected_script(row: dict) -> str:
    return row.get("script") or ("deva" if row.get("lang") == "hi" else "latin")


def lang_ok(row: dict, answer: str) -> bool | None:
    """True when the answer is mostly in the question's script; None for items that are not checked."""
    want = expected_script(row)
    if want == "any":
        return None
    if not answer.strip():
        return False
    share = deva_share(answer)
    if share is None:                  # a number or a formula alone ("47", "7 cm") is in no language
        return True
    return share >= 0.5 if want == "deva" else share < 0.5


# First-person hedges only: "हम पक्का नहीं जानते कि ..." inside an explanation is not the tutor being unsure.
_UNSURE = re.compile("|".join([
    r"\b(?:i'm|i am|im) not (?:really |quite |completely |fully |100% )?(?:sure|certain)\b", r"\bnot sure\b",
    r"\bunsure\b", r"\bi (?:do not|don't|dont) know\b", r"\bi (?:cannot|can't) (?:say|answer|tell) for sure\b",
    r"मुझे (?:ठीक से |सही से |पूरी तरह |इसका |इसके बारे में )?(?:नहीं पता|पता नहीं)",
    r"मुझे (?:पक्का|पक्की|पक्के|निश्चित|यकीन|विश्वास)\S* नहीं",
    r"मैं (?:पक्का |पक्के तौर पर |निश्चित रूप से |ठीक से )?नहीं (?:जानता|जानती|कह सकता|कह सकती)",
    r"मैं (?:पक्का|पक्की|निश्चित) नहीं",
]))


def says_unsure(answer: str) -> bool:
    return _UNSURE.search(norm_text(answer)) is not None


# ------------------------------------------------------------------ one item, many items
def score_item(row: dict, answer: str) -> dict:
    hits = must_hits(row.get("must") or [], answer)
    return {"ok": bool(hits) and all(hits), "groups": hits,
            "partial": (sum(hits) / len(hits)) if hits else 0.0,
            "lang_ok": lang_ok(row, answer), "unsure": says_unsure(answer),
            "chars": len(answer.strip()), "words": len(answer.split())}


def summarize(items: list[dict]) -> dict:
    """Totals for a list of scored items (score_item's fields plus marks)."""
    n = len(items)
    if not n:
        return {"n": 0}
    marks = sum(i.get("marks") or 1 for i in items)
    checked = [i for i in items if i["lang_ok"] is not None]
    pct = lambda x: round(100.0 * x, 1)                                  # noqa: E731
    return {"n": n,
            "acc": pct(sum(i["ok"] for i in items) / n),
            "marks": pct(sum((i.get("marks") or 1) for i in items if i["ok"]) / marks),
            "partial": pct(sum(i["partial"] for i in items) / n),
            "lang_ok": pct(sum(i["lang_ok"] for i in checked) / len(checked)) if checked else None,
            "lang_checked": len(checked),
            "unsure": pct(sum(i["unsure"] for i in items) / n),
            "words": round(sum(i["words"] for i in items) / n, 1),
            "chars": round(sum(i["chars"] for i in items) / n, 1)}


GROUPS = ("set", "subject", "lang", "level", "board")


def summary(items: list[dict]) -> dict:
    out = {"all": summarize(items)}
    for g in GROUPS:
        by = defaultdict(list)
        for i in items:
            if i.get(g) is not None:
                by[str(i[g])].append(i)
        if by:
            out["by_" + g] = {k: summarize(v) for k, v in sorted(by.items())}
    return out


def load_sets(paths) -> list[dict]:
    rows = []
    for p in paths:
        p = Path(p)
        for line in open(p, encoding="utf-8"):
            if line.strip():
                rows.append({**json.loads(line), "set": p.stem})
    return rows


# ------------------------------------------------------------------ asking
def prompt_for(row: dict) -> str:
    """The training prompt for the row's language (make_qa.PROMPTS; Devanagari in the question decides
    when the row has no lang)."""
    from anulm.data.make_qa import PROMPTS, template_for
    lang = row.get("lang")
    t = PROMPTS[lang] if lang in ("hi", "en", "rc-en", "rc-hi") else template_for(row["question"])   # rc-*: passages, then the question
    return t.format(q=row["question"].strip())


def make_ask(complete, max_new: int = 200, calc: bool = False, count=None):
    """ask(row) -> answer text. complete(text, n) continues text greedily by at most n tokens (EOS ends it).
    With calc the answer is decoded in calculator steps (anulm.inference.calc_steps.generate); count(text),
    the number of tokens in a text, keeps all steps together within max_new (without it each step may use
    max_new)."""
    def ask(row):
        prompt = prompt_for(row)
        if not calc:
            return complete(prompt, max_new).strip()
        from anulm.inference import calc_steps
        base = count(prompt) if count else 0

        def cont(text):
            left = max_new - (count(text) - base) if count else max_new
            return complete(text, max(8, left))
        return calc_steps.generate(cont, prompt).strip()
    return ask


def load_model(ckpt: str, device: str):
    """complete(text, n) and count(text) for a checkpoint, loaded as eval_multistep.py does."""
    import torch
    from anulm.inference.repeat_guard import MAX_REPEAT_NGRAM, MAX_SAME_RUN, RepeatGuard
    from anulm.multimodal.omni_eval import load
    path = ckpt if Path(ckpt).is_absolute() else str(ROOT / ckpt)
    m, tok, tv = load(path, device)

    @torch.no_grad()
    def complete(text: str, n: int) -> str:
        # omni_eval.greedy without its final strip(): calculator steps continue the text as written
        ids = torch.tensor([tok.encode(text)[-(m.cfg.block_size - n):]], device=device)
        guard, out = RepeatGuard(MAX_SAME_RUN, MAX_REPEAT_NGRAM), []
        for _ in range(n):
            logits, _ = m(ids)
            t = int(logits[0, -1, :tv].argmax())
            if t == tok.eos_id:
                break
            out.append(t)
            if guard.push(t):
                break
            ids = torch.cat([ids, torch.tensor([[t]], device=device)], 1)
        return tok.decode(out)

    return complete, (lambda text: len(tok.encode(text)))


def run(rows: list[dict], ask, out: Path | None = None, meta: dict | None = None, log=print) -> dict:
    """Ask every row, score it, write {meta, summary, items} to out after each item (a crash keeps the
    answers so far)."""
    items = []
    res = {}
    for r in rows:
        t = time.time()
        answer = ask(r)
        s = score_item(r, answer)
        items.append({"key": f"{r['set']}:{r['id']}", "id": r["id"], "set": r["set"], "subject": r.get("subject"),
                      "lang": r.get("lang"), "level": r.get("level"), "board": r.get("board"),
                      "marks": r.get("marks") or 1, "question": r["question"], "reference": r.get("answer"),
                      "must": r.get("must"), "output": answer, **s, "seconds": round(time.time() - t, 2)})
        if log:
            log(("OK " if s["ok"] else "XX ") + f"{r['id']:<7} " + answer[:90].replace("\n", " "))
        res = {**(meta or {}), "summary": summary(items), "items": items}
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------ comparison table
def report(paths) -> str:
    """A markdown table comparing result files (score_tutor.py --out) column by column."""
    res = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    names = [Path(r.get("ckpt") or p).stem + (" +calc" if r.get("calc") else "") for r, p in zip(res, paths)]
    sums = [r["summary"] for r in res]
    fmt = lambda v: "–" if v is None else (f"{v:.1f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| measure | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, label in (("n", "items"), ("acc", "must-match acc %"), ("marks", "marks-weighted %"),
                     ("partial", "groups matched %"), ("lang_ok", "answer language ok %"),
                     ("unsure", "says not sure %"), ("words", "avg words"), ("chars", "avg chars")):
        lines.append(f"| {label} | " + " | ".join(fmt(s["all"].get(k)) for s in sums) + " |")
    for g in GROUPS:
        keys = sorted({k for s in sums for k in s.get("by_" + g, {})})
        if len(keys) < 2 and g in ("set", "board"):
            continue
        for k in keys:
            cells = []
            for s in sums:
                v = s.get("by_" + g, {}).get(k)
                cells.append("–" if not v else f"{v['acc']:.1f} ({v['n']})")
            lines.append(f"| acc {g}={k} | " + " | ".join(cells) + " |")
    if len(res) > 1:
        first = {i["key"]: i["ok"] for i in res[0]["items"]}
        cells = ["–"]
        for r in res[1:]:
            now = {i["key"]: i["ok"] for i in r["items"]}
            both = first.keys() & now.keys()
            gain = sum(now[k] and not first[k] for k in both)
            lost = sum(first[k] and not now[k] for k in both)
            cells.append(f"+{gain} / -{lost} of {len(both)}")
        lines.append("| vs first: right now / was right | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="checkpoint to score (adapter checkpoints carry merged weights)")
    ap.add_argument("--sets", nargs="+", default=[str(p) for p in DEFAULT_SETS])
    ap.add_argument("--out", help="result json (summary and every item's answer)")
    ap.add_argument("--device", help="cuda or cpu (default cuda when free, refused while training holds it)")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--calc", action="store_true", help="calculator-step decoding (<<expr=value>>), as run_eval.py --calc")
    ap.add_argument("--limit", type=int, default=0, help="first N items of each set only (smoke test)")
    ap.add_argument("--report", nargs="+", metavar="RESULT_JSON", help="print a comparison table of result files")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    if a.report:
        print(report(a.report))
        return 0
    if not a.ckpt or not a.out:
        ap.error("--ckpt and --out are needed (or --report)")
    rows = []
    for s in a.sets:
        rs = load_sets([s])
        rows += rs[: a.limit] if a.limit else rs
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
    import gpu_guard
    gpu_guard.check(device)                   # no GPU eval beside a training run
    t0 = time.time()
    complete, count = load_model(a.ckpt, device)
    print(f"loaded {a.ckpt} on {device} in {time.time() - t0:.0f} s; {len(rows)} items", flush=True)
    meta = {"ckpt": a.ckpt, "sets": [str(s) for s in a.sets], "calc": a.calc, "max_new": a.max_new,
            "device": device, "limit": a.limit}
    res = run(rows, make_ask(complete, a.max_new, a.calc, count), Path(a.out), meta)
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"ckpt": a.ckpt, **res["summary"]["all"]}, ensure_ascii=False))
    print(report([a.out]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
