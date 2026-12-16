"""Checks original study Q&A rows against edtech/qa/QA_SPEC.md.

    python -X utf8 edtech/qa/check_qa.py edtech/qa/class6/maths.jsonl [more.jsonl ...] [--full] [--no-eval] [--quiet]

--full     every topic of each subject in the files needs 8+ rows per language and the required kinds
--no-eval  skip the eval-overlap and copy checks (faster while writing; never for the final check)
--quiet    print only problems and the totals

Prints every error and warning, then counts by chapter, kind, language and difficulty. Exits 1 on any error.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import glob
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from anulm.inference.calc_steps import evaluate        # noqa: E402
from anulm.data.licences import check_rows, sources    # noqa: E402

SYLLABUS = ROOT / "edtech" / "syllabus" / "cbse_class6.json"
CAMBRIDGE = ROOT / "edtech" / "syllabus" / "cambridge_stage7.json"
OPEN_DIR = ROOT / "data" / "edtech" / "open"

FIELDS = {"id", "question", "answer", "lang", "src", "subject", "class", "chapter_no", "topic_id", "kind",
          "board", "options", "steps", "difficulty"}
REQUIRED = FIELDS - {"options", "steps"}
KINDS = {"explain", "concept", "mcq", "fill", "short", "long", "numeric", "worked", "misconception",
         "real_life", "hots"}
LONG_KINDS = {"worked", "long", "hots"}
CODES = {"maths": "mat", "science": "sci", "social": "sst", "english": "eng", "hindi": "hin"}
MIN_PER_TOPIC = 8
NEAR_DUP = 0.9
EVAL_RUN = 8          # shared word run with an eval item -> error
COPY_RUN = 12         # shared word run with non-CC text under data/edtech/open -> error

# Eval and test sets (CLAUDE.md "Never train or select on an eval or test set") + the private tutor eval.
EVAL_GLOBS = [
    "data/omni/multistep_test.jsonl", "data/omni/multistep_reworded_test.jsonl",
    "data/omni/multistep_reworded_fresh_s41.jsonl", "data/omni/multiquery_eval_*.jsonl",
    "data/omni/*_test.jsonl", "data/omni/*_test.*.jsonl", "data/omni/*_test_*.jsonl",
    "data/*_test.jsonl", "data/*/*_test.jsonl", "data/*/*/*_test.jsonl",
    "experiments/reasoning/reasoning_set.jsonl",
    "data/edtech/eval_private/*.jsonl", "data/edtech/eval_private/**/*.jsonl",
    "mobile/eval/*.jsonl", "mobile/eval/**/*.jsonl",
    "golden/*.jsonl", "golden/**/*.jsonl",
]

DEV_LETTER = re.compile(r"[ऀ-ॣॱ-ॿ]")
DEV_DIGIT = re.compile(r"[०-९]")
STEP = re.compile(r"<<((?:(?!<<|>>)[^=])+?)=([^<>=]*)>>")     # also <<a > b=yes>>


# ------------------------------------------------------------------ text helpers
class _Fold(dict):
    """str.translate table built on demand: punctuation and symbols (and danda) -> space, the rest kept."""
    def __missing__(self, code: int) -> str:
        c = chr(code)
        v = " " if unicodedata.category(c)[0] in "PS" or c in "।॥" else c
        self[code] = v
        return v


_FOLD = _Fold()


def norm(s: str) -> str:
    """Lower case, punctuation and symbols -> space (Devanagari vowel signs kept), spaces folded."""
    s = unicodedata.normalize("NFC", s).lower().translate(_FOLD)
    return re.sub(r"\s+", " ", s).strip()


def words(s: str) -> list[str]:
    return norm(s).split()


def runs(ws: list[str], n: int) -> set[tuple]:
    """Word runs of length n that have at least 3 words with letters (a run of numbers like 1 2 3 4 ... is no
    sign of copying)."""
    lettered = [0]
    for w in ws:
        lettered.append(lettered[-1] + (1 if any(c.isalpha() for c in w) else 0))
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1) if lettered[i + n] - lettered[i] >= 3}


def found_runs(ws: list[str], n: int, idx: dict, firsts: set):
    """The runs of idx (built by row_runs) that occur in ws; only windows starting with a known first word
    are looked at, so big texts stream through quickly."""
    for i in range(len(ws) - n + 1):
        if ws[i] in firsts:
            g = tuple(ws[i:i + n])
            if g in idx:
                yield g


def letters(s: str) -> list[str]:
    return [c for c in s if unicodedata.category(c).startswith("L")
            or ("ऀ" <= c <= "ॿ" and unicodedata.category(c).startswith("M"))]


def dev_share(s: str) -> float:
    ls = letters(s)
    return sum(1 for c in ls if DEV_LETTER.match(c)) / len(ls) if ls else 0.0


# ------------------------------------------------------------------ arithmetic
def _plain(s: str) -> str:
    return (s.replace("−", "-").replace("×", "*").replace("÷", "/").replace(" ", " ")
            .replace(" ", " "))


def _value(e: str):
    e = e.strip()
    if not re.fullmatch(r"[\d\s.+\-*/()]+", e) or not re.search(r"\d", e):
        return None
    e = re.sub(r"\b(\d+) +(\d+/\d+)\b", r"(\1 + \2)", e)    # mixed number "2 3/4" is 2 + 3/4
    try:
        return float(eval(e, {"__builtins__": {}}, {}))     # only digits, spaces and + - * / ( ) . reach here
    except Exception:
        return None


def chain_errors(text: str) -> list[str]:
    """Plain 'a op b = c = d' chains in text whose parts are not all equal."""
    t = _plain(STEP.sub(" ; ", text))
    t = re.sub(r"\.(\s)", r" |\1", t)       # a full stop then a space ends a sentence (3.5 stays)
    bad = []
    for m in re.finditer(r"-?[\d(][\d\s.+\-*/()]*(?:=[\d\s.+\-*/()]+)+", t):
        span = m.group(0).rstrip()
        # left context: a letter or comma stuck to the number ("2x", "1,200"), or an operator, ':' or '°'
        # before it, means the chain starts inside something else ("2x + 3 = 7", "4:30 = ..."): not checked
        j = m.start() - 1
        if j >= 0 and (t[j].isalpha() or t[j] in ",." or unicodedata.category(t[j]).startswith("M")):
            continue
        while j >= 0 and t[j] == " ":
            j -= 1
        if j >= 0 and t[j] in "°:%'/*+-^₹$_":
            continue
        k = m.start() + len(span)
        while k < len(t) and t[k] == " ":
            k += 1
        nxt = t[k] if k < len(t) else ""
        parts = [p.strip() for p in span.split("=")]
        if len(parts) < 2 or any(not p for p in parts):
            continue
        if (nxt and nxt in "°%/^") or (nxt and nxt.isalpha() and len(parts) == 2
                                        and not re.search(r"[+\-*/]", parts[0])):
            continue          # "90 = 90°", "1 = 100 cm" and the like: not a sum
        vals = [_value(p) for p in parts]
        if any(v is None for v in vals):
            continue
        if any(abs(v - vals[0]) > 1e-9 * max(1, abs(vals[0])) for v in vals):
            bad.append(f"'{span}': parts are {', '.join(f'{v:g}' for v in vals)}")
    return bad


def step_errors(text: str) -> list[str]:
    bad = []
    if text.count("<<") != text.count(">>"):
        bad.append("unbalanced << >>")
    for m in STEP.finditer(text):
        expr, got = m.group(1), m.group(2).strip()
        try:
            want = evaluate(expr)
        except Exception as e:    # noqa: BLE001
            bad.append(f"<<{expr}={got}>> is not a step the calculator reads ({e})")
            continue
        if want != got:
            bad.append(f"<<{expr}={got}>> but the calculator gives {want}")
    return bad


# ------------------------------------------------------------------ syllabus
def load_topics():
    cb = json.loads(SYLLABUS.read_text(encoding="utf-8"))
    cam = json.loads(CAMBRIDGE.read_text(encoding="utf-8"))
    topics = {}            # id -> (subject, chapter_no)
    by_subject = collections.defaultdict(list)
    for s in cb["subjects"]:
        for c in s["chapters"]:
            for t in c["topics"]:
                topics[t["id"]] = (s["subject"], c["chapter_no"])
                by_subject[s["subject"]].append(t["id"])
    mapped, cam_only = set(), {}
    for s in cam["subjects"]:
        for t in s["topics"]:
            if t["cbse"] == "extra":
                cam_only[t["id"]] = s["subject"]
            else:
                mapped.update(t["cbse"])
    return topics, by_subject, mapped, cam_only


# ------------------------------------------------------------------ eval / copy sets
def eval_strings() -> tuple[list[str], list[str]]:
    files = sorted({f for g in EVAL_GLOBS for f in glob.glob(str(ROOT / g), recursive=True) if Path(f).is_file()})
    out = set()

    def walk(v):
        if isinstance(v, str):
            for part in v.split("\n"):
                if len(part) >= 8 and not re.search(r"\.(jpg|jpeg|png|wav|flac|mp3|pte|pt)$", part):
                    out.add(part)
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    for f in files:
        try:
            for line in open(f, encoding="utf-8"):
                line = line.strip()
                if line:
                    try:
                        walk(json.loads(line))
                    except json.JSONDecodeError:
                        walk(line)
        except (OSError, UnicodeDecodeError):
            continue
    return sorted(out), [str(Path(f).relative_to(ROOT)) for f in files]


def folder_licence(name: str) -> str:
    """The licence of data/edtech/open/<name>/: a manifest source whose id is or starts with the folder name,
    else an 'avoid' entry that names it ("OpenStax (CC BY-NC-SA)"), else unknown."""
    man = json.loads((ROOT / "edtech" / "licences.json").read_text(encoding="utf-8"))
    n = name.lower()
    for s in man["sources"]:
        if s["id"] == n or s["id"].startswith(n + "_") or s["id"].endswith("_" + n):
            return s.get("licence", "")
    for a in man.get("avoid", []):
        if a.lower().startswith(n):
            m = re.search(r"\(([^)]*)\)", a)
            return m.group(1) if m else ""
    return ""


def is_cc(licence: str) -> bool:
    u = licence.upper()
    return u.startswith("CC") or " CC" in u or "/CC" in u


def open_files():
    """Files under data/edtech/open/<folder>/ as (folder, is_cc, path), read one at a time by the caller
    (the folder holds hundreds of MB, so it is never loaded whole)."""
    if not OPEN_DIR.exists():
        return
    lic = {}
    for f in sorted(OPEN_DIR.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in {".txt", ".jsonl", ".json", ".md", ".csv", ".tsv", ".html"}:
            continue
        top = f.relative_to(OPEN_DIR).parts[0] if len(f.relative_to(OPEN_DIR).parts) > 1 else "(top)"
        if top not in lic:
            lic[top] = is_cc(folder_licence(top))
        yield top, lic[top], f


def row_runs(rows: list[dict], n: int) -> dict:
    """{n-word run: {(row id, field)}} for the question and answer of every row (the small side)."""
    idx = collections.defaultdict(set)
    for r in rows:
        for fld in ("question", "answer"):
            for g in runs(words(r.get(fld, "")), n):
                idx[g].add((r.get("id"), fld))
    return idx


# ------------------------------------------------------------------ the check
def check(rows: list[tuple[str, int, dict]], full: bool, with_eval: bool, quiet: bool) -> int:
    topics, by_subject, mapped, cam_only = load_topics()
    err: list[str] = []
    warn: list[str] = []
    ids = collections.Counter(r.get("id") for _, _, r in rows)

    def E(where, msg):
        err.append(f"{where}: {msg}")

    for f, ln, r in rows:
        w = f"{Path(f).name}:{ln} {r.get('id', '?')}"
        extra = set(r) - FIELDS
        miss = REQUIRED - set(r)
        if extra:
            E(w, f"unknown fields {sorted(extra)}")
        if miss:
            E(w, f"missing fields {sorted(miss)}")
            continue
        q, a, lang, subj, kind = r["question"], r["answer"], r["lang"], r["subject"], r["kind"]
        if not all(isinstance(x, str) for x in (q, a, lang, subj, kind, r["id"], r["topic_id"], r["board"])):
            E(w, "question, answer, lang, subject, kind, id, topic_id and board must be strings")
            continue
        if r["src"] != "anulm_written":
            E(w, f"src must be anulm_written, not {r['src']!r}")
        if r["class"] != 6:
            E(w, "class must be 6")
        if lang not in ("hi", "en"):
            E(w, f"lang {lang!r}")
        if subj not in CODES:
            E(w, f"subject {subj!r}")
            continue
        if kind not in KINDS:
            E(w, f"kind {kind!r}")
        if r["difficulty"] not in (1, 2, 3):
            E(w, f"difficulty {r['difficulty']!r}")
        if ids[r["id"]] > 1:
            E(w, "id is not unique")
        # topic, chapter, board, id
        tid, ch, board = r["topic_id"], r["chapter_no"], r["board"]
        code = CODES[subj]
        if tid in topics:
            ts, tc = topics[tid]
            if ts != subj:
                E(w, f"topic {tid} belongs to {ts}, not {subj}")
            if tc != ch:
                E(w, f"topic {tid} is in chapter {tc}, not {ch}")
            if board not in ("cbse", "both"):
                E(w, f"board {board!r} on a CBSE topic (cbse or both)")
            if board == "both" and tid not in mapped:
                E(w, f"board both, but no Cambridge Stage 7 topic maps to {tid}")
            want = f"{code}6_{lang}_{tid.split('.')[1]}_{tid.split('.')[2]}_"
        elif tid in cam_only:
            if cam_only[tid] != subj:
                E(w, f"Cambridge topic {tid} is {cam_only[tid]}, not {subj}")
            if ch != 0 or board != "cambridge":
                E(w, "a Cambridge-only topic needs chapter_no 0 and board cambridge")
            want = f"{code}6_{lang}_cam_{tid.split('.')[-1]}_"
        else:
            E(w, f"topic_id {tid!r} is not in the syllabus maps")
            want = None
        if want and not re.fullmatch(re.escape(want) + r"\d{2,3}", r["id"]):
            E(w, f"id should look like {want}NN")
        # language
        share = dev_share(q + " " + a + " " + " ".join(r.get("options") or []))
        if lang == "hi":
            need = 0.15 if subj == "english" else 0.6
            if share < need:
                E(w, f"hi row is only {share:.0%} Devanagari letters (need {need:.0%})")
        elif lang == "en" and subj != "hindi" and share > 0.02:
            E(w, f"en row has {share:.0%} Devanagari letters")
        if subj == "maths" and DEV_DIGIT.search(q + a + "".join(r.get("steps") or [])):
            E(w, "use digits 0-9, not Devanagari digits")
        # lengths
        if not 15 <= len(q) <= 500:
            E(w, f"question length {len(q)} (15-500)")
        amax = 1200 if kind in LONG_KINDS else 700
        if not 20 <= len(a) <= amax:
            E(w, f"answer length {len(a)} (20-{amax})")
        if re.search(r"(^|\n)\s*(#|\*\*|- )", a):
            E(w, "no markdown in answers")
        # kinds
        if kind == "fill" and q.count("____") != 1:
            E(w, "fill question needs ____ exactly once")
        opts = r.get("options")
        if kind == "mcq":
            if not (isinstance(opts, list) and 3 <= len(opts) <= 4 and all(isinstance(o, str) and o.strip() for o in opts)):
                E(w, "mcq needs 3-4 options")
            elif len({" ".join(o.casefold().split()) for o in opts}) != len(opts):   # keep signs: 2 and −2 differ
                E(w, "mcq options are not distinct")
            else:
                hit = [o for o in opts if a.startswith(o) and (len(a) == len(o) or not a[len(o)].isalnum())]
                if len(hit) != 1:
                    E(w, f"mcq answer must start with exactly one option (found {len(hit)})")
        elif opts is not None:
            E(w, "options only on mcq rows")
        steps = r.get("steps")
        if steps is not None:
            if not (isinstance(steps, list) and steps and len(steps) <= 12
                    and all(isinstance(s, str) and 0 < len(s) <= 120 for s in steps)):
                E(w, "steps: 1-12 strings of at most 120 characters")
                steps = []
            elif any("<<" in s for s in steps):
                E(w, "steps are plain lines, no << >>")
        # arithmetic
        for msg in step_errors(a) + step_errors(q):
            E(w, msg)
        for msg in chain_errors(a) + chain_errors(q):
            E(w, msg)
        if steps:
            # a step line may continue the one before ("= 2 × 24"): join them into one chain
            joined = []
            for s in steps:
                if s.lstrip().startswith("=") and joined:
                    joined[-1] += " " + s.strip()
                else:
                    joined.append(s)
            for s in joined:
                for msg in chain_errors(s):
                    E(w, f"step {msg}")
        if subj == "maths" and kind in ("numeric", "worked") and not STEP.search(a):
            E(w, f"maths {kind} answer needs a <<expr=value>> calculator step")
        if subj == "maths" and kind == "worked" and not steps:
            E(w, "maths worked row needs steps")

    # duplicates within the set (same language)
    good = [r for _, _, r in rows if isinstance(r.get("question"), str) and r.get("lang") in ("hi", "en")]
    seen = {}
    for r in good:
        k = (r["lang"], norm(r["question"]))
        if k in seen:
            E(r.get("id"), f"same question as {seen[k]}")
        else:
            seen[k] = r.get("id")
    for lang in ("hi", "en"):
        rs = [r for r in good if r["lang"] == lang]
        ns = [norm(r["question"]) for r in rs]
        index = collections.defaultdict(set)
        for i, n in enumerate(ns):
            ws = n.split()
            for g in {tuple(ws[k:k + 3]) for k in range(max(1, len(ws) - 2))}:
                index[g].add(i)
        cand = set()
        for g, members in index.items():
            if len(members) > 60:
                continue
            ms = sorted(members)
            for x in range(len(ms)):
                for y in range(x + 1, len(ms)):
                    cand.add((ms[x], ms[y]))
        for i, j in sorted(cand):
            if ns[i] == ns[j]:
                continue
            sm = difflib.SequenceMatcher(None, ns[i], ns[j])
            if sm.real_quick_ratio() >= NEAR_DUP and sm.quick_ratio() >= NEAR_DUP and sm.ratio() >= NEAR_DUP:
                E(rs[j].get("id"), f"near duplicate of {rs[i].get('id')} ({sm.ratio():.2f})")
        masked = collections.defaultdict(list)
        for r, n in zip(rs, ns):
            masked[re.sub(r"\d+", "#", n)].append(r.get("id"))
        for m, group in masked.items():
            if len(group) > 1 and "#" in m:
                warn.append(f"same template, numbers changed: {', '.join(group)}")

    # licence manifest + private eval hashes
    for b in check_rows([r for _, _, r in rows]):
        i = int(b.split(":")[0].split()[1])
        E(rows[i][2].get("id"), b)

    # eval overlap and the copy guard: index the rows' runs, then stream the big side through it
    if with_eval:
        ev, files = eval_strings()
        evn = {norm(e) for e in ev}
        for r in good:
            if norm(r["question"]) in evn:
                E(r.get("id"), "question is in an eval/test set")
        idx = row_runs(good, EVAL_RUN)
        firsts = {g[0] for g in idx}
        hit = {}
        for e in evn:
            for g in found_runs(e.split(), EVAL_RUN, idx, firsts):
                for key in idx.get(g, ()):
                    hit.setdefault(key, g)
        for (rid, fld), g in sorted(hit.items()):
            E(rid, f"{fld} shares an {EVAL_RUN}-word run with an eval/test set: '{' '.join(g)}'")
        if not quiet:
            print(f"eval overlap: {len(good)} rows against {len(ev)} strings from {len(files)} files")
        idx = row_runs(good, COPY_RUN)
        firsts = {g[0] for g in idx}
        hit = {}
        seen = {True: collections.Counter(), False: collections.Counter()}
        for top, cc_ok, f in open_files():
            seen[cc_ok][top] += 1
            try:
                t = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for g in found_runs(words(t), COPY_RUN, idx, firsts):
                for key in idx.get(g, ()):
                    if hit.get(key) is not False:            # a non-CC hit outranks a CC one
                        hit[key] = cc_ok
        for (rid, fld), cc_ok in sorted(hit.items()):
            msg = (f"{fld} shares a {COPY_RUN}-word run with "
                   f"{'CC (needs credit, not our own words)' if cc_ok else 'non-CC'} text in data/edtech/open")
            (warn.append(f"{rid}: {msg}") if cc_ok else E(rid, msg))
        if not quiet:
            if seen[True] or seen[False]:
                print(f"copy guard: data/edtech/open non-CC {sorted(seen[False])} ({sum(seen[False].values())} files), "
                      f"CC {sorted(seen[True])} ({sum(seen[True].values())} files)")
            else:
                print("copy guard: data/edtech/open/ has no files (skipped)")

    # coverage
    by_topic = collections.defaultdict(list)
    for r in good:
        by_topic[(r.get("topic_id"), r["lang"])].append(r)
    subjects = sorted({r.get("subject") for r in good if r.get("subject") in CODES})
    for subj in subjects:
        for tid in by_subject[subj]:
            for lang in ("hi", "en"):
                rs = by_topic.get((tid, lang), [])
                kinds = {r.get("kind") for r in rs}
                need = {"real_life", "misconception"} | ({"worked", "numeric"} if subj == "maths" else set())
                probs = []
                if len(rs) < MIN_PER_TOPIC:
                    probs.append(f"{len(rs)} rows (need {MIN_PER_TOPIC})")
                if need - kinds:
                    probs.append(f"no {', '.join(sorted(need - kinds))}")
                if probs:
                    (err if full else warn).append(f"coverage {tid} {lang}: {'; '.join(probs)}")
                elif {r.get("difficulty") for r in rs} != {1, 2, 3}:
                    warn.append(f"coverage {tid} {lang}: difficulties {sorted({r.get('difficulty') for r in rs})}")

    for e in err:
        print("ERROR", e)
    if not quiet:
        for x in warn[:80]:
            print("warn ", x)
        if len(warn) > 80:
            print(f"warn  ... {len(warn) - 80} more")
        stats([r for _, _, r in rows])
    print(f"{len(rows)} rows, {len(err)} errors, {len(warn)} warnings")
    return 1 if err else 0


def stats(rows):
    def table(key, label):
        c = collections.Counter((key(r), r.get("lang")) for r in rows)
        ks = sorted({k for k, _ in c}, key=lambda k: (str(type(k)), k))
        print(f"\n{label:<14} {'hi':>5} {'en':>5} {'all':>5}")
        for k in ks:
            print(f"{str(k):<14} {c[(k, 'hi')]:>5} {c[(k, 'en')]:>5} {c[(k, 'hi')] + c[(k, 'en')]:>5}")
    table(lambda r: r.get("subject"), "subject")
    table(lambda r: r.get("chapter_no"), "chapter")
    table(lambda r: r.get("kind"), "kind")
    table(lambda r: r.get("difficulty"), "difficulty")
    table(lambda r: r.get("board"), "board")
    print()


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    bad = 0
    for f in a.files:
        for i, line in enumerate(open(f, encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"ERROR {Path(f).name}:{i}: not JSON ({e})")
                bad += 1
                continue
            if not isinstance(r, dict):
                print(f"ERROR {Path(f).name}:{i}: not an object")
                bad += 1
                continue
            rows.append((f, i, r))
    rc = check(rows, a.full, not a.no_eval, a.quiet)
    return 1 if bad else rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
