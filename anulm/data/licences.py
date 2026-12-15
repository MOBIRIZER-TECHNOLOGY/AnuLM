"""The study tutor's licence manifest (edtech/licences.json) and the private eval guard.

Every training row for the tutor carries "src", the id of a manifest source. `check_rows` refuses a row
whose source is missing, not allowed for training (NCERT, Bihar Board and UP Board books, eval-only sets),
or whose question is in the private eval set (edtech/eval_private_keys.txt holds only hashes, so the
questions stay off the public repo).

    python -m anulm.data.licences check data/edtech/train.jsonl
    python -m anulm.data.licences keys data/edtech/eval_private/*.jsonl   # refresh the eval hashes
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "edtech" / "licences.json"
EVAL_KEYS = ROOT / "edtech" / "eval_private_keys.txt"


def sources() -> dict:
    return {s["id"]: s for s in json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]}


def key(question: str) -> str:
    """A hash of the question's letters and digits only, case-folded: spacing and punctuation do not hide it."""
    import unicodedata
    t = "".join(c for c in unicodedata.normalize("NFKC", question).casefold() if c.isalnum())
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:20]


def eval_keys() -> set[str]:
    if not EVAL_KEYS.exists():
        return set()
    return {l.split()[0] for l in EVAL_KEYS.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


def check_rows(rows, purpose: str = "train") -> list[str]:
    """Problems with rows meant for `purpose` ("train" or "show"); empty when all are allowed."""
    src, held, bad = sources(), eval_keys(), []
    for i, r in enumerate(rows):
        s = src.get(r.get("src"))
        if s is None:
            bad.append(f"row {i}: source {r.get('src')!r} is not in the licence manifest")
        elif not s.get(purpose, False):
            bad.append(f"row {i}: source {s['id']} may not be used to {purpose} ({s['licence']})")
        q = r.get("question") or r.get("text") or ""
        if purpose == "train" and q and key(q) in held:
            bad.append(f"row {i}: question is in the private eval set")
    return bad


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "check":
        rows = [json.loads(l) for f in argv[1:] for l in open(f, encoding="utf-8") if l.strip()]
        bad = check_rows(rows)
        for b in bad[:50]:
            print(b)
        print(f"{len(rows)} rows, {len(bad)} problems")
        return 1 if bad else 0
    if len(argv) >= 2 and argv[0] == "keys":
        ks = sorted({key(json.loads(l)["question"]) for f in argv[1:] for l in open(f, encoding="utf-8") if l.strip()})
        EVAL_KEYS.write_text("# hashes of the private eval questions (anulm.data.licences.key); never train on these\n"
                             + "\n".join(ks) + "\n", encoding="utf-8")
        print(f"{len(ks)} keys -> {EVAL_KEYS}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
