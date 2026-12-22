"""Word problems v5: 160 or so own stories, each with its own setting, verbs and sentence form (20 Dec 2026).

    python -X utf8 experiments/reasoning/build_wordproblems_v5.py [--per 24]
    python -X utf8 experiments/reasoning/build_wordproblems_v5.py --set v6        (wordstories_v6.txt, the second batch -> wordproblems_v6)
    python -X utf8 experiments/reasoning/build_wordproblems_v5.py --set v7        (wordstories_v7.txt, sign of the second step -> wordproblems_v7)
        -> data/reasoning/wordproblems_v5/{train,validation}.jsonl            the new rows, what changed said first
        -> data/reasoning/wordproblems_v5_all/{train,validation}.jsonl        v2 + v3 + v4 + v5 in that style

v21 gets 97% of the stories it trained on and 77% with new verbs: v2-v4 have many rows from a few dozen patterns. Here every story in
wordstories_v5.txt is written out in English, Hindi and Hinglish; this file draws the numbers and works out the sum. Every eighth story of
a kind goes to validation only, in all three languages, and so does every story with a verb that v3 or v4 held out (HELD_VERBS), so that
their validation sets still ask about verbs never trained on. A story that shares a 6-word run (numbers masked) with wordgate_v1 dev or
gate_test, reasoning_set or the v3 and v4 validation sets is dropped in that language.
"""
import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from build_wordproblems_v1 import SAY              # noqa: E402
from build_wordproblems_v4 import why              # noqa: E402

DATA = ROOT / "data" / "reasoning"
SEED, OLDER = {"v5": 2014, "v6": 2015, "v7": 2016}, {"v5": "wordproblems_v4_why", "v6": "wordproblems_v5_all", "v7": "wordproblems_v6_all"}
# R: some go, A: some come. _start: the first number is asked, {a} is what is there afterwards. share: {a} in all, {b} parts or {b} in a part
KINDS = {"R": "{a} - {b}", "A": "{a} + {b}", "R_A": "{a} - {b} + {c}", "A_R": "{a} + {b} - {c}", "R_R": "{a} - {b} - {c}", "A_A": "{a} + {b} + {c}", "R_start": "{a} + {b}", "A_start": "{a} - {b}",
         "groups_R": "{a} * {b} - {c}", "groups_A": "{a} * {b} + {c}", "times": "{a} * {b}", "share": "{a} / {b}", "diff": "{a} - {b}", "need": "{a} - {b}"}
LANGS = ("en", "hi", "hl")
HELD_VERBS = re.compile(r"\b(won|winning|lent|paid back|gave back|returned|shared out|hand(ed|s) out|gives? out|missing|brought back|joined|spoil\w*|jumped|escaped|donat\w*|saved|saves|picks? up|picked|slipped)\b"
                        r"|जीते|जीत ल|उधार द|बाँट द|लौटा द|गुम हो|जुड़ ग|ख़राब हु|कूद|दान कर|बचाता|\b(jeete|udhaar di|baant di|lauta di|gum ho|kharaab hu|kood|bachata)", re.I)


def stories(name: str = "v5") -> list[dict]:
    out, per = [], collections.Counter()
    for line in Path(__file__).with_name(f"wordstories_{name}.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        head, *texts = (x.strip() for x in line.split(" | "))
        kind, top = head.split()
        want = sorted(set(re.findall(r"{[abc]}", KINDS[kind])))
        assert len(texts) == 3 and all(sorted(set(re.findall(r"{[abc]}", t))) == want and t.endswith("?") and not re.search(r"\d", t) for t in texts), line
        per[kind] += 1
        out.append({"id": ("" if name == "v5" else name + ":") + f"{kind}-{per[kind]}", "kind": kind, "top": int(top), "texts": texts, "held": per[kind] % 8 == 4 or any(HELD_VERBS.search(t) for t in texts), "verb": any(HELD_VERBS.search(t) for t in texts)})
    return out


def numbers(r: random.Random, kind: str, top: int, percent: bool) -> tuple[dict, str, int] | None:
    """Numbers whose steps all stay above zero, all different from each other and from the answer."""
    if kind.startswith("groups") or kind == "times":
        a, b = r.randint(2, 12), r.randint(3, top)
        c = r.randint(2, max(3, min(a * b - 1, 2 * top)))
    elif kind == "share":
        b = r.randint(2, 12)
        a, c = b * r.randint(2, top // 10), 0
    else:
        size = min(top, r.choice((20, 50, 100, top, top)))
        a, b, c = r.randint(4, size), r.randint(2, max(3, size // 2)), r.randint(2, max(3, size // 2))
    d = {"a": a, "b": b, "c": c}
    s = KINDS[kind].format(**d)
    parts = re.split(r"(?= [-+] )", s)
    steps = [eval("".join(parts[:i + 1])) for i in range(len(parts))]        # noqa: S307  our own sum
    used, x = [int(n) for n in re.findall(r"\d+", s)], steps[-1]
    if min(steps) < 1 or x != int(x) or len({*used, int(x)}) != len(used) + 1 or (percent and max(steps) > 100):
        return None
    return d, s, int(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=24, help="rows of one story in one language; a held-out story gets 3")
    ap.add_argument("--set", choices=("v5", "v6", "v7"), default="v5", help="which batch of stories")
    a = ap.parse_args()
    mask = lambda q: re.sub(r"[^\w\u0900-\u097f ]+", " ", re.sub(r"{[abc]}|\d+", "0", q.lower())).split()
    runs = lambda q, n=6: {tuple(mask(q)[i:i + n]) for i in range(len(mask(q)) - n + 1)}
    tests = {}
    older_tests = {"v5": [], "v6": ["data/reasoning/wordproblems_v5/validation.jsonl"], "v7": ["data/reasoning/wordproblems_v5/validation.jsonl", "data/reasoning/wordproblems_v6/validation.jsonl", "logs/reasoning/v3val_items.jsonl"]}[a.set]
    for f in (*older_tests, "data/reasoning/wordgate_v1/dev.jsonl", "data/reasoning/wordgate_v1/gate_test.jsonl", "experiments/reasoning/reasoning_set.jsonl", "data/reasoning/wordproblems_v3/validation.jsonl", "data/reasoning/wordproblems_v4/validation.jsonl"):
        for x in map(json.loads, open(ROOT / f, encoding="utf-8")):
            tests.update(dict.fromkeys(runs(x.get("q") or x["question"]), Path(f).parent.name + "/" + Path(f).stem))
    r, out, dropped, S = random.Random(SEED[a.set]), {"train": [], "validation": []}, [], stories(a.set)
    for s in S:
        for lang, text in zip(LANGS, s["texts"]):
            hit = runs(text) & set(tests)
            if hit:
                dropped.append((s["id"], lang, tests[next(iter(hit))]))         # which set, never its text
                continue
            seen, want = set(), 3 if s["held"] else a.per
            for _ in range(want * 40):
                if len(seen) == want:
                    break
                got = numbers(r, s["kind"], s["top"], "per cent" in s["texts"][0])
                if not got or got[1] in seen:
                    continue
                d, sum_, x = got
                seen.add(sum_)
                q = text.format(**d)
                assert eval(sum_) == x > 0        # noqa: S307
                out["validation" if s["held"] else "train"].append({"question": q, "answer": why(s["kind"], sum_, lang) + f"<<{sum_}={x}>> " + r.choice(SAY[lang]).format(x=x), "lang": "hi" if lang == "hi" else "en", "language": lang,
                                                                   "kind": s["kind"], "key": str(x), "story": s["id"], "held_verb": s["verb"], "src": "anulm_written", "gen": "build_wordproblems_v5"})
    r.shuffle(out["train"])
    for name, rows in out.items():
        older = [json.loads(x) for x in open(DATA / OLDER[a.set] / f"{name}.jsonl", encoding="utf-8")]
        for folder, part in ((f"wordproblems_{a.set}", rows), (f"wordproblems_{a.set}_all", older + rows)):
            (DATA / folder).mkdir(parents=True, exist_ok=True)
            with open(DATA / folder / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
        print(name, len(rows), dict(collections.Counter(x["kind"] for x in rows)), dict(collections.Counter(x["language"] for x in rows)), "| with older rows", len(older) + len(rows))
    print("stories", len(S), "held out", sum(s["held"] for s in S), "| dropped, too close to a test:", dropped)


if __name__ == "__main__":
    main()
