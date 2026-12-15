"""Multi-query eval and training traces (docs/MULTI_QUERY.md; mobile/agent/distill/eval_multiquery.py,
compose_multiquery.py).

    PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= python -X utf8 -m tests.test_multiquery
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile" / "agent" / "distill"))
sys.path.insert(0, str(ROOT / "mobile" / "agent"))
sys.path.insert(0, str(ROOT))
import compose_multiquery as CQ  # noqa: E402
import compose_traces as C       # noqa: E402
import eval_multiquery as Q      # noqa: E402

DATA = ROOT / "data" / "omni"


def test_generator_uses_reviewed_training_side_wording_only():
    rnd = random.Random(3)
    for lang in CQ.LANGS:
        P = CQ.pools(lang)
        for kind in Q.N_REVIEWED:
            for _ in range(40):
                it = CQ.generate(kind, lang, rnd, P)
                if it is None:
                    continue
                for g in re.findall(r"(?<![a-z])t(\d+)", it["src"]):
                    assert not C.held(int(g)), it["src"]
                for g in re.findall(r"ref(\d+)", it["src"]):
                    assert int(g) not in C.REF_HELD, it["src"]
                for g in re.findall(r"-c(\d+)", it["src"]):
                    assert int(g) != len(C.CONNECT[lang]) - 1, it["src"]


def test_new_wording_gold_is_spans_of_the_message():
    for kind, lang, msg, steps in Q.NEW_WORDING:
        gold = Q._gold(steps, msg, calc_part=re.split(r" and | और | aur ", msg)[0] if kind == "chain" else None)
        assert gold and kind in Q.KINDS


def test_judge():
    rec = {"parts": 2, "gold": [{"kind": "tool", "tool": "calculator", "value": "96", "args": {}},
                                {"kind": "tool", "tool": "send_sms", "args": {"contact": "Ravi", "text": "96"}, "uses": 0}]}
    linked = [{"kind": "tool", "tool": "calculator", "value": "96"},
              {"kind": "tool", "tool": "send_sms", "uses": 0, "typed": {"number": None, "contact": "ravi", "text": ""}}]
    assert Q.judge(linked, rec) == {"split": True, "parts": True, "tools": True, "full": True}
    unlinked = [linked[0], {**linked[1], "uses": None}]
    assert Q.judge(unlinked, rec)["tools"] and not Q.judge(unlinked, rec)["full"]
    assert Q.judge(linked[:1], rec) == {"split": False, "parts": False, "tools": False, "full": False}
    cond = {"parts": 1, "gold": [{"kind": "no_action"}]}
    assert Q.judge([{"kind": "answer"}], cond)["full"]
    assert not Q.judge([{"kind": "tool", "tool": "call", "typed": {}}], cond)["full"]


def test_phone_plan_of_a_two_action_command():
    plan, route = Q.phone_no_model("turn on the torch and call mom")
    assert [s["tool"] for s in plan] == ["flashlight", "call"] and route == "phone"


def test_training_traces_stay_off_every_eval_message():
    out = DATA / "multiquery_train_s71.jsonl"
    evals = sorted(DATA.glob("multiquery_eval_*.jsonl"))
    if not out.exists() or not evals:
        return
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    msgs = {r["message"] for r in rows}
    ev = [json.loads(line) for p in evals for line in open(p, encoding="utf-8")]
    assert msgs.isdisjoint(r["message"] for r in ev)
    keys = {tuple(r["key"]) for r in ev if r.get("key")}
    for r in rows:
        assert not C.check(r)
    near = CQ.Near([r["message"] for r in ev])
    for m in list(msgs)[:300]:
        assert near.hit(m) is None, m
    assert keys        # eval carries template keys for the combination check


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
