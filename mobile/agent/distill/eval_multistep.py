"""Score two-step commands on the held-out traces: the baselines a trained model must beat
(AGENT_DISTILL_PLAN.md, Phase 3c), and later the trained model itself (Phase 5).

Three ways of doing a two-step command, on the same test traces (data/omni/multistep_reworded_test.jsonl):

  rules   the phone planner alone (agent.plan: split on "and/phir", a rule per part), no model.
          The floor.
  phone   what the app does today: split, a rule where one fires, else the model's own
          single-step tool call for that part (Agent.kt planOne with a tool-call model).
          The bar to beat.
  model   a checkpoint on the multi-step format itself: each step asked with the earlier results
          shown ("नतीजा 1: calculator = 27000"), decoded inside the tool grammar, ending with `done`.
          This is how a trained model is scored; the current one has never seen the format.
  mixed   the phone's plan when it splits a command into tool steps that use no earlier result
          (plain two-action commands), else the model's trace (mixed_route). The route is chosen
          from the phone's plan only, never from the gold trace, so the app can do the same.
  loop    the model as the phone runs it (multistep.run_loop): each step is asked with the results
          of the model's OWN earlier steps, not the gold ones, ending with `done` (at most 3 steps).
          mixed_loop is what the app shows (multistep.choose): on the phone route the phone's plan
          unless the loop wrote exactly its tools (same_tools_loop), else the loop's plan when it
          wrote two or more steps. This is the phone's number.

Every miss of every path is logged (`misses`), and with a model every trace's route, phone plan,
loop plan and verdicts (`traces`), so a routing change can be re-scored without a model:
mobile/agent/distill/rescore_route.py.

Right means the same actions as the gold trace, as typed values after the phone's own parsers (the
same alarm time, number, contact and text), not the same words. `tools` counts only the tools.
A trace is right only if every step is: a plan that adds or drops a step is wrong.

    python -X utf8 mobile/agent/distill/eval_multistep.py --ckpt ckpt_omni_tools.pt [--limit 0]
        [--out logs/agent_distill/baseline_omni_tools.json] [--no-model] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT))
import agent as P                                          # noqa: E402
import multistep as MS                                     # noqa: E402
from multistep import mixed_route                          # noqa: E402  (tests call E.mixed_route)
from anulm.inference.tool_calls import contact_is_number  # noqa: E402
from anulm.inference.toolcall_decode import complete, result_values  # noqa: E402

TOOL_Q = "फ़ोन टूल कॉल: {t}"          # mobile/agent/toolcall_data.py TOOL_Q: the training prompt
TEST = ROOT / "data" / "omni" / "multistep_reworded_test.jsonl"
OFF = re.compile(r"\boff\b|बंद|बुझा|band", re.I)


# ------------------------------------------------------------------ typed values
def clean(s) -> str:
    return re.sub(r"[\s.,!?।]+$", "", str(s or "").strip()).casefold()


def split_answer(ans: str):
    """`tool {json}` -> (tool, spans); spans None when the text is not a call."""
    name, _, rest = ans.strip().partition(" ")
    if not rest:
        return name, {}
    try:
        v = json.loads(rest)
        return name, v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return name, None


def norm_spans(tool: str, s: dict) -> dict:
    """Copied spans -> typed values, with the parsers agent.py's rules use."""
    g = lambda k: str(s.get(k) or "").strip()      # noqa: E731
    if tool in ("set_alarm", "set_reminder"):
        w = P.spoken(f"{g('time')} {g('date')}".strip())
        t = P.find_time(w) if w else None
        if not t and re.search(r"\btomorrow\b|कल|\bkal\b", P.fold(g("date"))):
            t = {"day": 1}
        return {"time": t} if tool == "set_alarm" else {"text": clean(g("text")), "when": t}
    if tool == "set_timer":
        return {"seconds": P.find_seconds(P.spoken(g("duration")))}
    if tool in ("call", "send_sms"):
        number, contact = g("number"), g("contact")
        if not number and contact_is_number(contact):       # as tool_calls.from_spans: dial it
            number, contact = contact, ""
        out = {"number": P.find_number(P.spoken(number)) if number else None,
               "contact": clean(contact) or None}
        if tool == "send_sms":
            out["text"] = clean(g("text"))
        return out
    if tool == "add_note":
        return {"text": clean(g("text"))}
    if tool == "flashlight":
        return {"on": not OFF.search(P.fold(g("state")))}
    if tool == "volume":
        d = P.fold(g("direction"))
        return {"direction": "mute" if re.search(r"mute|silent|म्यूट", d) else
                "down" if re.search(r"down|lower|decrease|reduce|कम|धीम|धीरे", d) else "up"}
    return {}


def norm_rule(tool: str, a: dict) -> dict:
    """agent.args_for's arguments -> the same typed values as norm_spans."""
    if tool == "set_alarm":
        return {"time": a.get("time")}
    if tool == "set_reminder":
        return {"text": clean(a.get("text")), "when": a.get("when")}
    if tool == "set_timer":
        return {"seconds": a.get("seconds")}
    if tool in ("call", "send_sms"):
        out = {"number": a.get("number") or None, "contact": clean(a.get("contact")) or None}
        if tool == "send_sms":
            out["text"] = clean(a.get("text"))
        return out
    if tool == "add_note":
        return {"text": clean(a.get("text"))}
    if tool == "flashlight":
        return {"on": bool(a.get("on"))}
    if tool == "volume":
        return {"direction": a.get("direction")}
    return {}


# ------------------------------------------------------------------ gold
def gold_steps(rows: list[dict]) -> list[dict]:
    """The trace's actions: tool, typed values, its result, and which values copy an earlier result."""
    rows = sorted(rows, key=lambda r: r["step"])
    results = result_values(rows[-1]["question"])
    out = []
    for k, r in enumerate(rows):
        if r["answer"] == "done":
            continue
        tool, spans = split_answer(r["answer"])
        earlier = results[:k]
        ref = {key for key, v in (spans or {}).items() if v in earlier}
        out.append({"tool": tool, "spans": spans or {}, "norm": norm_spans(tool, spans or {}),
                    "result": results[k] if k < len(results) else None, "ref": ref,
                    "ref_step": {key: earlier.index(v) for key, v in (spans or {}).items() if v in earlier}})
    return out


# ------------------------------------------------------------------ plans
def _stub_intent(q: str) -> str:
    return "general_quirky"           # a label that maps to "answer": no model


def rules_plan(msg: str) -> list[dict]:
    return P.plan(msg, _stub_intent, None, P.calc)


def phone_plan(msg: str, model) -> list[dict]:
    """agent.plan with the app's model fallback (Agent.kt planOne, toolCall set): where no rule or
    sum reads a part, model(part) writes a single-step call. The split rules are agent.plan's own.
    As Assistant.toolCall (ToolCall.call), only a whole call the tool grammar accepts is read."""
    def one(part: str) -> dict:
        s = P.plan_one(part, _stub_intent, None, P.calc)
        if s["kind"] == "answer" and s.get("why") == "model":
            out = model(part)
            tool, spans = split_answer(out) if complete(out, part) else (None, None)
            if tool in P.TOOLS and spans is not None:
                args = {"expr": P.words_to_ops(P.spoken(part))} if tool == "calculator" else {}
                # As Agent.kt planOne: a question, or a command missing its details, is answered.
                miss = [] if spans else P.missing(tool, P.args_for(tool, part))
                if tool not in P.ALWAYS_ASKED and P.ASKS.search(P.fold(part)) and miss:
                    return {"kind": "answer", "why": "question", "q": part}
                return {"kind": "tool", "tool": tool, "args": args, "norm": norm_spans(tool, spans),
                        "why": "model", "q": part}
            # As Agent.kt planOne: the model's "unsupported" stands for a command, not for a question
            # ("what is a mutual fund") unless it names something online (P.model_unsupported_stands).
            if tool == "unsupported":
                kind = "unsupported" if P.model_unsupported_stands(part) else "answer"
                return {"kind": kind, "why": "model", "q": part}
        return s

    # agent.plan's split rules, conditionals included: the only copy (it was copied here before, and
    # fell behind the app: no question-next-to-an-action, "mom and dad", weather parts; 2026-12-15).
    return P.plan(msg, _stub_intent, None, P.calc, one=one)


def judge(plan: list[dict], gold: list[dict]) -> dict:
    tools = [s.get("tool") if s.get("kind") == "tool" else None for s in plan]
    tools_ok = tools == [g["tool"] for g in gold]
    if not tools_ok:
        return {"tools": False, "full": False}
    for s, g in zip(plan, gold):
        if g["tool"] == "calculator":
            if P.calc(s.get("args", {}).get("expr") or "") != g["result"]:
                return {"tools": True, "full": False}
            continue
        got = s["norm"] if "norm" in s else norm_rule(g["tool"], s.get("args") or {})
        for key, want in g["norm"].items():
            if key in g["ref"]:
                if s.get("uses") == g["ref_step"][key] or got.get(key) == clean(g["spans"][key]):
                    continue
                return {"tools": True, "full": False}
            if got.get(key) != want:
                return {"tools": True, "full": False}
    return {"tools": True, "full": True}


# ------------------------------------------------------------------ the model on the multi-step format
def row_ok(gold_row: dict, answer: str) -> bool:
    if gold_row["answer"] == "done":
        return answer.strip() == "done"
    gt, gs = split_answer(gold_row["answer"])
    ht, hs = split_answer(answer)
    return hs is not None and ht == gt and norm_spans(ht, hs) == norm_spans(gt, gs or {})


def loop_ok(out: dict, rows: list[dict]) -> bool:
    """A closed-loop plan (multistep.run_loop) against the gold rows: every call right, then done."""
    calls = [r for r in sorted(rows, key=lambda r: r["step"]) if r["answer"] != "done"]
    if not out["ok"] or len(out["steps"]) != len(calls):
        return False
    return all(row_ok(g, f'{s["tool"]} {json.dumps(s["spans"], ensure_ascii=False)}' if s["spans"] else s["tool"])
               for s, g in zip(out["steps"], calls))


def model_trace(rows: list[dict], decode) -> dict:
    steps = [row_ok(r, decode(r)) for r in sorted(rows, key=lambda r: r["step"])]
    return {"steps": steps, "full": all(steps)}


# ------------------------------------------------------------------ run
def trace_record(msg, lang, kind, pp, phone_full, model_full, lo, loop_full, which) -> dict:
    """One trace as rescore_route.py needs it: multistep.choose sees only the phone plan's kind, tool
    and uses, and the loop's output; the verdicts are this script's judge/loop_ok."""
    return {"message": msg, "lang": lang, "kind": kind, "route": mixed_route(pp),
            "phone_plan": [{k: s[k] for k in ("kind", "tool", "uses") if k in s} | {"args": s.get("norm") or s.get("args")}
                           for s in pp],
            "phone_full": phone_full, "model_full": model_full,
            "loop": {"ok": lo["ok"], "why": lo["why"], "steps": lo["steps"]}, "loop_full": loop_full, "choice": which}


def traces(path: Path) -> list[list[dict]]:
    by = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        by[r["message"]].append(r)
    return [sorted(v, key=lambda r: r["step"]) for v in by.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_omni_tools.pt")
    ap.add_argument("--test", default=str(TEST))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-model", action="store_true", help="the rules only: no checkpoint loaded")
    a = ap.parse_args()
    if getattr(a, "device", None) and not getattr(a, "no_model", False):
        sys.path.insert(0, str(Path(__file__).resolve().parent)); import gpu_guard  # noqa: E702
        gpu_guard.check(a.device)     # no GPU eval beside a training run

    ts = traces(Path(a.test))
    if a.limit:
        ts = ts[: a.limit]
    decode_row = single = None
    if not a.no_model:
        from anulm.data.make_qa import PROMPT, PROMPTS
        from anulm.inference.toolcall_decode import constrained_call
        from anulm.multimodal.omni_eval import load
        m, tok, tv = load(str(ROOT / a.ckpt) if not Path(a.ckpt).is_absolute() else a.ckpt, a.device)

        def decode_row(r):
            p = tok.encode(PROMPTS.get(r["lang"], PROMPT).format(q=r["question"]))
            return constrained_call(m, tok, p, r["message"], tv, device=a.device,
                                    results=result_values(r["question"]))

        def loop_for(lang):
            def decode(question, msg, results):
                p = tok.encode(PROMPTS.get(lang, PROMPT).format(q=question))
                return constrained_call(m, tok, p, msg, tv, device=a.device, results=results)
            return decode

        def single_for(lang):
            def single(part):
                p = tok.encode(PROMPTS.get(lang, PROMPT).format(q=TOOL_Q.format(t=part)))
                return constrained_call(m, tok, p, part, tv, device=a.device)
            return single

    t0 = time.time()
    tot, groups = Counter(), defaultdict(Counter)
    misses = defaultdict(list)
    per_trace = []
    for rows in ts:
        gold = gold_steps(rows)
        msg, lang = rows[0]["message"], rows[0]["lang"]
        kind = "answer-copy" if any(g["ref"] for g in gold) else "two-actions"
        c = Counter(n=1)
        rp = rules_plan(msg)
        r = judge(rp, gold)
        c.update(rules_tools=r["tools"], rules_full=r["full"])
        if not r["full"]:
            misses["rules"].append({"message": msg, "gold": [x["tool"] for x in gold],
                                    "plan": [(s.get("kind"), s.get("tool"), s.get("args")) for s in rp]})
        if decode_row:
            single = single_for(lang)
            pp = phone_plan(msg, single)
            r = judge(pp, gold)
            c.update(phone_tools=r["tools"], phone_full=r["full"])
            if not r["full"]:
                misses["phone"].append({"message": msg, "gold": [x["tool"] for x in gold],
                                        "plan": [(s.get("kind"), s.get("tool"), s.get("norm") or s.get("args")) for s in pp]})
            hyps = {}
            mt = model_trace(rows, lambda row: hyps.setdefault(row["step"], decode_row(row)))
            c.update(model_full=mt["full"], **{f"model_step{i + 1}": ok for i, ok in enumerate(mt["steps"])})
            if not mt["full"]:
                misses["model"].append({"message": msg, "gold": [x["answer"] for x in rows],
                                        "model": [hyps.get(x["step"]) for x in rows]})
            route = mixed_route(pp)
            mixed_ok = r["full"] if route == "phone" else mt["full"]
            c.update(mixed_full=mixed_ok, **{f"mixed_to_{route}": 1})
            lo = MS.run_loop(msg, loop_for(lang))
            lok = loop_ok(lo, rows)
            which, _ = MS.choose(pp, lambda: lo, msg=msg)   # the app's choice (multistep.choose)
            c.update(loop_full=lok, mixed_loop_full=lok if which == "loop" else r["full"])
            if not lok:
                misses["loop"].append({"message": msg, "gold": [x["answer"] for x in rows], "why": lo["why"],
                                       "loop": [(s["tool"], s["spans"]) for s in lo["steps"]]})
            if not mixed_ok:
                misses["mixed"].append({"message": msg, "route": route, "gold": [x["answer"] for x in rows]})
            per_trace.append(trace_record(msg, lang, kind, pp, r["full"], mt["full"], lo, lok, which))
        tot.update(c)
        for g in (f"lang={lang}", f"kind={kind}"):
            groups[g].update(c)

    def pct(cn):
        return {k: round(100 * v / cn["n"], 1) for k, v in sorted(cn.items()) if k != "n"} | {"n": cn["n"]}

    res = {"ckpt": None if a.no_model else a.ckpt, "test": str(a.test), "all": pct(tot),
           "groups": {g: pct(cn) for g, cn in sorted(groups.items())}, "seconds": round(time.time() - t0),
           "misses": misses, "traces": per_trace}
    print(json.dumps({k: res[k] for k in ("ckpt", "all", "seconds")}, ensure_ascii=False))
    for g, v in res["groups"].items():
        print(f"  {g:22s} {v}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
