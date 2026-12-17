"""The phone's multi-step loop, reference version: Agent.kt ports it, tests/test_multistep_loop.py
checks it, and mobile/agent/distill/eval_multistep.py scores a checkpoint with it.

A model trained on the multi-step traces (AGENT_DISTILL_PLAN.md) writes one tool call at a time.
After each call the app works out that step's result, adds it to the prompt as
"नतीजा i: tool = value" and asks again, until the model says `done` or MAX_STEPS calls are written.

A result is a fixed string made from the step's own arguments ("torch on", "alarm 20:00",
"sms draft opened", or the sum's value, computed from the person's message). Working it out does
nothing to the phone, so the whole plan is made before anything acts and the person sees it first;
Tools.kt still hands calls and messages to Android's own screens.

mixed_route decides, from the phone's own rule plan (agent.plan), which planner a command gets:
the phone's plan when it splits a command into tool steps that use no earlier result and compute
nothing (plain two-action commands, where the rules are strongest), else this loop. On that phone
route choose still takes the loop's plan when it has exactly the phone plan's tools (same_tools_loop).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import agent as A

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from anulm.inference.toolcall_decode import complete  # noqa: E402  the tool grammar (no torch needed)

TOOL_Q = "फ़ोन टूल कॉल: {t}"              # toolcall_data.TOOL_Q: the training prompt
RESULT = "नतीजा {i}: {tool} = {value}"    # compose_traces.RESULT
DONE = "done"
MAX_STEPS = 3


def calc_value(msg: str, k: int = 0) -> str | None:
    """The value of the message's k-th sum (0 = the first calculator step), computed from that sum's own
    part of the message (split as agent.plan splits it, after words_to_ops so "sum of 5 and 7" stays
    whole): in "what is 12 times 8 and text it to Ravi, then what is 20% of 500" the first step is 96, not
    the 20% the whole message's first match would give. A message no part of which computes is read whole."""
    ops = A.words_to_ops(A.spoken(msg))
    vals = [v for v in (A.calc(p) for p in A.SPLIT.split(ops)) if v is not None]
    if k < len(vals):
        return vals[k]
    return A.calc(ops) if not vals else None


def step_result(tool: str, args: dict, msg: str, k: int = 0) -> str | None:
    """The result line's value for one step, or None when the phone's parsers cannot use the step.
    k counts the calculator steps before this one (calc_value). compose_traces.run is this function: the
    training traces were built with exactly these strings."""
    s = lambda k: A.spoken(args.get(k) or "")             # noqa: E731
    if tool == "calculator":
        v = calc_value(msg, k)                           # what the phone computes from the step's part
        if v is None:
            return None
        f = float(v)
        # 7% of 1500 is 105.00000000000001: rstrip("0") alone left "105." (in the first training traces)
        return str(int(f)) if f == int(f) else f"{f:.2f}".rstrip("0").rstrip(".")
    if tool in ("set_alarm", "set_reminder"):
        if not args.get("time") and tool == "set_alarm":
            return None
        t = A.find_time(s("time") + " " + s("date")) if args.get("time") else None
        if args.get("time") and t is None:
            return None
        when = "" if t is None else (f"in {t['in']} s" if "in" in t else f"{t['h']:02d}:{t['m']:02d}") + \
            (" tomorrow" if t and t.get("day") else "")
        return ("alarm " + when) if tool == "set_alarm" else ("reminder saved" + (" " + when if when else ""))
    if tool == "set_timer":
        sec = A.find_seconds(s("duration"))
        return None if not sec else f"timer {sec} s"
    if tool == "call":
        if args.get("number") and not A.find_number(s("number")):
            return None
        return "dialler opened"
    if tool == "send_sms":
        if args.get("number") and not A.find_number(s("number")):
            return None
        return "sms draft opened"
    if tool == "add_note":
        return "note saved"
    if tool == "flashlight":
        return "torch " + args["state"] if args.get("state") else None
    if tool == "volume":
        return "volume " + args["direction"] if args.get("direction") else None
    return None


def parse(answer: str):
    """`tool {json}` -> (tool, spans); (tool, {}) for a bare name; None when it is not a call."""
    name, _, rest = answer.strip().partition(" ")
    if not rest:
        return name, {}
    try:
        v = json.loads(rest)
    except json.JSONDecodeError:
        return None
    return (name, v) if isinstance(v, dict) else None


def run_loop(msg: str, decode, max_steps: int = MAX_STEPS) -> dict:
    """decode(question, msg, results) -> the model's answer for the next step.
    Returns {"ok", "steps": [{"tool", "spans", "result", "uses"?}], "why"}: ok only when the model
    wrote at least one call, every call could run, and it ended with `done` within max_steps.
    A step is a call only when the tool grammar accepts it whole (toolcall_decode.complete: known
    tool and slots, values from the message or the results so far), whatever `decode` is."""
    lines, results, steps = [TOOL_Q.format(t=msg)], [], []
    for k in range(max_steps + 1):
        ans = decode("\n".join(lines), msg, list(results)).strip()
        if ans == DONE:
            ok = bool(steps)
            return {"ok": ok, "steps": steps, "why": "" if ok else "done before any step"}
        if k == max_steps:
            break
        p = parse(ans) if complete(ans, msg, results) else None
        if p is None or p[0] not in A.TOOLS:
            return {"ok": False, "steps": steps, "why": f"step {k + 1} is not a tool call: {ans[:40]}"}
        tool, spans = p
        res = step_result(tool, spans, msg, k=sum(s["tool"] == "calculator" for s in steps))
        if res is None:
            return {"ok": False, "steps": steps, "why": f"step {k + 1} cannot run: {ans[:60]}"}
        step = {"tool": tool, "spans": spans, "result": res}
        text = str(spans.get("text") or "").strip()
        if text and text in results:                     # "send the answer": the value of that step
            step["uses"] = results.index(text)
        steps.append(step)
        results.append(res)
        lines.append(RESULT.format(i=k + 1, tool=tool, value=res))
    return {"ok": False, "steps": steps, "why": f"no done after {max_steps} steps"}


def filled(tool: str, spans: dict) -> bool:
    """False when a step names nothing to act on: a call or message with no contact and no number,
    a note or reminder with no text. step_result lets these run (the app asks for the value later);
    on the phone route the rules' plan had one, so the loop's plan is not taken there."""
    v = lambda k: str((spans or {}).get(k) or "").strip()    # noqa: E731
    if tool in ("call", "send_sms"):
        return bool(v("contact") or v("number"))
    if tool in ("add_note", "set_reminder"):
        return bool(v("text"))
    return True


# Words that are never a person: a contact made of them, or with a digit in it, is the model copying the
# wrong words ("What is 9 times 1500, then which day is it today" -> send_sms to "9 times 1500"; Hindi
# "... आज की तारीख" -> "आज की"; multi-query, 2026-12-15).
NOT_A_PERSON = {"today", "tomorrow", "time", "date", "day", "alarm", "timer", "answer", "result",
                "aaj", "kal", "din", "baje", "tarikh", "आज", "कल", "दिन", "समय", "तारीख", "बजे", "अलार्म",
                "टाइमर", "जवाब", "नतीजा", "दो", "की", "का", "के", "do"}


def odd_contact(steps: list[dict]) -> bool:
    """True when a call or message names as its contact something that is not a person."""
    for st in steps:
        c = str((st.get("spans") or {}).get("contact") or "").strip()
        if st.get("tool") in ("call", "send_sms") and c and (
                any(ch.isdigit() for ch in c) or all(w.lower() in NOT_A_PERSON for w in c.split())
                or any(w.lower() in NOT_A_PERSON - {"की", "का", "के", "do", "दो"} for w in c.split())):
            return True
    return False


def _key(s: dict) -> tuple:
    """A loop step's tool and arguments, case and spacing aside: "call Papa" twice is one step twice."""
    sp = s.get("spans") or {}
    return s["tool"], tuple(sorted((k, " ".join(str(v).lower().split())) for k, v in sp.items()))


def repeats(steps: list[dict]) -> bool:
    """True when a step's tool and arguments equal an earlier step's: the old failure ("call Papa" ->
    call, call), never a plan. The same tool with other arguments ("call mummy, call papa", alarms at
    6 and 7) is a plan (P1)."""
    keys = [_key(s) for s in steps]
    return len(set(keys)) != len(keys)


def same_tools_loop(phone_plan: list[dict], out: dict) -> bool:
    """The phone route's one exception: the loop finished (every step through step_result, the phone's
    own parsers, then `done`), wrote exactly the phone plan's tools in the same order, repeats no step (repeats),
    links no step to an earlier result, and leaves nothing empty (filled). The rules split such
    commands well but extract weaker arguments (reminder text keeping the time, "a note saying ...",
    a lost contact): logs/agent_distill/v6_miss_analysis.md."""
    tools = [s["tool"] for s in out["steps"]]
    return out["ok"] and tools == [s.get("tool") for s in phone_plan] and not repeats(out["steps"]) \
        and not any("uses" in s for s in out["steps"]) and all(filled(s["tool"], s.get("spans")) for s in out["steps"])


def choose(phone_plan: list[dict], loop, msg: str | None = None) -> tuple[str, list]:
    """The plan the app shows: ("phone", phone_plan) or ("loop", loop steps). loop() runs run_loop.
    A conditional (agent.plan's "conditional" step, or msg reads as one: agent.conditional) never asks
    the loop: nothing may run. When mixed_route says "phone", the loop's plan is taken only when
    same_tools_loop holds, else the phone's plan stands. Otherwise the loop's plan is taken only with
    two or more steps, so a single command or a question is planned exactly as before the loop existed."""
    if any(s.get("why") == "conditional" for s in phone_plan) or (msg and A.conditional(msg)):
        return "phone", phone_plan
    if mixed_route(phone_plan) == "phone":
        out = loop()
        return ("loop", out["steps"]) if same_tools_loop(phone_plan, out) else ("phone", phone_plan)
    out = loop()
    tools = [s["tool"] for s in out["steps"]]
    # A step repeated with the same arguments is the model failing to stop after one step ("call Papa"
    # -> call, call), so the rules' plan stands; the same tool with other arguments is a plan (P1).
    # A list is one note: when the rules made one note, notes the loop split it into stay one ("find all
    # names starting with A and make a list" -> note, note; phone model_tools m10, 2026-12-15).
    one_note = [st.get("tool") for st in phone_plan] == ["add_note"] and set(tools) == {"add_note"}
    if out["ok"] and len(tools) >= 2 and not repeats(out["steps"]) and not one_note and not odd_contact(out["steps"]):
        return "loop", out["steps"]
    return "phone", phone_plan


def mixed_route(plan: list[dict]) -> str:
    """Which planner a command gets, from the phone's own plan of it: "phone" when it split the
    command into two or more tool steps that use no earlier result and include no calculator step
    (a sum makes a result a later step is there to use, and the splitter misses many such
    references: "note the answer", Hindi pronouns), else "model". Never looks at a gold trace."""
    if len(plan) > 1 and all(s.get("kind") == "tool" for s in plan) and not any("uses" in s for s in plan) \
            and not any(s.get("tool") == "calculator" for s in plan):
        return "phone"
    return "model"


def write_golden(paths, out) -> int:
    """Every gold call in the trace files, with the result this module gives it: MultiStepTest
    replays the file so Kotlin's stepResult matches step_result (times, numbers, sums)."""
    from pathlib import Path
    seen, rows = set(), []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r["answer"] == "done":
                continue
            c = parse(r["answer"])
            if c is None:
                continue
            key = (r["message"], r["answer"])
            if key in seen:
                continue
            seen.add(key)
            rows.append({"msg": r["message"], "tool": c[0], "spans": c[1], "result": step_result(c[0], c[1], r["message"])})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


if __name__ == "__main__":
    # python -X utf8 mobile/agent/multistep.py --golden: the Kotlin parity file from the test traces
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    if "--golden" in sys.argv:
        srcs = [root / "data/omni" / f for f in ("multistep_reworded_test.jsonl", "multistep_test.jsonl")]
        out = root / "mobile/android/app/src/test/resources/multistep_results.jsonl"
        print(write_golden([p for p in srcs if p.exists()], out), "rows ->", out)
