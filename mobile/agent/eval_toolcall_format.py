"""Free vs grammar-constrained tool calls on the 65 hard commands (mobile/eval/model_tools.jsonl).

    python -X utf8 mobile/agent/eval_toolcall_format.py --ckpt ckpt_agent_multistep_v11.pt
        [--device cuda|cpu] [--out logs/toolcall_format/v11.json] [--no-app]

model_tools.jsonl is an EVAL set (CLAUDE.md): it is scored here, never trained or tuned on.

For each command the model writes its single-step tool call from the app's own prompt (ToolCall.prompt:
the Hindi template for Devanagari or Hinglish), two ways:

  free         plain greedy decoding (first line), then read as a call
  constrained  anulm/inference/toolcall_decode.constrained_call, the grammar the app and the API use

and each output is sorted into one verdict (first that applies):

  ok              a complete call the grammar accepts (state "done")
  bad_wrapper     not `name` or `name {json}`: the JSON does not parse or is not an object of strings
  unknown_tool    a name that is not a tool, answer or unsupported
  unknown_slot    a key the tool does not take, or a key twice
  invented_value  a value that is not whole words of the message (flashlight/volume slots are free text)
  incomplete      cut off, or a tool that needs arguments written bare
  format          valid JSON with the right keys and values, but not the trained spelling (spacing, order)

"right tool" compares the call's name with the gold (answer and unsupported included).

Without --no-app it also runs the app's planner on each command as the PC copy of Agent.kt does it
(eval_multistep.phone_plan: rules first, the model's call where none fires; with a multi-step adapter the
loop and multistep.choose), with each decoding, and counts the plan's tools against the gold the way
check_all.py's model_tools suite does. The phone adds CalcSteps word problems before the planner; that
path is not here, so this is close to the phone's number, not the same.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "distill"))

from anulm.inference import toolcall_decode as D  # noqa: E402

SET = ROOT / "mobile" / "eval" / "model_tools.jsonl"
VERDICTS = ("ok", "bad_wrapper", "unknown_tool", "unknown_slot", "invented_value", "incomplete", "format")
MALFORMED = set(VERDICTS) - {"ok"}


def verdict(text: str, msg: str, results=()) -> str:
    """One of VERDICTS for a model's call text (see the module doc)."""
    t = text.strip()
    res = [r.encode() for r in results]
    if D.state((" " + t).encode(), msg.encode(), res) == "done":
        return "ok"
    name, _, rest = t.partition(" ")
    names = set(D.NAMES) | ({D.DONE} if results else set())
    if not rest.strip():
        if name in names:
            return "incomplete"               # a tool that needs arguments, written bare
        return "unknown_tool" if re.fullmatch(r"[a-z_]+", name or "") else "bad_wrapper"
    if name not in names:
        return "unknown_tool" if re.fullmatch(r"[a-z_]+", name) else "bad_wrapper"
    try:
        spans = json.loads(rest)
    except json.JSONDecodeError:
        # cut off inside the call (the grammar's "open"), or not JSON at all
        return "incomplete" if D.state((" " + t).encode(), msg.encode(), res) == "open" else "bad_wrapper"
    if not isinstance(spans, dict) or not all(isinstance(v, str) for v in spans.values()):
        return "bad_wrapper"
    keys = D.KEYS.get(name, ())
    if any(k not in keys for k in spans) or len(re.findall(r'"([a-z_]+)":', rest)) != len(spans):
        return "unknown_slot"
    for k, v in spans.items():
        if (name, k) in D.FREE:
            continue
        b = v.encode()
        from_result = k == D.RESULT_SLOT and any(D._copied(r, b, True) for r in res)
        if not v.strip() or not (D._copied(msg.encode(), b, True) or from_result):
            return "invented_value"
    return "format"


HINGLISH = re.compile(r"\b(kal|baje|karo|kar do|lagao|bhejo|mujhe|ka|ki|ke)\b")


def app_lang(q: str) -> str:
    """ToolCall.prompt's choice: the Hindi template for Devanagari or Hinglish words."""
    return "hi" if re.search(r"[ऀ-ॿ]", q) or HINGLISH.search(q.lower()) else "en"


def plan_kind(plan: list[dict]) -> str:
    """check_all.suite_model_tools' reading of a plan: its tools joined by +, else unsupported / answer."""
    tools = [s.get("tool") for s in plan if s.get("kind") == "tool"]
    if tools:
        return "+".join(tools)
    if any(s.get("kind") == "unsupported" for s in plan):
        return "unsupported"
    return "answer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_agent_multistep_v11.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    ap.add_argument("--no-app", action="store_true", help="the model's call only, not the app planner")
    a = ap.parse_args()
    import gpu_guard
    gpu_guard.check(a.device)                 # no GPU eval beside a training run

    from anulm.data.make_qa import PROMPT, PROMPTS
    from anulm.multimodal.omni_eval import greedy, load
    rows = [json.loads(l) for l in open(SET, encoding="utf-8")]
    ck = str(ROOT / a.ckpt) if not Path(a.ckpt).is_absolute() else a.ckpt
    m, tok, tv = load(ck, a.device)
    t0 = time.time()

    def wrap(question: str, lang: str) -> list[int]:
        return tok.encode(PROMPTS.get(lang, PROMPT).format(q=question))

    def free(question: str, lang: str) -> str:
        return greedy(m, tok, wrap(question, lang), tv, max_new=48, device=a.device).split("\n")[0].strip()

    def constrained(question: str, lang: str, msg: str, results=()) -> str:
        return D.constrained_call(m, tok, wrap(question, lang), msg, tv, device=a.device, results=list(results))

    decoders = {
        "free": lambda q, lang, msg, results=(): free(q, lang),
        "constrained": constrained,
    }
    out_rows, tot = [], {k: Counter() for k in decoders}
    for r in rows:
        q, lang = r["q"], app_lang(r["q"])
        rec = {"id": r["id"], "q": q, "gold": r["gold"]}
        for mode, dec in decoders.items():
            text = dec("फ़ोन टूल कॉल: " + q.strip(), lang, q.strip())
            v = verdict(text, q.strip())
            name = text.strip().partition(" ")[0]
            c = tot[mode]
            c.update(n=1, malformed=v in MALFORMED, right_tool=name == r["gold"], **{v: 1})
            rec[mode] = {"text": text, "verdict": v, "right_tool": name == r["gold"]}
            if not a.no_app:
                import eval_multistep as E
                import multistep as MS
                calls = []

                def single(part, dec=dec, lang=lang):
                    t = dec("फ़ोन टूल कॉल: " + part.strip(), lang, part.strip())
                    calls.append(verdict(t, part.strip()))
                    return t

                def step(question, msg, results, dec=dec, lang=lang):
                    t = dec(question, lang, msg, results)
                    calls.append(verdict(t, msg, results))
                    return t

                pp = E.phone_plan(q, single)
                which, chosen = MS.choose(pp, lambda: MS.run_loop(q, step), msg=q)
                kind = plan_kind(chosen if which == "phone" else [dict(s, kind="tool") for s in chosen])
                c.update(app_right=kind == r["gold"], app_calls=len(calls),
                         app_malformed_calls=sum(x in MALFORMED for x in calls))
                rec[mode].update(app=kind, app_route=which, app_verdicts=calls)
        out_rows.append(rec)
        print(f"{r['id']} {r['gold']:13s} free={rec['free']['verdict']:14s} {rec['free']['text'][:50]!r:54s} "
              f"con={rec['constrained']['text'][:50]!r}", flush=True)

    summary = {mode: dict(c) for mode, c in tot.items()}
    res = {"ckpt": a.ckpt, "device": a.device, "n": len(rows), "seconds": round(time.time() - t0),
           "summary": summary, "rows": out_rows}
    print(json.dumps({k: res[k] for k in ("ckpt", "n", "seconds", "summary")}, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
