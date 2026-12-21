"""Share of each task group in a training mix, read from the 'task ... weight' lines of a train log.

The trainer samples a task with probability weight / sum(weights) (anulm/multimodal/omni_train.py), so adding a task
shrinks every other task's share even when its weight is unchanged. v25 and v26 missed v3val that way (docs/SCHOOL_DATA_PLAN.md).
Rule: the protected groups (older word problems, phone plans, tool choice) keep v24's share within 0.5 points.

    python -X utf8 experiments/queue/mix_shares.py logs/agent_multistep/v24_r1.log logs/queue/v25.train.log mode:v28s
"""
import re
import sys

GROUPS = {
    "words_v4": {"words"}, "words5_6": {"words5", "words6"}, "reasoning": {"reasoning"},
    "phone_plans": {"multistep", "toolkit"}, "toolchoice": {"toolchoice"},
}
V24 = {"words_v4": 12.1, "words5_6": 17.0, "reasoning": 8.7, "phone_plans": 20.9, "toolchoice": 14.6}


BASE = {"toolcall": 0.10, "read": 0.06, "intent": 0.06, "asr_hi": 0.07, "caption": 0.02, "vqa": 0.04}   # fixed in run_agent_multistep.sh


def mode_weights(mode, script="experiments/run_agent_multistep.sh"):
    """Weights of a mode read from the launcher itself, so a mode can be checked before it runs."""
    s = open(script, encoding="utf8").read()
    a = s.index(f'elif [ "$MODE" = {mode} ]; then')
    b = s.index("elif [", a + 10)
    blk = s[a:b]
    w = dict(BASE)
    for var, task in (("MW", "multistep"), ("CW", "chat"), ("AW", "asr_en")):
        w[task] = float(re.search(rf"{var}=([0-9.]+)", blk).group(1))
    for name, wt in re.findall(r"--task ([a-z0-9_]+)=text:[^ ]+?:([0-9.]+):\d+", blk):
        w[name] = float(wt)
    return w


def shares(path):
    seen = {}
    if path.startswith("mode:"):
        seen = mode_weights(path[5:])
    for line in ([] if path.startswith("mode:") else open(path, encoding="utf8", errors="replace")):
        m = re.match(r"task (\S+)\s+\S+\s+(\d+) train.*weight (\S+)", line)
        if m and m.group(1) not in seen:
            seen[m.group(1)] = float(m.group(3))
    total = sum(seen.values())
    out = {g: sum(seen.get(t, 0) for t in ts) / total * 100 for g, ts in GROUPS.items()}
    out["other"] = 100 - sum(out.values())
    return out, total


if __name__ == "__main__":
    bad = False
    for p in sys.argv[1:]:
        s, total = shares(p)
        row = "  ".join(f"{g} {v:4.1f}%" for g, v in s.items())
        off = [g for g in V24 if abs(s[g] - V24[g]) > 0.5]
        bad |= bool(off)
        print(f"{p}: total weight {total:.2f} | {row} | {'below/above v24: ' + ', '.join(off) if off else 'as v24'}")
    sys.exit(1 if bad else 0)
