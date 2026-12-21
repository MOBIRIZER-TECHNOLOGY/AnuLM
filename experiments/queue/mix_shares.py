"""Share of each task group in a training mix, read from the 'task ... weight' lines of a train log.

The trainer samples a task with probability weight / sum(weights) (anulm/multimodal/omni_train.py), so adding a task
shrinks every other task's share even when its weight is unchanged. v25 and v26 missed v3val that way (docs/SCHOOL_DATA_PLAN.md).
Rule: the protected groups (older word problems, phone plans, tool choice) keep v24's share within 0.5 points.

    python -X utf8 experiments/queue/mix_shares.py logs/agent_multistep/v24_r1.log logs/queue/v25.train.log
"""
import re
import sys

GROUPS = {
    "words_v4": {"words"}, "words5_6": {"words5", "words6"}, "reasoning": {"reasoning"},
    "phone_plans": {"multistep", "toolkit"}, "toolchoice": {"toolchoice"},
}
V24 = {"words_v4": 12.1, "words5_6": 17.0, "reasoning": 8.7, "phone_plans": 20.9, "toolchoice": 14.6}


def shares(path):
    seen = {}
    for line in open(path, encoding="utf8", errors="replace"):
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
