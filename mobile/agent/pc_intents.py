"""How well does the model's own intent skill pick a phone tool? Scores the 60 MASSIVE-hi labels
for each command in commands.jsonl (omni.Decider's rule: mean label log-prob after the trained
prompt), maps the top label to a tool, and compares with the expected tool."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE.parent / "speech")); sys.path.insert(0, str(HERE.parent))
import pc_asr  # noqa: E402
from anulm.tasks.decide import labels  # noqa: E402

TOOL = {"alarm_set": "set_alarm", "alarm_query": "set_alarm", "calendar_set": "set_reminder",
        "datetime_query": "datetime", "qa_maths": "calculator", "lists_createoradd": "add_note",
        "lists_query": "show_notes", "audio_volume_up": "volume", "audio_volume_down": "volume",
        "audio_volume_mute": "volume", "audio_volume_other": "volume", "iot_hue_lighton": "flashlight",
        "iot_hue_lightoff": "flashlight", "iot_hue_lightup": "flashlight", "iot_hue_lightdim": "flashlight",
        "iot_hue_lightchange": "flashlight", "iot_wemo_on": "flashlight", "iot_wemo_off": "flashlight",
        "email_sendemail": "send_sms", "social_post": "send_sms", "email_querycontact": "call",
        "email_addcontact": "call"}
ANSWER = ("qa_factoid", "qa_definition", "general_", "cooking_", "news_query", "qa_currency", "music_query")


def tool_of(label):
    if label in TOOL:
        return TOOL[label]
    if label.startswith(ANSWER):
        return "answer"
    return "none"


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    ref, _, _, _, _, tok, _ = pc_asr.load()
    labs = labels("massive-hi")
    eos = tok.token_to_id("<|endoftext|>")
    rows = [json.loads(l) for l in open(HERE / "commands.jsonl", encoding="utf-8")]
    ok = 0
    out = []
    for r in rows:
        p = tok.encode("प्रश्न: " + "यह किस काम का आदेश है? " + r["q"].strip() + "\nउत्तर:").ids
        lab = [tok.encode(" " + l).ids + [eos] for l in labs]
        S = len(p) + max(map(len, lab))
        x = torch.zeros(len(lab), S, dtype=torch.long)
        for i, l in enumerate(lab):
            x[i, :len(p) + len(l)] = torch.tensor(p + l)
        logits, _ = ref(x, x)          # with targets the model returns every position
        lp = F.log_softmax(logits.float(), -1)
        score = torch.stack([lp[i, torch.arange(len(p) - 1, len(p) - 1 + len(l)), torch.tensor(l)].mean()
                             for i, l in enumerate(lab)])
        prob = F.softmax(score * 10, 0)
        k = prob.argsort(descending=True)[:3]
        top = labs[int(k[0])]
        want = r["tool"].split("+")[0]
        hit = tool_of(top) == want
        ok += hit
        out.append({**r, "top": [(labs[int(i)], round(float(prob[i]), 3)) for i in k], "model_tool": tool_of(top)})
        print(f"{'OK ' if hit else 'XX '}{r['id']} {r['q'][:45]:45} -> {top} ({float(prob[k[0]]):.2f}) => {tool_of(top)} [want {want}]", flush=True)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "pc_intents.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print(f"\nmodel picks the right tool (first tool): {ok}/{len(rows)}")


if __name__ == "__main__":
    main()
