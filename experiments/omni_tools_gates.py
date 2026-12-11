"""The release gates of experiments/omni_one.py, on ckpt_omni_tools.pt, next to the released model's numbers."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import omni_one as O  # noqa: E402

CKPT = os.environ.get("ANULM_GATES_CKPT", "ckpt_omni_tools.pt")
O.LOGS = ROOT / "logs" / os.environ.get("ANULM_GATES_DIR", "omni_tools") / "gates"
O.LOGS.mkdir(parents=True, exist_ok=True)
res = O.evaluate(CKPT)
hi = [res.get(k) for k in ("wer_hi_fleurs", "wer_hi_kathbath", "wer_hi_mucs")]
if all(v is not None for v in hi):
    res["wer_hi_mean"] = round(sum(hi) / 3, 1)
before = json.loads((ROOT / "logs/omni_one/results.json").read_text(encoding="utf-8"))
rows = ["| measure | released Omni | Omni + tools | gate | pass |", "|---|---|---|---|---|"]
ok_all = True
for k, (op, lim) in O.GATES.items():
    v = res.get(k)
    ok = v is not None and (v <= lim if op == "<=" else v >= lim)
    ok_all &= ok
    rows.append(f"| {k} | {before.get(k)} | {v} | {op} {lim} | {'yes' if ok else 'NO'} |")
for k in ("read_mlqa_hi", "intent_massive_hi", "wer_hi_kathbath", "wer_hi_mucs", "caption_heldout_loss"):
    rows.append(f"| {k} | {before.get(k)} | {res.get(k)} | - | - |")
out = "\n".join(rows) + f"\n\nAll gates: **{'pass' if ok_all else 'FAIL'}**\n"
(O.LOGS / "GATES.md").write_text(out, encoding="utf-8")
print(out)
