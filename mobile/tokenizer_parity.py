"""Write the phone tokenizer's parity file from the shipped asset.

    python mobile/tokenizer_parity.py

Reads mobile/android/anulm-sdk/src/main/assets/tokenizer.json with the `tokenizers` library (the
reference hf_tokenizer.py verified against bpe.py) and writes
mobile/android/anulm-sdk/src/test/resources/tokenizer_parity.jsonl: {"text", "ids"} per line, for the
exporter's probes plus number- and script-heavy lines. BpeTokenizerTest.kt replays it, so rerun
this whenever the asset changes (e.g. when a digit-isolating tokenizer ships).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from anulm.hf.hf_tokenizer import PROBES  # noqa: E402

ASSET = ROOT / "mobile/android/anulm-sdk/src/main/assets/tokenizer.json"
OUT = ROOT / "mobile/android/anulm-sdk/src/test/resources/tokenizer_parity.jsonl"
EXTRA = [
    "Ravi had 710 rupees. He buys a pen for 40 rupees and a book for 80 rupees. How many rupees are left?",
    "रवि के पास 370 रुपये हैं। वह 110 रुपये का पेन खरीदता है।",
    "Kya 856 bada hai 949 se? Haan ya nahi mein jawab do.",
    "कल सुबह 6:30 बजे का अलार्म लगा दो और 9876543210 पर कॉल करो",
    "१२३४५६७८९० ०.५ ३,००० ₹1,500.25",
    "Question: What is 15% of 2400?\nAnswer:",
    "torch chalu karo aur 2 minute ka timer lagao",
    "a b c　d",       # non-ASCII whitespace
]


def main() -> None:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(ASSET))
    rows = [{"text": t, "ids": tk.encode(t, add_special_tokens=False).ids} for t in PROBES + EXTRA]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    pre = json.loads(ASSET.read_text(encoding="utf-8"))["pre_tokenizer"]
    digits = "\\p{Nd}" in json.dumps(pre)
    print(f"{len(rows)} rows -> {OUT.relative_to(ROOT)}  (asset isolates digits: {digits})")


if __name__ == "__main__":
    main()
