"""tools/data_registry.py: what counts as the same item, and that the registry is complete."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import data_registry as R   # noqa: E402


def test_norm_ignores_prefix_case_digits_and_punctuation():
    assert R.norm("फ़ोन टूल कॉल: Set an ALARM for ६ am!") == R.norm("set an alarm for 6 am")
    assert R.norm("Which banking intent is this? My card expired.") == R.norm("my card expired")


def test_multistep_keeps_the_message_not_the_results():
    q = "फ़ोन टूल कॉल: add 2 and 3 and send it to Ravi\nनतीजा 1: calculator = 5"
    assert R.norm(q) == R.norm("add 2 and 3 and send it to Ravi")


def test_keys_use_files_for_images_and_audio():
    img = {"image": "C:\\x\\omni_img\\a.jpg", "question": "What is it?"}
    assert R.keys_of(img) == ["i:a.jpg|what is it"]
    wav = {"audio": "/d/clips/b.wav", "text": "hello", "offset": 0}
    assert R.keys_of(wav) == ["a:b.wav|0"]


def test_registry_is_valid_and_has_tests():
    reg = json.load(open(ROOT / "datasets" / "registry.json", encoding="utf-8"))["datasets"]
    names = [d["name"] for d in reg]
    assert len(names) == len(set(names))
    assert {d["stage"] for d in reg} <= {"pretrain", "tokenizer", "sft", "post", "multimodal", "test"}
    assert any(d["path"] == "experiments/reasoning/reasoning_set.jsonl" and d["stage"] == "test" for d in reg)
