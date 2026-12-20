"""experiments/queue/release.py: what may be published without a person looking."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("release", Path(__file__).resolve().parents[1] / "experiments/queue/release.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
GOOD = {n: (95, 100) for n in r.PASS}


def test_passes_only_with_every_mark_and_no_lower_tool_choice():
    assert r.misses(GOOD, GOOD) == []
    for n in r.PASS:
        assert r.misses({k: v for k, v in GOOD.items() if k != n}, GOOD)      # not run
        assert r.misses(GOOD | {n: (84, 100)}, GOOD)                          # under its mark
    for t in r.TOOLS:
        assert r.misses(GOOD | {t: (94, 100)}, GOOD)                          # over the mark, one answer below the public version
        assert r.misses(GOOD, {k: v for k, v in GOOD.items() if k != t})      # nothing to compare with
    assert r.misses(GOOD | {"dev": (91, 100)}, GOOD) == []                    # only tool choice is compared


def test_unfinished_scores_count_as_none(tmp_path):
    (tmp_path / "logs/queue").mkdir(parents=True)
    f = tmp_path / "logs/queue/v9.scores.txt"
    f.write_text("dev                 96.3%  (135)\n")
    assert r.scores("v9", tmp_path) == {}
    f.write_text("dev                 96.3%  (135)\nSCORES DONE\n")
    assert r.scores("v9", tmp_path) == {"dev": (130, 135)}


def test_text_that_may_not_be_trained_on_stops_it_even_in_the_version_before(tmp_path):
    (tmp_path / "logs/queue").mkdir(parents=True)
    (tmp_path / "experiments").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "experiments/run_agent_multistep.sh").write_text(
        'OUT=ckpt_agent_multistep_v8.pt; STEPS=1; EXTRA="--resume"\nOUT=ckpt_agent_multistep_v9.pt; STEPS=1; EXTRA="--lora-from ckpt_agent_multistep_v8.pt"\n')
    (tmp_path / "data/own.jsonl").write_text('{"question": "a made-up sum", "src": "anulm_written"}\n')
    (tmp_path / "data/book.jsonl").write_text('{"question": "a page", "src": "ncert"}\n')
    (tmp_path / "logs/queue/v9.train.log").write_text("task own text 1 train (data/own.jsonl)\n")
    (tmp_path / "logs/queue/v8.train.log").write_text("task own text 1 train (data/own.jsonl)\n")
    assert r.data_problems("v9", [], tmp_path) == []
    (tmp_path / "logs/queue/v8.train.log").write_text("task book text 1 train (data/book.jsonl)\n")
    assert r.data_problems("v9", [], tmp_path)
    assert r.data_problems("v9", ["v8"], tmp_path) == []
    (tmp_path / "logs/queue/v9.train.log").unlink()
    assert r.data_problems("v9", ["v8"], tmp_path)
