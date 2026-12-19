"""One command from the clean data folder to a trained, scored AnuLM: check -> tokenizer -> pretrain -> chat -> omni -> tools -> adapter -> eval.

    python -X utf8 tools/reproduce.py --data ../AnuLM-data --out runs/small --size small   # minutes: proves every stage runs
    python -X utf8 tools/reproduce.py --data ... --out runs/full --size full --dry-run               # prints the real commands
    python -X utf8 tools/reproduce.py --data ... --out runs/full --size full                         # days on one GPU; rerun to resume

The data folder is made by tools/build_data_root.py. Every command runs inside it, so all paths in the data are relative.
A finished stage leaves <out>/<stage>.done and is skipped on a rerun; logs are <out>/<stage>.log; times and scores go to <out>/card.json.
`small` trains a 42M model on a slice of every dataset: it shows the code and data work, its scores mean nothing.
`full` uses the settings of the released line (experiments/v2_train.sh, omni_one.py, run_omni_tools.sh, run_agent_multistep.sh v18),
but on corpus_v3 (clean code licences) and with fresh speech and photo projectors, so it is a new model, not a bit-identical v18.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TOK = "1_tokenizer/tok_multi32k.json"
F, P, S, T = "3_finetune/", "4_posttrain/", "5_speech_image/", "6_tests/"
SEVEN = [("chat", "text", F + "chat_v6", 8), ("read", "text", F + "reading_v2", 4), ("intent", "text", F + "intent", 8), ("asr_en", "asr", S + "asr_en_ls460", 4),
         ("asr_hi", "asr", S + "asr_hi", 4), ("caption", "image", S + "caption_v2", 8), ("vqa", "image", S + "vqa_v2", 8)]
ADAPTER = [("multistep", "text", P + "multistep_v10", 8), ("toolcall", "text", P + "toolcall", 8)] + SEVEN + [
    ("reasoning", "text", P + "calc_v12", 8), ("toolkit", "text", P + "toolkit_v13", 8), ("toolchoice", "text", P + "toolchoice_v18", 8), ("tutor", "text", P + "tutor_v14", 8)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=("small", "full"), default="small")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    data, out, small = Path(a.data).resolve(), Path(a.out).resolve(), a.size == "small"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    card_f = out / "card.json"
    card = json.load(open(card_f, encoding="utf-8")) if card_f.exists() else {"size": a.size, "data": str(data), "stages": {}}

    def stage(name, *cmds, fn=None):
        done = out / f"{name}.done"
        if done.exists():
            return print(f"[{name}] already done")
        for c in cmds:
            print(f"[{name}] python {' '.join(map(str, c))}", flush=True)
        if a.dry_run:
            return
        t = time.time()
        if fn:
            fn()
        with open(out / f"{name}.log", "a", encoding="utf-8") as log:
            for c in cmds:
                if subprocess.run([sys.executable, "-X", "utf8", *map(str, c)], cwd=data, env=env, stdout=log, stderr=subprocess.STDOUT).returncode:
                    sys.exit(f"[{name}] FAILED, see {log.name}")
        card["stages"][name] = {"seconds": round(time.time() - t), "commands": [" ".join(map(str, c)) for c in cmds]}
        json.dump(card, open(card_f, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        done.touch()
        print(f"[{name}] ok, {time.time() - t:.0f} s", flush=True)

    def check():
        info = json.load(open(data / "DATASETS.json", encoding="utf-8"))
        for d in info["datasets"]:
            p = data / d["path"]
            size = sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) if p.is_dir() else p.stat().st_size
            assert size == d["bytes"], f"{d['name']}: size changed since DATASETS.json"
        card["data_made"], card["tokens_by_stage"] = info["made"], info["tokens_by_stage"]
        card["git"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()

    corpus = out / "corpus"

    def slices():
        """The pretraining corpus (small: 40 even slices, 20M tokens) with its tokenizer path set, and a text sample for the tokenizer."""
        import numpy as np

        from anulm.hf_tok import load_tokenizer
        corpus.mkdir(exist_ok=True)
        src = data / "2_pretrain/corpus_v3/tokens"
        meta = json.load(open(src / "meta.json", encoding="utf-8"))
        meta["tokenizer"] = TOK
        for split, n in (("train", 20_000_000), ("val", 1_000_000)):
            m = np.memmap(src / f"{split}.u16", dtype=np.uint16, mode="r")
            if small:
                k = n // 40
                part = np.concatenate([m[i * (len(m) // 40):][:k] for i in range(40)])
                part.tofile(corpus / f"{split}.u16")
                meta[f"{split}_tokens"] = len(part)
            else:
                meta[split] = str(src / f"{split}.u16")
            if split == "train":
                k = 10_000 if small else 2_000_000
                text = load_tokenizer(data / TOK).decode(np.concatenate([m[i * (len(m) // 40):][:k] for i in range(40)]).tolist())
                (out / "tokenizer_sample.txt").write_text(text, encoding="utf-8")
        json.dump(meta, open(corpus / "meta.json", "w", encoding="utf-8"), indent=1)

    def rows(path):
        """The set itself, or for `small` 400 random rows of it, as the path the trainers take."""
        if not small:
            return path
        dst = out / "rows" / (Path(path).name + ".jsonl")
        if not dst.exists() and not a.dry_run:
            dst.parent.mkdir(exist_ok=True)
            L = open(data / f"{path}.jsonl", encoding="utf-8").readlines()
            dst.write_text("".join(random.Random(0).sample(L, min(400, len(L)))), encoding="utf-8")
        return str(dst)[:-6]

    def tasks(spec, weights):
        return [x for name, kind, path, batch in spec for x in ("--task", f"{name}={kind}:{rows(path)}{'' if kind == 'asr' else '.jsonl'}:{weights[name]}:{batch}")]

    def steps(n, few):
        return few if small else n

    dev = ["--device", a.device]
    stage("1_check", fn=check)
    stage("2_slices", fn=slices)
    stage("3_tokenizer", ["-m", "anulm.bpe", "train", "--data", out / "tokenizer_sample.txt", "--vocab", steps(32768, 1000), "--out", out / "tokenizer_rebuilt.json"])
    arch = [] if small else ["--cfg", "num_experts=24", "moe_intermediate_size=192", "num_experts_per_tok=4", "num_shared_experts=0", "sliding_window=256", "max_window_layers=10", "bias_update_rate=3e-3"]
    n = steps(1_900_000, 1500 if a.device.startswith("cuda") else 300)
    stage("4_pretrain", ["-m", "anulm", "train", "--preset", steps("350m", "tiny-gqa"), *dev, "--moe-impl", "grouped" if a.device.startswith("cuda") else "sparse", "--data", corpus / "meta.json", "--out", out / "base.pt",
                         "--block-size", 1024, "--batch-size", 4, "--steps", n, "--lr", "6e-4", "--min-lr", "6e-5", "--warmup", steps(2000, 100), "--schedule", "wsd", "--decay-frac", "0.1631579",
                         "--eval-every", steps(10000, 500), "--eval-windows", steps(400, 50), "--log-every", steps(1000, 100), "--seed", 2026, "--seq-balance-alpha", "1e-4", "--router-z-alpha", "1e-3",
                         *(["--resume"] if (out / "base.pt.last").exists() else []), *arch])
    stage("5_chat", ["-m", "anulm.training.finetune", "--ckpt", out / "base.pt", "--qa", rows(F + "chat_v6") + ".jsonl", "--heldout", T + "chat_heldout.jsonl", "--out", out / "chat.pt",
                     "--epochs", 2, "--batch-size", 4, "--lr", "5e-5", *dev],
          ["-m", "anulm.multimodal.speech_vocab", "--ckpt", out / "chat.pt", "--out", out / "chat_mm.pt"])
    held = ["--held", f"chat={T}chat_heldout.jsonl", "--held", f"read={T}reading_heldout.jsonl"]
    omni = ["-m", "anulm.multimodal.omni_train", "--resume", "--grad-ckpt", *dev]
    stage("6_omni", [*omni, "--ckpt", out / "chat_mm.pt", "--out", out / "omni.pt", "--steps", steps(3125, 30), "--accum", 8, "--warmup", steps(62, 5), "--lr", "2.5e-5", "--eval-every", steps(625, 15),
                     "--eval-n", steps(200, 16), "--log-every", steps(125, 5), *tasks(SEVEN, dict(chat=.25, read=.14, intent=.18, asr_en=.12, asr_hi=.26, caption=.13, vqa=.12)), *held])
    tool = [*SEVEN, ("toolcall", "text", P + "toolcall", 8)]
    stage("7_tools", [*omni, "--ckpt", out / "omni.pt", "--out", out / "tools.pt", "--steps", steps(1500, 30), "--accum", 8, "--warmup", steps(30, 5), "--lr", "2e-5", "--proj-lr", "2e-5",
                      "--eval-every", steps(300, 15), "--eval-n", steps(200, 16), "--log-every", steps(50, 5), "--audio-proj-from", out / "omni.pt", "--vision-proj-from", out / "omni.pt",
                      *tasks(tool, dict(chat=.22, read=.12, intent=.12, asr_en=.10, asr_hi=.22, caption=.06, vqa=.06, toolcall=.20)), *held, "--held", f"toolcall={T}toolcall_validation.jsonl"])
    stage("8_adapter", [*omni, "--ckpt", out / "tools.pt", "--out", out / "adapter.pt", "--steps", steps(3000, 30), "--accum", 8, "--warmup", steps(30, 5), "--lr", "2e-4", "--eval-every", steps(100, 15),
                        "--eval-n", steps(200, 16), "--log-every", steps(25, 5), "--distill", "chat", "--distill", "toolcall", "--lora-r", 32, "--lora-alpha", 64,
                        "--audio-proj-from", out / "tools.pt", "--vision-proj-from", out / "tools.pt",
                        *tasks(ADAPTER, dict(multistep=.40, toolcall=.10, chat=.10, read=.06, intent=.06, asr_en=.02, asr_hi=.07, caption=.02, vqa=.04, reasoning=.18, toolkit=.03, toolchoice=.06, tutor=.08)),
                        *held, "--held", f"toolcall={T}toolcall_validation.jsonl", "--held", f"reasoning={T}calc_v12_validation.jsonl", "--held", f"toolchoice={T}toolchoice_v17_validation.jsonl",
                        "--held", f"tutor={T}tutor_v14_validation.jsonl"])
    ev = REPO / "experiments/reasoning/run_eval.py"
    for name in ("reasoning_test", "wordgate_v1_gate_test"):
        src = T + name + ".jsonl"
        if small and not a.dry_run:
            (out / "rows").mkdir(exist_ok=True)
            src = out / "rows" / f"{name}.jsonl"
            src.write_text("".join(open(data / T / f"{name}.jsonl", encoding="utf-8").readlines()[:24]), encoding="utf-8")
        ans = out / f"{name}.answers.jsonl"
        stage(f"9_eval_{name}", [ev, "answer", "--model", f"anulm:{out / 'adapter.pt'}", "--calc", "--set", src, "--out", ans], [ev, "report", ans])
    if not a.dry_run:
        print("TOTAL", sum(s["seconds"] for s in card["stages"].values()), "s |", card_f)


if __name__ == "__main__":
    main()
